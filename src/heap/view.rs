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
use std::rc::Rc;

use super::{
    DictProperties, HeapObject, INLINE_PROP_SLOTS, JsArrayBuffer, JsClosure, JsDataView,
    JsFinalizationRegistry, JsGenerator, JsIterator, JsMap, JsObject, JsPromise, JsProxy,
    JsRegExp, JsSet, JsString, JsSymbol, JsTypedArray, JsWeakMap, JsWeakRef, JsWeakSet,
    NativeFnId, PrivateEntry, UpvalueId, read_object_slot_parts, write_object_slot_parts,
};
use crate::fxhash::FxHashMap;
use crate::property::{HostData, PropertyDescriptor};
use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};

/// Read-only view of an ordinary object.
#[derive(Clone, Copy)]
pub struct ObjView<'a> {
    o: &'a JsObject,
    row: &'a [JsValue; INLINE_PROP_SLOTS],
}

impl<'a> ObjView<'a> {
    /// Returns the hidden class.
    #[inline]
    pub fn shape(self) -> ShapeId {
        self.o.shape
    }

    /// Returns the `[[Prototype]]` handle.
    #[inline]
    pub fn proto(self) -> Option<Handle> {
        self.o.proto
    }

    /// Returns the number of initialized property slots.
    #[inline]
    pub fn slot_len(self) -> u32 {
        self.o.slot_len
    }

    /// Reads property slot `slot`. Returns `None` past the initialized slots.
    #[inline]
    pub fn slot(self, slot: u32) -> Option<JsValue> {
        read_object_slot_parts(self.o, self.row, slot)
    }

    /// Returns `true` if slots past the inline capacity are allocated.
    #[inline]
    pub fn has_overflow(self) -> bool {
        self.o.overflow.is_some()
    }

    /// Returns `true` if new properties can be added.
    #[inline]
    pub fn extensible(self) -> bool {
        self.o.extensible
    }

    /// Returns `true` if `Object.freeze` ran on this object.
    #[inline]
    pub fn frozen(self) -> bool {
        self.o.frozen
    }

    /// Returns `true` if this object is installed as a prototype.
    #[inline]
    pub fn is_prototype(self) -> bool {
        self.o.is_prototype
    }

    /// Returns `true` if the object uses dictionary storage.
    #[inline]
    pub fn is_dict(self) -> bool {
        self.o.dict.is_some()
    }

    /// Returns the dictionary storage, if the object is in dictionary mode.
    #[inline]
    pub fn dict(self) -> Option<&'a DictProperties> {
        self.o.dict.as_deref()
    }

    /// Returns `true` if any slot carries a non-default descriptor.
    #[inline]
    pub fn has_descriptors(self) -> bool {
        self.o.descriptors.is_some()
    }

    /// Returns the descriptor of shape slot `slot`, if it is not the default.
    #[inline]
    pub fn descriptor(self, slot: u32) -> Option<PropertyDescriptor> {
        self.o
            .descriptors
            .as_ref()
            .and_then(|d| d.get(&slot).copied())
    }

    /// Returns the table of non-default slot descriptors.
    #[inline]
    pub fn descriptors(self) -> Option<&'a FxHashMap<u32, PropertyDescriptor>> {
        self.o.descriptors.as_deref()
    }

    /// Returns the private member table.
    #[inline]
    pub fn private_fields(self) -> Option<&'a FxHashMap<String, PrivateEntry>> {
        self.o.private_fields.as_deref()
    }

    /// Returns `true` if embedder host data is attached.
    #[inline]
    pub fn has_host_data(self) -> bool {
        self.o.host_data.is_some()
    }

    /// Returns the attached embedder host data.
    #[inline]
    pub fn host_data(self) -> Option<&'a dyn HostData> {
        self.o.host_data.as_deref()
    }
}

/// Mutable view of an ordinary object.
pub struct ObjViewMut<'a> {
    o: &'a mut JsObject,
    row: &'a mut [JsValue; INLINE_PROP_SLOTS],
}

impl ObjViewMut<'_> {
    /// Returns a read-only view of the same object.
    #[inline]
    pub fn view(&self) -> ObjView<'_> {
        ObjView {
            o: &*self.o,
            row: &*self.row,
        }
    }

    /// Returns the hidden class.
    #[inline]
    pub fn shape(&self) -> ShapeId {
        self.o.shape
    }

    /// Sets the hidden class.
    #[inline]
    pub fn set_shape(&mut self, shape: ShapeId) {
        self.o.shape = shape;
    }

    /// Returns the `[[Prototype]]` handle.
    #[inline]
    pub fn proto(&self) -> Option<Handle> {
        self.o.proto
    }

    /// Sets the `[[Prototype]]` handle.
    #[inline]
    pub fn set_proto(&mut self, proto: Option<Handle>) {
        self.o.proto = proto;
    }

    /// Returns the number of initialized property slots.
    #[inline]
    pub fn slot_len(&self) -> u32 {
        self.o.slot_len
    }

    /// Reads property slot `slot`.
    #[inline]
    pub fn slot(&self, slot: u32) -> Option<JsValue> {
        read_object_slot_parts(&*self.o, &*self.row, slot)
    }

    /// Writes property slot `slot`, extending the initialized slots if needed.
    #[inline]
    pub fn set_slot(&mut self, slot: u32, val: JsValue) {
        write_object_slot_parts(self.o, self.row, slot, val);
    }

    /// Returns `true` if new properties can be added.
    #[inline]
    pub fn extensible(&self) -> bool {
        self.o.extensible
    }

    /// Sets whether new properties can be added.
    #[inline]
    pub fn set_extensible(&mut self, extensible: bool) {
        self.o.extensible = extensible;
    }

    /// Returns `true` if `Object.freeze` ran on this object.
    #[inline]
    pub fn frozen(&self) -> bool {
        self.o.frozen
    }

    /// Sets the frozen flag.
    #[inline]
    pub fn set_frozen(&mut self, frozen: bool) {
        self.o.frozen = frozen;
    }

    /// Returns `true` if this object is installed as a prototype.
    #[inline]
    pub fn is_prototype(&self) -> bool {
        self.o.is_prototype
    }

    /// Sets the prototype flag.
    #[inline]
    pub fn set_is_prototype(&mut self, is_prototype: bool) {
        self.o.is_prototype = is_prototype;
    }

    /// Returns `true` if the object uses dictionary storage.
    #[inline]
    pub fn is_dict(&self) -> bool {
        self.o.dict.is_some()
    }

    /// Returns the dictionary storage.
    #[inline]
    pub fn dict(&self) -> Option<&DictProperties> {
        self.o.dict.as_deref()
    }

    /// Returns the dictionary storage for modification.
    #[inline]
    pub fn dict_mut(&mut self) -> Option<&mut DictProperties> {
        self.o.dict.as_deref_mut()
    }

    /// Returns the descriptor of shape slot `slot`, if it is not the default.
    #[inline]
    pub fn descriptor(&self, slot: u32) -> Option<PropertyDescriptor> {
        self.o
            .descriptors
            .as_ref()
            .and_then(|d| d.get(&slot).copied())
    }

    /// Sets or clears the descriptor of shape slot `slot`.
    pub fn set_descriptor(&mut self, slot: u32, desc: Option<PropertyDescriptor>) {
        match desc {
            Some(d) => {
                self.o
                    .descriptors
                    .get_or_insert_with(Default::default)
                    .insert(slot, d);
            }
            None => {
                if let Some(map) = self.o.descriptors.as_mut() {
                    map.remove(&slot);
                    if map.is_empty() {
                        self.o.descriptors = None;
                    }
                }
            }
        }
    }

    /// Returns `true` if any slot carries a non-default descriptor.
    #[inline]
    pub fn has_descriptors(&self) -> bool {
        self.o.descriptors.is_some()
    }

    /// Returns the private member table.
    #[inline]
    pub fn private_fields(&self) -> Option<&FxHashMap<String, PrivateEntry>> {
        self.o.private_fields.as_deref()
    }

    /// Returns the private member table for modification, creating it if absent.
    #[inline]
    pub fn private_fields_mut(&mut self) -> &mut FxHashMap<String, PrivateEntry> {
        self.o.private_fields.get_or_insert_with(Default::default)
    }

    /// Returns `true` if embedder host data is attached.
    #[inline]
    pub fn has_host_data(&self) -> bool {
        self.o.host_data.is_some()
    }

    /// Returns the attached embedder host data for modification.
    #[inline]
    pub fn host_data_mut(&mut self) -> Option<&mut (dyn HostData + 'static)> {
        self.o.host_data.as_deref_mut()
    }

    /// Replaces the attached host data and returns the previous value.
    #[inline]
    pub fn replace_host_data(
        &mut self,
        data: Option<Box<dyn HostData>>,
    ) -> Option<Box<dyn HostData>> {
        std::mem::replace(&mut self.o.host_data, data)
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

/// Mutable view of a dense array.
///
/// Dereferences to the element slice. Length changes go through the methods.
pub struct ArrayViewMut<'a> {
    elems: &'a mut Vec<JsValue>,
}

impl ArrayViewMut<'_> {
    /// Returns element `index` by copy.
    #[inline]
    pub fn at(&self, index: usize) -> Option<JsValue> {
        self.elems.get(index).copied()
    }

    /// Writes element `index`. Returns `false` if `index` is out of bounds.
    #[inline]
    pub fn set(&mut self, index: usize, val: JsValue) -> bool {
        match self.elems.get_mut(index) {
            Some(cell) => {
                *cell = val;
                true
            }
            None => false,
        }
    }

    /// Appends one element.
    #[inline]
    pub fn push(&mut self, val: JsValue) {
        self.elems.push(val);
    }

    /// Removes and returns the last element.
    #[inline]
    pub fn pop(&mut self) -> Option<JsValue> {
        self.elems.pop()
    }

    /// Shortens the array to `len` elements.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.elems.truncate(len);
    }

    /// Resizes the array to `len`, filling new elements with `fill`.
    #[inline]
    pub fn resize(&mut self, len: usize, fill: JsValue) {
        self.elems.resize(len, fill);
    }

    /// Inserts `val` at `index`, shifting later elements up.
    #[inline]
    pub fn insert(&mut self, index: usize, val: JsValue) {
        self.elems.insert(index, val);
    }

    /// Removes the element at `index`, shifting later elements down.
    #[inline]
    pub fn remove(&mut self, index: usize) -> Option<JsValue> {
        (index < self.elems.len()).then(|| self.elems.remove(index))
    }

    /// Removes all elements.
    #[inline]
    pub fn clear(&mut self) {
        self.elems.clear();
    }

    /// Reserves capacity for `additional` more elements.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.elems.reserve(additional);
    }

    /// Appends every element of `vals`.
    #[inline]
    pub fn extend_from_slice(&mut self, vals: &[JsValue]) {
        self.elems.extend_from_slice(vals);
    }

    /// Appends every element yielded by `vals`.
    #[inline]
    pub fn extend<I: IntoIterator<Item = JsValue>>(&mut self, vals: I) {
        self.elems.extend(vals);
    }

    /// Replaces `range` with `replace_with` and returns the removed elements.
    #[inline]
    pub fn splice<R, I>(&mut self, range: R, replace_with: I) -> Vec<JsValue>
    where
        R: RangeBounds<usize>,
        I: IntoIterator<Item = JsValue>,
    {
        self.elems.splice(range, replace_with).collect()
    }

    /// Removes `range` and returns the removed elements.
    #[inline]
    pub fn drain<R: RangeBounds<usize>>(&mut self, range: R) -> Vec<JsValue> {
        self.elems.drain(range).collect()
    }

    /// Replaces all elements with `vals`.
    #[inline]
    pub fn replace_all(&mut self, vals: Vec<JsValue>) -> Vec<JsValue> {
        std::mem::replace(self.elems, vals)
    }

    /// Runs `f` with the element vector for edits the other methods do not cover.
    #[inline]
    pub fn with_vec<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        f(self.elems)
    }
}

impl Deref for ArrayViewMut<'_> {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        self.elems.as_slice()
    }
}

impl DerefMut for ArrayViewMut<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        self.elems.as_mut_slice()
    }
}

/// Read-only view of a bytecode closure.
#[derive(Clone, Copy)]
pub struct FnView<'a> {
    f: &'a JsClosure,
}

impl<'a> FnView<'a> {
    /// Returns the function prototype table index.
    #[inline]
    pub fn proto_id(self) -> u32 {
        self.f.proto_id
    }

    /// Returns the captured upvalue cells.
    #[inline]
    pub fn upvalues(self) -> Option<&'a Rc<[UpvalueId]>> {
        self.f.upvalues.as_ref()
    }

    /// Returns `true` for an `async` function.
    #[inline]
    pub fn is_async(self) -> bool {
        self.f.is_async
    }

    /// Returns `true` for a generator function.
    #[inline]
    pub fn is_generator(self) -> bool {
        self.f.is_generator
    }

    /// Returns `true` if `prototype` is created on first access.
    #[inline]
    pub fn has_lazy_proto(self) -> bool {
        self.f.has_lazy_proto
    }

    /// Returns the `prototype` object handle.
    #[inline]
    pub fn prototype(self) -> Option<Handle> {
        self.f.prototype
    }

    /// Returns the own property bag handle.
    #[inline]
    pub fn props(self) -> Option<Handle> {
        self.f.props
    }

    /// Returns the parent constructor for `class extends`.
    #[inline]
    pub fn super_ctor(self) -> Option<Handle> {
        self.f.super_ctor
    }

    /// Returns the custom `[[Prototype]]` handle.
    #[inline]
    pub fn proto(self) -> Option<Handle> {
        self.f.proto
    }

    /// Returns the bound `this` of an arrow function.
    #[inline]
    pub fn bound_this(self) -> Option<JsValue> {
        self.f.bound_this
    }

    /// Returns the bound `new.target` of an arrow function.
    #[inline]
    pub fn bound_new_target(self) -> Option<JsValue> {
        self.f.bound_new_target
    }

    /// Returns the captured `with` scope objects.
    #[inline]
    pub fn captured_with_stack(self) -> Option<&'a [JsValue]> {
        self.f.captured_with_stack.as_deref().map(Vec::as_slice)
    }

    /// Returns a copy of the closure record.
    #[inline]
    pub fn to_closure(self) -> JsClosure {
        self.f.clone()
    }
}

/// Mutable view of a bytecode closure.
pub struct FnViewMut<'a> {
    f: &'a mut JsClosure,
}

impl FnViewMut<'_> {
    /// Returns a read-only view of the same closure.
    #[inline]
    pub fn view(&self) -> FnView<'_> {
        FnView { f: &*self.f }
    }

    /// Returns the function prototype table index.
    #[inline]
    pub fn proto_id(&self) -> u32 {
        self.f.proto_id
    }

    /// Returns `true` for an `async` function.
    #[inline]
    pub fn is_async(&self) -> bool {
        self.f.is_async
    }

    /// Returns `true` for a generator function.
    #[inline]
    pub fn is_generator(&self) -> bool {
        self.f.is_generator
    }

    /// Returns the bound `this` of an arrow function.
    #[inline]
    pub fn bound_this(&self) -> Option<JsValue> {
        self.f.bound_this
    }

    /// Returns the bound `new.target` of an arrow function.
    #[inline]
    pub fn bound_new_target(&self) -> Option<JsValue> {
        self.f.bound_new_target
    }

    /// Returns `true` if `prototype` is created on first access.
    #[inline]
    pub fn has_lazy_proto(&self) -> bool {
        self.f.has_lazy_proto
    }

    /// Sets whether `prototype` is created on first access.
    #[inline]
    pub fn set_has_lazy_proto(&mut self, lazy: bool) {
        self.f.has_lazy_proto = lazy;
    }

    /// Returns the `prototype` object handle.
    #[inline]
    pub fn prototype(&self) -> Option<Handle> {
        self.f.prototype
    }

    /// Sets the `prototype` object handle.
    #[inline]
    pub fn set_prototype(&mut self, prototype: Option<Handle>) {
        self.f.prototype = prototype;
    }

    /// Returns the own property bag handle.
    #[inline]
    pub fn props(&self) -> Option<Handle> {
        self.f.props
    }

    /// Sets the own property bag handle.
    #[inline]
    pub fn set_props(&mut self, props: Option<Handle>) {
        self.f.props = props;
    }

    /// Returns the parent constructor for `class extends`.
    #[inline]
    pub fn super_ctor(&self) -> Option<Handle> {
        self.f.super_ctor
    }

    /// Sets the parent constructor for `class extends`.
    #[inline]
    pub fn set_super_ctor(&mut self, ctor: Option<Handle>) {
        self.f.super_ctor = ctor;
    }

    /// Returns the custom `[[Prototype]]` handle.
    #[inline]
    pub fn proto(&self) -> Option<Handle> {
        self.f.proto
    }

    /// Sets the custom `[[Prototype]]` handle.
    #[inline]
    pub fn set_proto(&mut self, proto: Option<Handle>) {
        self.f.proto = proto;
    }

    /// Sets the bound `this` of an arrow function.
    #[inline]
    pub fn set_bound_this(&mut self, this: Option<JsValue>) {
        self.f.bound_this = this;
    }

    /// Sets the bound `new.target` of an arrow function.
    #[inline]
    pub fn set_bound_new_target(&mut self, new_target: Option<JsValue>) {
        self.f.bound_new_target = new_target;
    }

    /// Sets the captured `with` scope objects.
    #[inline]
    pub fn set_captured_with_stack(&mut self, stack: Option<Vec<JsValue>>) {
        self.f.captured_with_stack = stack.map(Box::new);
    }

    /// Sets the captured upvalue cells.
    #[inline]
    pub fn set_upvalues(&mut self, upvalues: Option<Rc<[UpvalueId]>>) {
        self.f.upvalues = upvalues;
    }
}

/// Read-only view of any heap cell, by kind.
#[derive(Clone, Copy)]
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
    BigInt(i128),
    /// `DataView` payload.
    DataView(&'a JsDataView),
    /// `SharedArrayBuffer` bytes.
    SharedArrayBuffer(&'a Vec<u8>),
    /// Iterator helper payload.
    Iterator(&'a JsIterator),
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
        }
    }
}

/// Mutable view of any heap cell, by kind.
pub enum CellMut<'a> {
    /// String payload.
    String(&'a mut JsString),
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
    ArrayBuffer(&'a mut JsArrayBuffer),
    /// Typed array payload.
    TypedArray(&'a mut JsTypedArray),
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
    BigInt(i128),
    /// `DataView` payload.
    DataView(&'a mut JsDataView),
    /// `SharedArrayBuffer` bytes.
    SharedArrayBuffer(&'a mut Vec<u8>),
    /// Iterator helper payload.
    Iterator(&'a mut JsIterator),
}

/// Generates a read accessor and a mutable accessor for a payload kind.
macro_rules! payload_accessors {
    ($($variant:ident => $get:ident, $get_mut:ident, $ty:ty;)*) => {
        impl super::Heap {
            $(
                #[doc = concat!("Returns the `", stringify!($variant), "` payload of `handle`.")]
                #[inline]
                pub fn $get(&self, handle: Handle) -> Option<&$ty> {
                    match self.slot_ref(handle)? {
                        HeapObject::$variant(p) => {
                            let r: &$ty = p;
                            Some(r)
                        }
                        _ => None,
                    }
                }

                #[doc = concat!("Returns the `", stringify!($variant), "` payload of `handle` for modification.")]
                #[doc = ""]
                #[doc = "Runs the write barrier for the cell."]
                #[inline]
                pub fn $get_mut(&mut self, handle: Handle) -> Option<&mut $ty> {
                    match self.slot_mut_for_write(handle)? {
                        HeapObject::$variant(p) => {
                            let r: &mut $ty = p;
                            Some(r)
                        }
                        _ => None,
                    }
                }
            )*
        }
    };
}

payload_accessors! {
    String => js_string, js_string_mut, JsString;
    Promise => promise, promise_mut, JsPromise;
    Map => map, map_mut, JsMap;
    Set => js_set, js_set_mut, JsSet;
    Symbol => symbol, symbol_mut, JsSymbol;
    ArrayBuffer => array_buffer, array_buffer_mut, JsArrayBuffer;
    TypedArray => typed_array, typed_array_mut, JsTypedArray;
    RegExp => regexp, regexp_mut, JsRegExp;
    Generator => generator, generator_mut, JsGenerator;
    Proxy => proxy, proxy_mut, JsProxy;
    WeakMap => weak_map, weak_map_mut, JsWeakMap;
    WeakSet => weak_set, weak_set_mut, JsWeakSet;
    WeakRef => weak_ref, weak_ref_mut, JsWeakRef;
    FinalizationRegistry => finalization_registry, finalization_registry_mut, JsFinalizationRegistry;
    DataView => data_view, data_view_mut, JsDataView;
    SharedArrayBuffer => shared_buffer, shared_buffer_mut, Vec<u8>;
    Iterator => iterator, iterator_mut, JsIterator;
}

impl super::Heap {
    /// Returns the stored cell for `handle`.
    #[inline]
    fn slot_ref(&self, handle: Handle) -> Option<&HeapObject> {
        self.slots.get(handle.index() as usize)?.as_ref()
    }

    /// Returns the stored cell for `handle` after the write barrier and fast-path invalidation.
    #[inline]
    fn slot_mut_for_write(&mut self, handle: Handle) -> Option<&mut HeapObject> {
        self.get_mut(handle)
    }

    /// Returns `true` if `handle` refers to a live cell.
    #[inline]
    pub fn is_live(&self, handle: Handle) -> bool {
        self.slot_ref(handle).is_some()
    }

    /// Returns the kind of the live cell at `handle`.
    #[inline]
    pub fn kind_of(&self, handle: Handle) -> Option<HeapKind> {
        self.slot_ref(handle).map(HeapObject::kind)
    }

    /// Returns a read-only view of the cell at `handle`.
    pub fn cell(&self, handle: Handle) -> Option<CellRef<'_>> {
        let idx = handle.index() as usize;
        Some(match self.slots.get(idx)?.as_ref()? {
            HeapObject::String(s) => CellRef::String(s),
            HeapObject::Object(o) => CellRef::Object(ObjView {
                o,
                row: self.inline_slots.get(idx)?,
            }),
            HeapObject::Array(a) => CellRef::Array(ArrayView { elems: a }),
            HeapObject::Function(f) => CellRef::Function(FnView { f }),
            HeapObject::NativeFn(id) => CellRef::NativeFn(*id),
            HeapObject::Promise(p) => CellRef::Promise(p),
            HeapObject::Map(m) => CellRef::Map(m),
            HeapObject::Set(s) => CellRef::Set(s),
            HeapObject::Symbol(s) => CellRef::Symbol(s),
            HeapObject::ArrayBuffer(b) => CellRef::ArrayBuffer(b),
            HeapObject::TypedArray(t) => CellRef::TypedArray(t),
            HeapObject::RegExp(r) => CellRef::RegExp(r),
            HeapObject::Generator(g) => CellRef::Generator(g),
            HeapObject::Proxy(p) => CellRef::Proxy(p),
            HeapObject::WeakMap(w) => CellRef::WeakMap(w),
            HeapObject::WeakSet(w) => CellRef::WeakSet(w),
            HeapObject::WeakRef(w) => CellRef::WeakRef(w),
            HeapObject::FinalizationRegistry(f) => CellRef::FinalizationRegistry(f),
            HeapObject::BigInt(n) => CellRef::BigInt(*n),
            HeapObject::DataView(d) => CellRef::DataView(d),
            HeapObject::SharedArrayBuffer(b) => CellRef::SharedArrayBuffer(b),
            HeapObject::Iterator(i) => CellRef::Iterator(i),
        })
    }

    /// Returns a mutable view of the cell at `handle`.
    ///
    /// Runs the write barrier for the cell.
    pub fn cell_mut(&mut self, handle: Handle) -> Option<CellMut<'_>> {
        let idx = handle.index() as usize;
        self.prepare_write(idx);
        let row = self.inline_slots.get_mut(idx);
        Some(match self.slots.get_mut(idx)?.as_mut()? {
            HeapObject::String(s) => CellMut::String(s),
            HeapObject::Object(o) => CellMut::Object(ObjViewMut { o, row: row? }),
            HeapObject::Array(a) => CellMut::Array(ArrayViewMut { elems: a }),
            HeapObject::Function(f) => CellMut::Function(FnViewMut { f }),
            HeapObject::NativeFn(id) => CellMut::NativeFn(*id),
            HeapObject::Promise(p) => CellMut::Promise(p),
            HeapObject::Map(m) => CellMut::Map(m),
            HeapObject::Set(s) => CellMut::Set(s),
            HeapObject::Symbol(s) => CellMut::Symbol(s),
            HeapObject::ArrayBuffer(b) => CellMut::ArrayBuffer(b),
            HeapObject::TypedArray(t) => CellMut::TypedArray(t),
            HeapObject::RegExp(r) => CellMut::RegExp(r),
            HeapObject::Generator(g) => CellMut::Generator(g),
            HeapObject::Proxy(p) => CellMut::Proxy(p),
            HeapObject::WeakMap(w) => CellMut::WeakMap(w),
            HeapObject::WeakSet(w) => CellMut::WeakSet(w),
            HeapObject::WeakRef(w) => CellMut::WeakRef(w),
            HeapObject::FinalizationRegistry(f) => CellMut::FinalizationRegistry(f),
            HeapObject::BigInt(n) => CellMut::BigInt(*n),
            HeapObject::DataView(d) => CellMut::DataView(d),
            HeapObject::SharedArrayBuffer(b) => CellMut::SharedArrayBuffer(b),
            HeapObject::Iterator(i) => CellMut::Iterator(i),
        })
    }

    /// Returns a read-only view of the ordinary object at `handle`.
    #[inline]
    pub fn obj(&self, handle: Handle) -> Option<ObjView<'_>> {
        let idx = handle.index() as usize;
        match self.slots.get(idx)?.as_ref()? {
            HeapObject::Object(o) => Some(ObjView {
                o,
                row: self.inline_slots.get(idx)?,
            }),
            _ => None,
        }
    }

    /// Returns a mutable view of the ordinary object at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn obj_mut(&mut self, handle: Handle) -> Option<ObjViewMut<'_>> {
        let idx = handle.index() as usize;
        self.prepare_write(idx);
        let row = self.inline_slots.get_mut(idx)?;
        match self.slots.get_mut(idx)?.as_mut()? {
            HeapObject::Object(o) => Some(ObjViewMut { o, row }),
            _ => None,
        }
    }

    /// Returns a read-only view of the dense array at `handle`.
    #[inline]
    pub fn array(&self, handle: Handle) -> Option<ArrayView<'_>> {
        match self.slot_ref(handle)? {
            HeapObject::Array(a) => Some(ArrayView { elems: a }),
            _ => None,
        }
    }

    /// Returns a mutable view of the dense array at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn array_mut(&mut self, handle: Handle) -> Option<ArrayViewMut<'_>> {
        match self.slot_mut_for_write(handle)? {
            HeapObject::Array(a) => Some(ArrayViewMut { elems: a }),
            _ => None,
        }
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
        match self.slot_mut_for_write(handle)? {
            HeapObject::Array(a) => Some(f(a)),
            _ => None,
        }
    }

    /// Returns a read-only view of the bytecode closure at `handle`.
    #[inline]
    pub fn func(&self, handle: Handle) -> Option<FnView<'_>> {
        match self.slot_ref(handle)? {
            HeapObject::Function(f) => Some(FnView { f }),
            _ => None,
        }
    }

    /// Returns a mutable view of the bytecode closure at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn func_mut(&mut self, handle: Handle) -> Option<FnViewMut<'_>> {
        match self.slot_mut_for_write(handle)? {
            HeapObject::Function(f) => Some(FnViewMut { f }),
            _ => None,
        }
    }

    /// Returns the native function id stored at `handle`.
    #[inline]
    pub fn native_fn(&self, handle: Handle) -> Option<NativeFnId> {
        match self.slot_ref(handle)? {
            HeapObject::NativeFn(id) => Some(*id),
            _ => None,
        }
    }

    /// Returns the `BigInt` value stored at `handle`.
    #[inline]
    pub fn bigint(&self, handle: Handle) -> Option<i128> {
        match self.slot_ref(handle)? {
            HeapObject::BigInt(n) => Some(*n),
            _ => None,
        }
    }

    /// Returns the `[[Prototype]]` of an ordinary object or closure.
    #[inline]
    pub fn proto_of(&self, handle: Handle) -> Option<Handle> {
        match self.slot_ref(handle)? {
            HeapObject::Object(o) => o.proto,
            HeapObject::Function(f) => f.proto,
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
        {
            let Some(mut o) = heap.obj_mut(h) else {
                return Err(crate::error::EcmaError::OutOfMemory);
            };
            for i in 0..8u32 {
                o.set_slot(i, JsValue::from_f64(f64::from(i)));
            }
            o.set_extensible(false);
        }
        let Some(o) = heap.obj(h) else {
            return Err(crate::error::EcmaError::OutOfMemory);
        };
        assert_eq!(o.slot_len(), 8);
        assert!(o.has_overflow());
        assert_eq!(o.slot(2), Some(JsValue::from_f64(2.0)));
        assert_eq!(o.slot(7), Some(JsValue::from_f64(7.0)));
        assert_eq!(o.slot(8), None);
        assert_eq!(o.proto(), Some(proto));
        assert!(!o.extensible());
        assert!(!o.is_dict());
        assert_eq!(heap.get_object_slot(h, 7), Some(JsValue::from_f64(7.0)));
        Ok(())
    }

    #[test]
    fn obj_view_descriptor_set_and_clear() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let h = heap.alloc_object(None)?;
        let desc = PropertyDescriptor::default();
        if let Some(mut o) = heap.obj_mut(h) {
            o.set_descriptor(0, Some(desc));
        }
        assert_eq!(heap.obj(h).and_then(|o| o.descriptor(0)), Some(desc));
        if let Some(mut o) = heap.obj_mut(h) {
            o.set_descriptor(0, None);
        }
        assert!(heap.obj(h).is_some_and(|o| !o.has_descriptors()));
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
        let idx = h.index() as usize;
        if let Some(g) = heap.slot_gen.get_mut(idx) {
            *g = crate::heap::GEN_OLD;
        }
        let _ = heap.obj_mut(h);
        assert_eq!(heap.slot_gen.get(idx).copied(), Some(crate::heap::GEN_REMEMBERED));
        assert!(heap.remembered_set.contains(&(idx as u32)));
        Ok(())
    }
}
