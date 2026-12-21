//! Bounded heap storage with tracing mark-sweep garbage collection.

use std::collections::{HashMap, VecDeque};

use crate::error::{EcmaError, EcmaResult};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::shape::{ShapeId, ShapeTable};
use crate::value::{Handle, HeapKind, JsValue};

/// Default maximum heap size (16 MiB).
pub const DEFAULT_MAX_HEAP_BYTES: usize = 16 * 1024 * 1024;

/// Estimated base size charged per object slot entry.
const VALUE_BYTES: usize = 8;

/// Estimated base overhead charged per heap allocation.
const HEADER_BYTES: usize = 32;

/// Identifier referencing a native or host-registered function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeFnId(pub u32);

/// Identifier referencing a heap-tracked mutable upvalue cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UpvalueId(pub u32);

/// Ordinary ECMAScript object backed by a hidden class and fixed slot storage.
pub struct JsObject {
    /// Current hidden class describing property offsets.
    pub shape: ShapeId,
    /// Slot values indexed by [`Shape::slot_of`](crate::shape::Shape::slot_of).
    pub slots: Vec<JsValue>,
    /// Optional prototype object handle.
    pub proto: Option<Handle>,
    /// Lazily allocated descriptor metadata for non-default or accessor slots.
    pub descriptors: Option<Box<HashMap<u32, PropertyDescriptor>>>,
    /// Lazily allocated private field/method slot table (`#name`).
    pub private_fields: Option<Box<HashMap<String, JsValue>>>,
    /// Whether this object has been frozen via `Object.freeze`.
    pub frozen: bool,
    /// Optional opaque Rust state attached by the embedder.
    pub host_data: Option<Box<dyn HostData>>,
}

impl std::fmt::Debug for JsObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsObject")
            .field("shape", &self.shape)
            .field("slots", &self.slots)
            .field("proto", &self.proto)
            .field("descriptors", &self.descriptors)
            .field("has_private_fields", &self.private_fields.is_some())
            .field("frozen", &self.frozen)
            .field("has_host_data", &self.host_data.is_some())
            .finish()
    }
}

/// ECMAScript closure referencing a compiled bytecode prototype and upvalue cells.
#[derive(Debug, Clone)]
pub struct JsClosure {
    /// Index into the VM's function prototype table.
    pub proto_id: u32,
    /// Captured upvalue cell identifiers.
    pub upvalues: Vec<UpvalueId>,
    /// Whether this function is declared `async`.
    pub is_async: bool,
    /// Whether this function is declared as a generator (`function*`).
    pub is_generator: bool,
    /// Prototype object attached to constructors (`class` / `function`).
    pub prototype: Option<Handle>,
    /// Own property bag for constructor/function static properties and methods.
    pub props: Option<Handle>,
    /// Parent constructor handle for `class extends`.
    pub super_ctor: Option<Handle>,
    /// Bound `this` value (used by arrow functions).
    pub bound_this: Option<JsValue>,
}

/// Lifecycle state of an ECMAScript `Promise`.
#[derive(Debug, Clone)]
pub enum PromiseState {
    /// Not yet settled.
    Pending,
    /// Settled with a fulfillment value.
    Fulfilled(JsValue),
    /// Settled with a rejection reason.
    Rejected(JsValue),
}

/// Handler registered on a `Promise` for `then`/`catch` or suspended `await`.
#[derive(Debug, Clone)]
pub enum PromiseReaction {
    /// Derived promise reaction registered by `Promise.prototype.then` or `.catch`.
    Then {
        /// Derived promise to settle after running the callback.
        result_promise: Handle,
        /// Optional fulfillment callback.
        on_fulfilled: Option<JsValue>,
        /// Optional rejection callback.
        on_rejected: Option<JsValue>,
    },
    /// Suspended `async` function frame awaiting this promise.
    Await {
        /// Continuation identifier stored in the VM.
        continuation_id: u64,
    },
}

/// Lifecycle state of a generator or async generator object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratorState {
    /// Created, not yet executed.
    SuspendedStart,
    /// Paused at a `yield` expression.
    SuspendedYield,
    /// Currently executing.
    Executing,
    /// Finished via `return`, uncaught `throw`, or falling off the end.
    Completed,
}

/// Saved execution frame for an ECMAScript generator or async generator.
#[derive(Debug, Clone)]
pub struct JsGenerator {
    /// Compiled bytecode prototype identifier.
    pub proto_id: u32,
    /// Next instruction pointer to resume from.
    pub ip: usize,
    /// Register file snapshot.
    pub regs: Vec<JsValue>,
    /// Boxed local upvalue cell table snapshot.
    pub boxed: Vec<Option<UpvalueId>>,
    /// Whether any local in `boxed` is captured.
    pub has_boxed: bool,
    /// Captured upvalues from enclosing scopes.
    pub upvalues: Vec<UpvalueId>,
    /// Bound `this` value.
    pub this_val: JsValue,
    /// Saved exception handler stack: `(catch_target, catch_reg, finally_target)`.
    pub try_stack: Vec<(u32, u16, u32)>,
    /// Destination register that receives the argument passed to `.next(val)`.
    pub yield_dst: u16,
    /// Current lifecycle state.
    pub state: GeneratorState,
    /// Whether this generator is an `async function*`.
    pub is_async: bool,
}

/// ECMAScript `Promise` object.
#[derive(Debug, Clone)]
pub struct JsPromise {
    /// Current settlement state.
    pub state: PromiseState,
    /// Reactions waiting for this promise to settle.
    pub reactions: Vec<PromiseReaction>,
}

/// ECMAScript `Map` backed by insertion-ordered key/value entries.
#[derive(Debug, Clone, Default)]
pub struct JsMap {
    /// Ordered list of `(key, value)` pairs.
    pub entries: Vec<(JsValue, JsValue)>,
}

/// ECMAScript `Set` backed by insertion-ordered unique values.
#[derive(Debug, Clone, Default)]
pub struct JsSet {
    /// Ordered list of unique entries.
    pub entries: Vec<JsValue>,
}

/// Unique ECMAScript `Symbol` value.
#[derive(Debug, Clone)]
pub struct JsSymbol {
    /// Monotonically assigned symbol identifier.
    pub id: u64,
    /// Optional human-readable description string.
    pub description: Option<String>,
}

/// Element layout for a typed array view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedArrayKind {
    /// Unsigned 8-bit integer elements (`Uint8Array`).
    Uint8,
    /// IEEE-754 32-bit floating-point elements (`Float32Array`).
    Float32,
}

impl TypedArrayKind {
    /// Returns the element size in bytes.
    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Uint8 => 1,
            Self::Float32 => 4,
        }
    }
}

/// View over an [`HeapObject::ArrayBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct JsTypedArray {
    /// Element interpretation (`Uint8` or `Float32`).
    pub kind: TypedArrayKind,
    /// Backing `ArrayBuffer` heap handle.
    pub buffer: Handle,
    /// Byte offset into the backing buffer.
    pub byte_offset: usize,
    /// Number of elements exposed by this view.
    pub length: usize,
}

/// ECMAScript `RegExp` object backed by a compiled `regexr::Regex`.
#[derive(Debug, Clone)]
pub struct JsRegExp {
    /// Original pattern source string.
    pub source: String,
    /// Normalized flags string (`g`, `i`, `m`, `s`).
    pub flags: String,
    /// Whether case-insensitive matching (`i`) is enabled.
    pub ignore_case: bool,
    /// Whether multiline matching (`m`) is enabled.
    pub multiline: bool,
    /// Whether dot-all matching (`s`) is enabled.
    pub dot_all: bool,
    /// Whether global sticky progression (`g`) is enabled.
    pub global: bool,
    /// Current `lastIndex` offset (byte index in UTF-8 input) for `g` mode.
    pub last_index: usize,
    /// Compiled `regexr` matcher.
    pub regex: std::sync::Arc<regexr::Regex>,
}

/// Heap-allocated object variants managed by [`Heap`].
#[derive(Debug)]
pub enum HeapObject {
    /// UTF-8 string value.
    String(String),
    /// Property-bearing object.
    Object(JsObject),
    /// Dense array.
    Array(Vec<JsValue>),
    /// Compiled closure.
    Function(JsClosure),
    /// Native or host function reference.
    NativeFn(NativeFnId),
    /// Promise object.
    Promise(JsPromise),
    /// Map collection.
    Map(JsMap),
    /// Set collection.
    Set(JsSet),
    /// Unique symbol value.
    Symbol(JsSymbol),
    /// Raw byte buffer (`ArrayBuffer`).
    ArrayBuffer(Vec<u8>),
    /// Typed array view (`Uint8Array`, `Float32Array`).
    TypedArray(JsTypedArray),
    /// Regular expression (`RegExp`).
    RegExp(JsRegExp),
    /// Generator or async generator object.
    Generator(JsGenerator),
}

impl HeapObject {
    /// Returns the [`HeapKind`] matching this variant.
    pub const fn kind(&self) -> HeapKind {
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
        }
    }

    /// Estimates the byte footprint accounted against `max_heap_bytes`.
    pub fn byte_size(&self) -> usize {
        HEADER_BYTES
            + match self {
                Self::String(s) => s.len(),
                Self::Object(o) => {
                    let priv_len = o.private_fields.as_ref().map_or(0, |m| m.len());
                    o.slots
                        .len()
                        .saturating_add(priv_len)
                        .saturating_mul(VALUE_BYTES)
                }
                Self::Array(a) => a.len().saturating_mul(VALUE_BYTES),
                Self::Function(f) => f.upvalues.len().saturating_mul(8),
                Self::NativeFn(_) => 8,
                Self::Promise(p) => p.reactions.len().saturating_mul(24),
                Self::Map(m) => m.entries.len().saturating_mul(VALUE_BYTES * 2),
                Self::Set(s) => s.entries.len().saturating_mul(VALUE_BYTES),
                Self::Symbol(sym) => 8 + sym.description.as_ref().map_or(0, String::len),
                Self::ArrayBuffer(buf) => buf.len(),
                Self::TypedArray(_) => 24,
                Self::RegExp(re) => re.source.len().saturating_add(re.flags.len()),
                Self::Generator(g) => g.regs.len().saturating_mul(VALUE_BYTES),
            }
    }
}

/// Bounded mark-sweep heap for ECMAScript objects and mutable upvalue cells.
#[derive(Debug)]
pub struct Heap {
    slots: Vec<Option<HeapObject>>,
    marks: Vec<bool>,
    free_list: Vec<u32>,
    upvalues: Vec<Option<JsValue>>,
    upvalue_marks: Vec<bool>,
    upvalue_free_list: Vec<u32>,
    live_bytes: usize,
    max_heap_bytes: usize,
    gc_runs: u64,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_HEAP_BYTES)
    }
}

impl Heap {
    /// Creates a heap capped at `max_heap_bytes`.
    pub fn new(max_heap_bytes: usize) -> Self {
        Self {
            slots: Vec::new(),
            marks: Vec::new(),
            free_list: Vec::new(),
            upvalues: Vec::new(),
            upvalue_marks: Vec::new(),
            upvalue_free_list: Vec::new(),
            live_bytes: 0,
            max_heap_bytes,
            gc_runs: 0,
        }
    }

    /// Returns the number of bytes currently considered live on the heap.
    #[inline]
    pub const fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    /// Returns the configured maximum heap limit in bytes.
    #[inline]
    pub const fn max_heap_bytes(&self) -> usize {
        self.max_heap_bytes
    }

    /// Returns the number of completed mark-sweep GC cycles.
    #[inline]
    pub const fn gc_runs(&self) -> u64 {
        self.gc_runs
    }

    /// Checks whether adding `extra` bytes would exceed `max_heap_bytes`.
    pub fn check_budget(&self, extra: usize) -> EcmaResult<()> {
        match self.live_bytes.checked_add(extra) {
            Some(total) if total <= self.max_heap_bytes => Ok(()),
            _ => Err(EcmaError::OutOfMemory),
        }
    }

    /// Allocates a heap object, failing closed with [`EcmaError::OutOfMemory`] if capped.
    pub fn alloc(&mut self, obj: HeapObject) -> EcmaResult<Handle> {
        let size = obj.byte_size();
        self.check_budget(size)?;
        let kind = obj.kind();
        let index = if let Some(idx) = self.free_list.pop() {
            if let Some(slot) = self.slots.get_mut(idx as usize) {
                *slot = Some(obj);
            }
            if let Some(mark) = self.marks.get_mut(idx as usize) {
                *mark = false;
            }
            idx
        } else {
            let idx = u32::try_from(self.slots.len()).map_err(|_| EcmaError::OutOfMemory)?;
            self.slots.push(Some(obj));
            self.marks.push(false);
            idx
        };
        self.live_bytes = self.live_bytes.saturating_add(size);
        Ok(Handle::new(kind, index))
    }

    /// Allocates a heap-tracked mutable upvalue cell initialized to `value`.
    pub fn alloc_upvalue(&mut self, value: JsValue) -> EcmaResult<UpvalueId> {
        self.check_budget(VALUE_BYTES)?;
        let idx = if let Some(free) = self.upvalue_free_list.pop() {
            if let Some(slot) = self.upvalues.get_mut(free as usize) {
                *slot = Some(value);
            }
            if let Some(mark) = self.upvalue_marks.get_mut(free as usize) {
                *mark = false;
            }
            free
        } else {
            let idx = u32::try_from(self.upvalues.len()).map_err(|_| EcmaError::OutOfMemory)?;
            self.upvalues.push(Some(value));
            self.upvalue_marks.push(false);
            idx
        };
        self.live_bytes = self.live_bytes.saturating_add(VALUE_BYTES);
        Ok(UpvalueId(idx))
    }

    /// Reads the value stored in an upvalue cell.
    #[inline]
    pub fn get_upvalue(&self, id: UpvalueId) -> JsValue {
        self.upvalues
            .get(id.0 as usize)
            .and_then(|v| *v)
            .unwrap_or_else(JsValue::undefined)
    }

    /// Updates the value stored in an upvalue cell.
    #[inline]
    pub fn set_upvalue(&mut self, id: UpvalueId, value: JsValue) {
        if let Some(slot) = self.upvalues.get_mut(id.0 as usize) {
            *slot = Some(value);
        }
    }

    /// Allocates a string object.
    pub fn alloc_string(&mut self, s: impl Into<String>) -> EcmaResult<JsValue> {
        let handle = self.alloc(HeapObject::String(s.into()))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates an empty ordinary object with root shape.
    pub fn alloc_object(&mut self, proto: Option<Handle>) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Object(JsObject {
            shape: ShapeId::ROOT,
            slots: Vec::new(),
            proto,
            descriptors: None,
            private_fields: None,
            frozen: false,
            host_data: None,
        }))
    }

    /// Allocates a dense array object.
    pub fn alloc_array(&mut self, elements: Vec<JsValue>) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Array(elements))
    }

    /// Allocates a pending promise object.
    pub fn alloc_promise(&mut self) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Promise(JsPromise {
            state: PromiseState::Pending,
            reactions: Vec::new(),
        }))
    }

    /// Borrows a heap object by handle.
    #[inline]
    pub fn get(&self, handle: Handle) -> Option<&HeapObject> {
        self.slots.get(handle.index() as usize)?.as_ref()
    }

    /// Mutably borrows a heap object by handle.
    #[inline]
    pub fn get_mut(&mut self, handle: Handle) -> Option<&mut HeapObject> {
        self.slots.get_mut(handle.index() as usize)?.as_mut()
    }

    /// Returns the string contents if `value` is a string handle.
    #[inline]
    pub fn as_str(&self, value: JsValue) -> Option<&str> {
        let handle = value.as_handle()?;
        if handle.kind() != HeapKind::String {
            return None;
        }
        match self.get(handle)? {
            HeapObject::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Charges delta bytes when a mutable container grows (arrays, maps, sets, object slots).
    pub fn grow_accounting(&mut self, delta: usize) -> EcmaResult<()> {
        self.check_budget(delta)?;
        self.live_bytes = self.live_bytes.saturating_add(delta);
        Ok(())
    }

    /// Releases delta bytes when a mutable container shrinks.
    pub fn shrink_accounting(&mut self, delta: usize) {
        self.live_bytes = self.live_bytes.saturating_sub(delta);
    }

    /// Sets a named property on an ordinary object, transitioning its hidden class if needed.
    ///
    /// Respects frozen objects and non-writable data descriptors by leaving the
    /// existing slot unchanged (sloppy-mode semantics).
    pub fn set_property(
        &mut self,
        handle: Handle,
        key: &str,
        value: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        let (shape, slot_count, frozen, existing_slot, writable) = match self.get(handle) {
            Some(HeapObject::Object(o)) => {
                let existing = shapes.lookup(o.shape, key);
                let writable = existing
                    .and_then(|s| o.descriptors.as_ref()?.get(&s))
                    .is_none_or(|d| matches!(d.kind, PropertyKind::Data) && d.attrs.writable);
                (o.shape, o.slots.len(), o.frozen, existing, writable)
            }
            _ => {
                return Err(EcmaError::TypeError(
                    "Cannot set property on non-object".into(),
                ));
            }
        };
        if let Some(slot) = existing_slot {
            if !writable {
                return Ok(slot);
            }
            if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
                if o.slots.len() <= slot as usize {
                    o.slots.resize(slot as usize + 1, JsValue::undefined());
                }
                if let Some(s) = o.slots.get_mut(slot as usize) {
                    *s = value;
                }
            }
            return Ok(slot);
        }
        if frozen {
            return Ok(0);
        }
        let (new_shape, slot, added) = shapes.try_transition(shape, key)?;
        if added && slot as usize >= slot_count {
            self.grow_accounting(VALUE_BYTES)?;
        }
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            o.shape = new_shape;
            if o.slots.len() <= slot as usize {
                o.slots.resize(slot as usize + 1, JsValue::undefined());
            }
            if let Some(s) = o.slots.get_mut(slot as usize) {
                *s = value;
            }
        }
        Ok(slot)
    }

    /// Defines or redefines a property with an explicit [`PropertyDescriptor`].
    pub fn define_property(
        &mut self,
        handle: Handle,
        key: &str,
        value: JsValue,
        desc: PropertyDescriptor,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        let (shape, slot_count, frozen, existing_slot, existing_desc, existing_val) = match self
            .get(handle)
        {
            Some(HeapObject::Object(o)) => {
                let existing = shapes.lookup(o.shape, key);
                let existing_desc = existing.and_then(|s| o.descriptors.as_ref()?.get(&s).copied());
                let existing_val = existing
                    .and_then(|s| o.slots.get(s as usize).copied())
                    .unwrap_or_else(JsValue::undefined);
                (
                    o.shape,
                    o.slots.len(),
                    o.frozen,
                    existing,
                    existing_desc,
                    existing_val,
                )
            }
            _ => {
                return Err(EcmaError::TypeError(
                    "Cannot define property on non-object".into(),
                ));
            }
        };
        if existing_slot.is_none() && frozen {
            return Err(EcmaError::TypeError(format!(
                "Cannot define property '{key}': object is frozen"
            )));
        }
        if let Some(prev) = existing_desc
            && !prev.attrs.configurable
        {
            if desc.attrs.configurable
                || desc.attrs.enumerable != prev.attrs.enumerable
                || desc.kind != prev.kind
                || (!prev.attrs.writable && desc.attrs.writable)
            {
                return Err(EcmaError::TypeError(format!(
                    "Cannot redefine non-configurable property '{key}'"
                )));
            }
            if matches!(prev.kind, PropertyKind::Data) && !prev.attrs.writable {
                let same_value = value.to_bits() == existing_val.to_bits()
                    || (value.as_f64().is_some_and(f64::is_nan)
                        && existing_val.as_f64().is_some_and(f64::is_nan));
                if !same_value {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot redefine non-configurable property '{key}'"
                    )));
                }
                return Ok(existing_slot.unwrap_or(0));
            }
        }
        let (new_shape, slot, added) = shapes.try_transition(shape, key)?;
        if added && slot as usize >= slot_count {
            self.grow_accounting(VALUE_BYTES)?;
        }
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            o.shape = new_shape;
            if o.slots.len() <= slot as usize {
                o.slots.resize(slot as usize + 1, JsValue::undefined());
            }
            if let Some(s) = o.slots.get_mut(slot as usize) {
                *s = match desc.kind {
                    PropertyKind::Data => value,
                    PropertyKind::Accessor { .. } => JsValue::undefined(),
                };
            }
            if desc.is_non_default() {
                o.descriptors
                    .get_or_insert_with(|| Box::new(HashMap::new()))
                    .insert(slot, desc);
            } else if let Some(map) = o.descriptors.as_mut() {
                map.remove(&slot);
            }
        }
        Ok(slot)
    }

    /// Returns the own slot value and [`PropertyDescriptor`] for `key`, if present.
    pub fn get_property_descriptor(
        &self,
        handle: Handle,
        key: &str,
        shapes: &ShapeTable,
    ) -> Option<(JsValue, PropertyDescriptor)> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        let slot = shapes.lookup(o.shape, key)?;
        let val = o
            .slots
            .get(slot as usize)
            .copied()
            .unwrap_or_else(JsValue::undefined);
        let desc = o
            .descriptors
            .as_ref()
            .and_then(|d| d.get(&slot).copied())
            .unwrap_or_else(PropertyDescriptor::data_default);
        Some((val, desc))
    }

    /// Returns `true` if `slot` on `handle` is enumerable (defaults to `true`).
    #[inline]
    pub fn is_enumerable_slot(&self, handle: Handle, slot: u32) -> bool {
        match self.get(handle) {
            Some(HeapObject::Object(o)) => o
                .descriptors
                .as_ref()
                .and_then(|d| d.get(&slot))
                .is_none_or(|desc| desc.attrs.enumerable),
            _ => true,
        }
    }

    /// Freezes an ordinary object (`Object.freeze`): forbids new properties and
    /// marks all existing own properties non-configurable (and data properties
    /// non-writable).
    pub fn freeze_object(&mut self, handle: Handle, shapes: &ShapeTable) -> EcmaResult<()> {
        let slot_count = match self.get(handle) {
            Some(HeapObject::Object(o)) => shapes.get(o.shape).map_or(0, |s| s.slot_count()),
            _ => return Ok(()),
        };
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            o.frozen = true;
            if slot_count > 0 {
                let descs = o
                    .descriptors
                    .get_or_insert_with(|| Box::new(HashMap::new()));
                for slot in 0..slot_count as u32 {
                    let entry = descs
                        .entry(slot)
                        .or_insert_with(PropertyDescriptor::data_default);
                    entry.attrs.configurable = false;
                    if matches!(entry.kind, PropertyKind::Data) {
                        entry.attrs.writable = false;
                    }
                }
            }
        }
        Ok(())
    }

    /// Attaches opaque Rust [`HostData`] to an ordinary object.
    pub fn set_host_data(&mut self, handle: Handle, data: Box<dyn HostData>) -> EcmaResult<()> {
        match self.get_mut(handle) {
            Some(HeapObject::Object(o)) => {
                o.host_data = Some(data);
                Ok(())
            }
            _ => Err(EcmaError::TypeError(
                "Cannot attach host data to non-object".into(),
            )),
        }
    }

    /// Returns a typed reference to the object's attached [`HostData`].
    pub fn host_data<T: HostData>(&self, handle: Handle) -> Option<&T> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        o.host_data.as_deref()?.as_any().downcast_ref::<T>()
    }

    /// Returns a typed mutable reference to the object's attached [`HostData`].
    pub fn host_data_mut<T: HostData>(&mut self, handle: Handle) -> Option<&mut T> {
        let HeapObject::Object(o) = self.get_mut(handle)? else {
            return None;
        };
        o.host_data.as_deref_mut()?.as_any_mut().downcast_mut::<T>()
    }

    /// Removes and returns the object's attached [`HostData`], if any.
    pub fn take_host_data(&mut self, handle: Handle) -> Option<Box<dyn HostData>> {
        let HeapObject::Object(o) = self.get_mut(handle)? else {
            return None;
        };
        o.host_data.take()
    }

    /// Initializes a private field or method slot (`#name`) on an object.
    pub fn init_private(&mut self, handle: Handle, key: &str, value: JsValue) -> EcmaResult<()> {
        let needs_grow = match self.get(handle) {
            Some(HeapObject::Object(o)) => o
                .private_fields
                .as_ref()
                .is_none_or(|m| !m.contains_key(key)),
            _ => {
                return Err(EcmaError::TypeError(format!(
                    "Cannot initialize private member '{key}' on non-object"
                )));
            }
        };
        if needs_grow {
            self.grow_accounting(VALUE_BYTES)?;
        }
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            o.private_fields
                .get_or_insert_with(|| Box::new(HashMap::new()))
                .insert(key.to_owned(), value);
        }
        Ok(())
    }

    /// Reads a private field or method slot (`#name`) from an object.
    pub fn get_private(&self, handle: Handle, key: &str) -> Option<JsValue> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        o.private_fields.as_ref()?.get(key).copied()
    }

    /// Writes an existing private field slot (`#name`) on an object.
    pub fn set_private(&mut self, handle: Handle, key: &str, value: JsValue) -> bool {
        let Some(HeapObject::Object(o)) = self.get_mut(handle) else {
            return false;
        };
        let Some(map) = o.private_fields.as_mut() else {
            return false;
        };
        if let Some(slot) = map.get_mut(key) {
            *slot = value;
            true
        } else {
            false
        }
    }

    /// Returns `true` if `handle` owns a private field or method named `key`.
    pub fn has_private(&self, handle: Handle, key: &str) -> bool {
        self.get_private(handle, key).is_some()
    }

    /// Returns the own property attributes for `key`, if `handle` is an ordinary object.
    pub fn get_property_attributes(
        &self,
        handle: Handle,
        key: &str,
        shapes: &ShapeTable,
    ) -> Option<PropertyAttributes> {
        self.get_property_descriptor(handle, key, shapes)
            .map(|(_, d)| d.attrs)
    }

    /// Gets a named property directly on an object (without prototype walk).
    pub fn get_own_property(
        &self,
        handle: Handle,
        key: &str,
        shapes: &ShapeTable,
    ) -> Option<JsValue> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        let slot = shapes.lookup(o.shape, key)?;
        o.slots.get(slot as usize).copied()
    }

    /// Runs tracing mark-sweep collection starting from `roots`.
    ///
    /// Returns the number of heap bytes reclaimed.
    pub fn collect_garbage(&mut self, roots: &[JsValue]) -> usize {
        self.marks.fill(false);
        self.upvalue_marks.fill(false);
        let mut worklist = VecDeque::new();
        for root in roots {
            if let Some(handle) = root.as_handle() {
                worklist.push_back(handle);
            }
        }

        while let Some(handle) = worklist.pop_front() {
            let idx = handle.index() as usize;
            let Some(mark) = self.marks.get_mut(idx) else {
                continue;
            };
            if *mark {
                continue;
            }
            *mark = true;
            if let Some(obj) = self.slots.get(idx).and_then(Option::as_ref) {
                Self::trace_object(obj, &self.upvalues, &mut self.upvalue_marks, &mut worklist);
            }
        }

        let before = self.live_bytes;
        let mut reclaimed = 0usize;

        for idx in 0..self.slots.len() {
            let is_marked = self.marks.get(idx).copied().unwrap_or(false);
            if !is_marked && let Some(obj) = self.slots.get_mut(idx).and_then(Option::take) {
                reclaimed = reclaimed.saturating_add(obj.byte_size());
                if let Ok(i) = u32::try_from(idx) {
                    self.free_list.push(i);
                }
            }
        }

        for idx in 0..self.upvalues.len() {
            let is_marked = self.upvalue_marks.get(idx).copied().unwrap_or(false);
            if !is_marked
                && let Some(slot) = self.upvalues.get_mut(idx)
                && slot.take().is_some()
            {
                reclaimed = reclaimed.saturating_add(VALUE_BYTES);
                if let Ok(i) = u32::try_from(idx) {
                    self.upvalue_free_list.push(i);
                }
            }
        }

        self.live_bytes = before.saturating_sub(reclaimed);
        self.gc_runs = self.gc_runs.saturating_add(1);
        reclaimed
    }

    fn trace_object(
        obj: &HeapObject,
        upvalues: &[Option<JsValue>],
        upvalue_marks: &mut [bool],
        worklist: &mut VecDeque<Handle>,
    ) {
        match obj {
            HeapObject::String(_)
            | HeapObject::NativeFn(_)
            | HeapObject::Symbol(_)
            | HeapObject::ArrayBuffer(_)
            | HeapObject::RegExp(_) => {}
            HeapObject::TypedArray(ta) => {
                worklist.push_back(ta.buffer);
            }
            HeapObject::Object(o) => {
                if let Some(proto) = o.proto {
                    worklist.push_back(proto);
                }
                for val in &o.slots {
                    if let Some(h) = val.as_handle() {
                        worklist.push_back(h);
                    }
                }
                if let Some(descs) = &o.descriptors {
                    for desc in descs.values() {
                        if let PropertyKind::Accessor { getter, setter } = desc.kind {
                            if let Some(g) = getter
                                && let Some(h) = g.as_handle()
                            {
                                worklist.push_back(h);
                            }
                            if let Some(s) = setter
                                && let Some(h) = s.as_handle()
                            {
                                worklist.push_back(h);
                            }
                        }
                    }
                }
                if let Some(private_fields) = &o.private_fields {
                    for val in private_fields.values() {
                        if let Some(h) = val.as_handle() {
                            worklist.push_back(h);
                        }
                    }
                }
                if let Some(host_data) = &o.host_data {
                    host_data.trace(&mut |val| {
                        if let Some(h) = val.as_handle() {
                            worklist.push_back(h);
                        }
                    });
                }
            }
            HeapObject::Array(elements) => {
                for val in elements {
                    if let Some(h) = val.as_handle() {
                        worklist.push_back(h);
                    }
                }
            }
            HeapObject::Function(f) => {
                if let Some(proto) = f.prototype {
                    worklist.push_back(proto);
                }
                if let Some(props) = f.props {
                    worklist.push_back(props);
                }
                if let Some(sup) = f.super_ctor {
                    worklist.push_back(sup);
                }
                if let Some(this_val) = f.bound_this
                    && let Some(h) = this_val.as_handle()
                {
                    worklist.push_back(h);
                }
                for uv in &f.upvalues {
                    if let Some(m) = upvalue_marks.get_mut(uv.0 as usize)
                        && !*m
                    {
                        *m = true;
                        if let Some(Some(val)) = upvalues.get(uv.0 as usize)
                            && let Some(h) = val.as_handle()
                        {
                            worklist.push_back(h);
                        }
                    }
                }
            }
            HeapObject::Promise(p) => {
                match p.state {
                    PromiseState::Pending => {}
                    PromiseState::Fulfilled(v) | PromiseState::Rejected(v) => {
                        if let Some(h) = v.as_handle() {
                            worklist.push_back(h);
                        }
                    }
                }
                for r in &p.reactions {
                    if let PromiseReaction::Then {
                        result_promise,
                        on_fulfilled,
                        on_rejected,
                    } = r
                    {
                        worklist.push_back(*result_promise);
                        if let Some(v) = on_fulfilled
                            && let Some(h) = v.as_handle()
                        {
                            worklist.push_back(h);
                        }
                        if let Some(v) = on_rejected
                            && let Some(h) = v.as_handle()
                        {
                            worklist.push_back(h);
                        }
                    }
                }
            }
            HeapObject::Generator(g) => {
                for val in &g.regs {
                    if let Some(h) = val.as_handle() {
                        worklist.push_back(h);
                    }
                }
                if let Some(h) = g.this_val.as_handle() {
                    worklist.push_back(h);
                }
                for uv in g.boxed.iter().flatten().chain(g.upvalues.iter()) {
                    if let Some(m) = upvalue_marks.get_mut(uv.0 as usize)
                        && !*m
                    {
                        *m = true;
                        if let Some(Some(val)) = upvalues.get(uv.0 as usize)
                            && let Some(h) = val.as_handle()
                        {
                            worklist.push_back(h);
                        }
                    }
                }
            }
            HeapObject::Map(m) => {
                for (k, v) in &m.entries {
                    if let Some(h) = k.as_handle() {
                        worklist.push_back(h);
                    }
                    if let Some(h) = v.as_handle() {
                        worklist.push_back(h);
                    }
                }
            }
            HeapObject::Set(s) => {
                for v in &s.entries {
                    if let Some(h) = v.as_handle() {
                        worklist.push_back(h);
                    }
                }
            }
        }
    }
}
