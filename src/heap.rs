//! Bounded heap storage with tracing mark-sweep garbage collection.
//!
//! # Garbage Collection Strategy
//!
//! `ecmar` uses a stop-the-world, tracing mark-sweep collector paired with an
//! ephemeron fixed-point pass and bounded heap accounting:
//!
//! - **Cycle collection via reachability tracing:** Every heap allocation
//!   (ordinary objects, arrays, closures, generators, promises, collections,
//!   typed arrays, proxies, and captured-variable contexts) is stored in a flat
//!   slot vector with an accompanying mark bit. Tracing begins from the VM's
//!   root set (globals, active register frames, saved root stack, microtask
//!   queue, and cached prototype handles). Unreachable reference cycles are
//!   reclaimed in full with zero reference-counting overhead.
//! - **Ephemeron fixed-point pass (`WeakMap`):** During the initial mark
//!   phase, reachable `WeakMap`, `WeakSet`, `WeakRef`, and
//!   `FinalizationRegistry` instances are recorded on side lists without
//!   strongly tracing their weak key/target slots. The collector then loops
//!   until convergence: whenever a key inside a reachable `WeakMap` is marked,
//!   its associated value is pushed onto the mark worklist and traced.
//! - **Weak reference clearing:** Once marking reaches a fixed point, every
//!   `WeakRef` pointing at an unmarked target is cleared to `None`, dead
//!   entries are pruned from reachable `WeakMap` and `WeakSet` tables, and
//!   their estimated byte footprints are returned to the heap accounting.
//! - **`FinalizationRegistry` microtask queuing:** Entries in reachable
//!   `FinalizationRegistry` instances whose targets remain unmarked are
//!   removed and returned as `(callback, held_value)` jobs to the VM. The VM
//!   enqueues those jobs onto its microtask queue so cleanup callbacks run
//!   after the collector releases its borrows, never re-entrantly during a
//!   sweep.
//! - **Bounded stop-the-world pause design:** Heap growth is strictly capped
//!   by `max_heap_bytes` (default [`DEFAULT_MAX_HEAP_BYTES`], 16 MiB). Each
//!   allocation and container resize checks the budget before mutating storage
//!   and fails closed with [`EcmaError::OutOfMemory`] when capped. Keeping
//!   live heaps bounded, slot arrays contiguous, and mark/sweep linear in
//!   slot count bounds pause duration without requiring a concurrent write
//!   barrier.

use std::borrow::Cow;
use std::sync::Arc;

use crate::atom::{AtomTable, PropertyKey};
use crate::error::{EcmaError, EcmaResult};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::property::{
    AccessorPair, HostData, PropertyAttributes, PropertyDescriptor, PropertyKind,
};
use crate::shape::{ShapeId, ShapeTable, SlotAttrs};
use crate::value::{Handle, HeapKind, JsValue};

mod view;

pub use view::{ArrayView, ArrayViewMut, CellMut, CellRef, FnView, FnViewMut, ObjView, ObjViewMut};

/// Minimum combined byte length before concatenation allocates a lazy [`JsString::Cons`] rope node.
pub const CONS_MIN_BYTES: usize = 32;

/// Maximum UTF-8 byte length stored inline inside [`JsString::Inline`] without a heap allocation.
pub const INLINE_STR_MAX_BYTES: usize = 22;

/// Minimum slice byte length before substring operations allocate a zero-copy [`JsString::Sliced`] view.
pub const SLICE_MIN_BYTES: usize = 4;

/// Minimum root backing buffer length (in bytes) before the slice retention guard applies.
pub const SLICE_RETENTION_PARENT_MIN_BYTES: usize = 256;

/// Copy a slice into a standalone flat string when `slice_len * SLICE_RETENTION_MAX_RATIO < parent_len`
/// on parents larger than [`SLICE_RETENTION_PARENT_MIN_BYTES`], preventing small slices from pinning huge buffers.
pub const SLICE_RETENTION_MAX_RATIO: usize = 8;

/// String storage representation supporting O(1) concatenation ropes and zero-copy slices.
#[derive(Debug)]
pub enum JsString {
    /// Small string stored inline inside the heap slot (`<= 22` UTF-8 bytes, zero Rust heap alloc/Drop).
    Inline {
        /// UTF-8 bytes (`buf[..len as usize]` is always valid UTF-8).
        buf: [u8; INLINE_STR_MAX_BYTES],
        /// Valid UTF-8 byte length (`<= 22`).
        len: u8,
        /// UTF-16 code unit length.
        utf16_len: u8,
        /// `true` when every byte is ASCII (`< 0x80`).
        is_ascii: bool,
    },
    /// Contiguous UTF-8 string owned directly as a `String` (zero extra allocation and no atomic refcount).
    Flat {
        /// Contiguous UTF-8 text.
        text: String,
        /// Cached UTF-16 code unit length.
        utf16_len: u32,
        /// `true` when every byte is ASCII (< 0x80).
        is_ascii: bool,
    },
    /// Contiguous UTF-8 string stored in an `Arc<str>`, promoted lazily when sliced.
    Shared {
        /// Contiguous UTF-8 text.
        text: Arc<str>,
        /// Cached UTF-16 code unit length.
        utf16_len: u32,
        /// `true` when every byte is ASCII (< 0x80).
        is_ascii: bool,
    },
    /// Zero-copy substring view into a flat `Arc<str>` (never holds a GC handle).
    Sliced {
        /// Backing contiguous UTF-8 buffer.
        parent: Arc<str>,
        /// Starting byte offset into `parent`.
        byte_start: u32,
        /// Byte length of the slice.
        byte_len: u32,
        /// Cached UTF-16 code unit length.
        utf16_len: u32,
        /// `true` when every byte in the slice is ASCII (< 0x80).
        is_ascii: bool,
    },
    /// Lazy concatenation rope node referencing two heap string handles.
    Cons {
        /// Left operand heap string handle.
        left: Handle,
        /// Right operand heap string handle.
        right: Handle,
        /// Combined byte length of `left` and `right`.
        byte_len: u32,
        /// Combined UTF-16 code unit length of `left` and `right`.
        utf16_len: u32,
        /// `true` when both operands are ASCII (< 0x80).
        is_ascii: bool,
    },
}

impl JsString {
    /// Constructs a [`JsString::Inline`] when `s.len() <= INLINE_STR_MAX_BYTES`, or [`JsString::Flat`] otherwise.
    #[inline]
    pub fn from_str_inline_or_flat(s: &str) -> Self {
        let len = s.len();
        if len <= INLINE_STR_MAX_BYTES {
            let mut buf = [0u8; INLINE_STR_MAX_BYTES];
            buf[..len].copy_from_slice(s.as_bytes());
            let is_ascii = s.is_ascii();
            let utf16_len = if is_ascii {
                len as u8
            } else {
                s.encode_utf16().count() as u8
            };
            return Self::Inline {
                buf,
                len: len as u8,
                utf16_len,
                is_ascii,
            };
        }
        let is_ascii = s.is_ascii();
        let utf16_len = if is_ascii {
            len
        } else {
            s.encode_utf16().count()
        } as u32;
        Self::Flat {
            text: s.to_owned(),
            utf16_len,
            is_ascii,
        }
    }

    /// Constructs a [`JsString::Inline`] when `text.len() <= INLINE_STR_MAX_BYTES`, or [`JsString::Flat`] otherwise.
    #[inline]
    pub fn from_flat(text: String) -> Self {
        if text.len() <= INLINE_STR_MAX_BYTES {
            return Self::from_str_inline_or_flat(&text);
        }
        let is_ascii = text.is_ascii();
        let utf16_len = if is_ascii {
            text.len()
        } else {
            text.encode_utf16().count()
        } as u32;
        Self::Flat {
            text,
            utf16_len,
            is_ascii,
        }
    }

    /// Returns the UTF-8 byte length of this string.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len as usize,
            Self::Flat { text, .. } => text.len(),
            Self::Shared { text, .. } => text.len(),
            Self::Sliced { byte_len, .. } | Self::Cons { byte_len, .. } => *byte_len as usize,
        }
    }

    /// Returns the cached UTF-16 code unit length in O(1).
    #[inline]
    pub const fn utf16_len(&self) -> usize {
        match self {
            Self::Inline { utf16_len, .. } => *utf16_len as usize,
            Self::Flat { utf16_len, .. }
            | Self::Shared { utf16_len, .. }
            | Self::Sliced { utf16_len, .. }
            | Self::Cons { utf16_len, .. } => *utf16_len as usize,
        }
    }

    /// Returns `true` when every byte in this string is ASCII (< 0x80).
    #[inline]
    pub const fn is_ascii(&self) -> bool {
        match self {
            Self::Inline { is_ascii, .. }
            | Self::Flat { is_ascii, .. }
            | Self::Shared { is_ascii, .. }
            | Self::Sliced { is_ascii, .. }
            | Self::Cons { is_ascii, .. } => *is_ascii,
        }
    }

    /// Returns a borrowed `&str` if this string is already inline, flat, shared, or sliced, or `None` for a rope.
    #[inline]
    pub fn as_flat_str(&self) -> Option<&str> {
        match self {
            Self::Inline { buf, len, .. } => std::str::from_utf8(&buf[..*len as usize]).ok(),
            Self::Flat { text, .. } => Some(text.as_str()),
            Self::Shared { text, .. } => Some(text),
            Self::Sliced {
                parent,
                byte_start,
                byte_len,
                ..
            } => {
                let start = *byte_start as usize;
                let end = start + *byte_len as usize;
                parent.get(start..end)
            }
            Self::Cons { .. } => None,
        }
    }
}

/// Default maximum heap size (16 MiB).
pub const DEFAULT_MAX_HEAP_BYTES: usize = 16 * 1024 * 1024;

/// Lower bound for the live-byte level that triggers a full GC (clamped to the heap cap).
const MIN_FULL_GC_TRIGGER: usize = 4 * 1024 * 1024;

/// Estimated base size charged per object slot entry.
const VALUE_BYTES: usize = 8;

/// Estimated base overhead charged per heap allocation.
const HEADER_BYTES: usize = 32;

/// Estimated bytes charged per `WeakMap` entry (key handle + value + hash bucket overhead).
pub(crate) const WEAK_MAP_ENTRY_BYTES: usize = 24;

/// Estimated bytes charged per `WeakSet` entry (key handle + hash bucket overhead).
pub(crate) const WEAK_SET_ENTRY_BYTES: usize = 16;

/// Identifier referencing a native or host-registered function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeFnId(pub u32);

/// Borrowed VM-owned side tables traced lazily when `HeapObject::NativeFn(id)` or
/// `HeapObject::Promise` await reactions are marked.
pub(crate) struct NativeGcTables<'a> {
    pub(crate) natives: &'a [crate::vm::NativeCallable],
    pub(crate) native_props: &'a FxHashMap<u32, Handle>,
    pub(crate) native_protos: &'a FxHashMap<u32, Handle>,
    pub(crate) async_continuations: &'a FxHashMap<u64, crate::vm::AsyncContinuation>,
    pub(crate) regexp_match_slots: &'a [Option<crate::vm::RegExpMatchMeta>],
}

/// Maximum number of own properties in shape mode before converting to dictionary mode.
pub const DICT_MODE_THRESHOLD: usize = 64;

/// Maximum number of own properties in shape mode for prototype objects before converting to
/// dictionary mode, preserving prototype-chain ICs and `FastSlotMeta` on built-in prototypes.
pub const PROTO_DICT_MODE_THRESHOLD: usize = 128;

/// Insertion-ordered dictionary storage for objects with many or dynamic properties.
///
/// Entries include private names ([`PropertyKey::Private`]). Enumeration must skip them.
#[derive(Debug, Default)]
pub struct DictProperties {
    /// Insertion-ordered `(key, value, optional_descriptor)` entries.
    pub entries: Vec<(PropertyKey, JsValue, Option<PropertyDescriptor>)>,
    /// Index into `entries` keyed by property key for O(1) lookup.
    pub index: FxHashMap<PropertyKey, usize>,
}

impl DictProperties {
    /// Returns the entry index for `key`, if present.
    #[inline]
    pub fn get_index(&self, key: PropertyKey) -> Option<usize> {
        self.index.get(&key).copied()
    }

    /// Returns the entry index for a string-encoded key, if present.
    #[inline]
    pub fn get_index_str(&self, atoms: &AtomTable, key: &str) -> Option<usize> {
        self.get_index(atoms.lookup_key(key)?)
    }

    /// Returns `(value, optional_descriptor)` for `key`, if present.
    #[inline]
    pub fn get(&self, key: PropertyKey) -> Option<(JsValue, Option<PropertyDescriptor>)> {
        let idx = *self.index.get(&key)?;
        self.entries.get(idx).map(|(_, v, d)| (*v, *d))
    }

    /// Returns `(value, optional_descriptor)` for a string-encoded key, if present.
    #[inline]
    pub fn get_str(
        &self,
        atoms: &AtomTable,
        key: &str,
    ) -> Option<(JsValue, Option<PropertyDescriptor>)> {
        self.get(atoms.lookup_key(key)?)
    }

    /// Returns the value for `key`, if present.
    #[inline]
    pub fn get_value(&self, key: PropertyKey) -> Option<JsValue> {
        let idx = *self.index.get(&key)?;
        self.entries.get(idx).map(|(_, v, _)| *v)
    }

    /// Inserts or updates `key`, returning `(entry_index, was_new)`.
    pub fn insert(
        &mut self,
        key: PropertyKey,
        value: JsValue,
        desc: Option<PropertyDescriptor>,
    ) -> (usize, bool) {
        if let Some(&idx) = self.index.get(&key) {
            if let Some(entry) = self.entries.get_mut(idx) {
                entry.1 = value;
                entry.2 = desc;
            }
            return (idx, false);
        }
        let idx = self.entries.len();
        self.index.insert(key, idx);
        self.entries.push((key, value, desc));
        (idx, true)
    }

    /// Removes `key` while preserving insertion order of remaining entries.
    pub fn remove(&mut self, key: PropertyKey) -> Option<(JsValue, Option<PropertyDescriptor>)> {
        let idx = self.index.remove(&key)?;
        let (_, val, desc) = self.entries.remove(idx);
        for (k, _, _) in self.entries.iter().skip(idx) {
            if let Some(slot) = self.index.get_mut(k) {
                *slot = slot.saturating_sub(1);
            }
        }
        Some((val, desc))
    }

    /// Returns the number of entries in this dictionary, private names included.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this dictionary contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Number of property slots stored inline per heap entry in [`Heap::inline_slots`].
pub(crate) const INLINE_PROP_SLOTS: usize = 4;

const _: () = assert!(INLINE_PROP_SLOTS * std::mem::size_of::<JsValue>() >= INLINE_STR_MAX_BYTES);

/// Sentinel stored in [`FastSlotMeta::data_ptr`] when an object fits in inline slots.
pub(crate) const INLINE_SLOT_SENTINEL: *mut u64 = usize::MAX as *mut u64;

/// Entry stored in an object's private member table (`#name`).
#[derive(Debug, Clone, Copy)]
pub enum PrivateEntry {
    /// Private data field (`#x`).
    Field(JsValue),
    /// Private non-accessor method (`#m() {}`).
    Method(JsValue),
    /// Private accessor pair (`get #a() {}` / `set #a(v) {}`).
    Accessor {
        /// Optional getter function value.
        get: Option<JsValue>,
        /// Optional setter function value.
        set: Option<JsValue>,
    },
}

/// Ordinary ECMAScript object backed by a hidden class and inline+overflow slot storage,
/// or dictionary storage after crossing [`DICT_MODE_THRESHOLD`] or hitting `MAX_SHAPES`.
pub struct JsObject {
    /// Current hidden class describing property offsets.
    pub shape: ShapeId,
    /// Total number of initialized property slots (inline `0..4` plus optional overflow `4..`).
    pub(crate) slot_len: u32,
    /// Lazily allocated overflow slot storage for slots `>= INLINE_PROP_SLOTS`.
    #[allow(clippy::box_collection)]
    pub(crate) overflow: Option<Box<Vec<JsValue>>>,
    /// Optional prototype object handle.
    pub proto: Option<Handle>,
    /// Lazily allocated getter/setter pairs for accessor slots, keyed by slot index.
    ///
    /// The shape marks accessor slots ([`SlotAttrs::ACCESSOR`]). Their object slot holds
    /// `undefined`. Read and write pairs through [`Heap::accessor_pair`] and
    /// [`Heap::set_accessor_pair`] so a later heap layout can move them into the slot.
    pub accessors: Option<Box<FxHashMap<u32, AccessorPair>>>,
    /// Lazily allocated dictionary storage when object leaves shape mode.
    pub dict: Option<Box<DictProperties>>,
    /// Whether this object has been frozen via `Object.freeze`.
    pub frozen: bool,
    /// Whether new properties may be added to this object.
    pub extensible: bool,
    /// Whether this object has been installed as a prototype of another object or builtin.
    pub is_prototype: bool,
    /// Optional opaque Rust state attached by the embedder.
    pub host_data: Option<Box<dyn HostData>>,
}

impl std::fmt::Debug for JsObject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsObject")
            .field("shape", &self.shape)
            .field("slot_len", &self.slot_len)
            .field("overflow_len", &self.overflow.as_ref().map(|v| v.len()))
            .field("proto", &self.proto)
            .field("accessors", &self.accessors)
            .field("dict_len", &self.dict.as_ref().map(|d| d.len()))
            .field("frozen", &self.frozen)
            .field("extensible", &self.extensible)
            .field("is_prototype", &self.is_prototype)
            .field("has_host_data", &self.host_data.is_some())
            .finish()
    }
}

#[inline]
fn read_object_slot_parts(
    o: &JsObject,
    inline_row: &[JsValue; INLINE_PROP_SLOTS],
    slot: u32,
) -> Option<JsValue> {
    if slot >= o.slot_len {
        return None;
    }
    let slot_usize = slot as usize;
    if slot_usize < INLINE_PROP_SLOTS {
        Some(inline_row[slot_usize])
    } else {
        o.overflow
            .as_ref()
            .and_then(|ov| ov.get(slot_usize - INLINE_PROP_SLOTS).copied())
    }
}

#[inline]
fn write_object_slot_parts(
    o: &mut JsObject,
    inline_row: &mut [JsValue; INLINE_PROP_SLOTS],
    slot: u32,
    val: JsValue,
) {
    let slot_usize = slot as usize;
    if slot >= o.slot_len {
        o.slot_len = slot + 1;
    }
    if slot_usize < INLINE_PROP_SLOTS {
        inline_row[slot_usize] = val;
    } else {
        let ov_idx = slot_usize - INLINE_PROP_SLOTS;
        let ov = o.overflow.get_or_insert_with(|| Box::new(Vec::new()));
        if ov.len() <= ov_idx {
            ov.resize(ov_idx + 1, JsValue::undefined());
        }
        if let Some(cell) = ov.get_mut(ov_idx) {
            *cell = val;
        }
    }
}

impl JsObject {
    /// Returns the descriptor of shape-mode `slot` when it differs from default data.
    ///
    /// Returns `None` for writable, enumerable, configurable data slots.
    #[inline]
    pub fn slot_desc(&self, shapes: &ShapeTable, slot: u32) -> Option<PropertyDescriptor> {
        let attrs = shapes.slot_attrs(self.shape, slot);
        if attrs == SlotAttrs::DEFAULT {
            return None;
        }
        Some(self.desc_from_attrs(attrs, slot))
    }

    /// Returns the full descriptor of shape-mode `slot`.
    #[inline]
    pub fn slot_desc_or_default(&self, shapes: &ShapeTable, slot: u32) -> PropertyDescriptor {
        self.desc_from_attrs(shapes.slot_attrs(self.shape, slot), slot)
    }

    #[inline]
    fn desc_from_attrs(&self, attrs: SlotAttrs, slot: u32) -> PropertyDescriptor {
        if attrs.is_accessor() {
            let pair = self.accessor_at(slot);
            PropertyDescriptor::accessor(pair.getter, pair.setter, attrs.to_attributes())
        } else {
            PropertyDescriptor::data(attrs.to_attributes())
        }
    }

    /// Returns every non-private own key as its string-encoded name, in slot order.
    ///
    /// Covers shape and dictionary mode. Symbol keys keep their encoded form.
    pub fn key_names(&self, shapes: &ShapeTable) -> Vec<String> {
        match self.dict.as_ref() {
            Some(dict) => dict
                .entries
                .iter()
                .filter(|(k, _, _)| !k.is_private())
                .map(|(k, _, _)| shapes.key_name(*k).into_owned())
                .collect(),
            None => shapes
                .keys(self.shape)
                .iter()
                .filter(|k| !k.is_private())
                .map(|k| shapes.key_name(*k).into_owned())
                .collect(),
        }
    }

    /// Returns every non-private own key with its descriptor, in slot order.
    ///
    /// Covers shape and dictionary mode. Accessor values read as `undefined`.
    pub fn key_descs(&self, shapes: &ShapeTable) -> Vec<(PropertyKey, PropertyDescriptor)> {
        match self.dict.as_ref() {
            Some(dict) => dict
                .entries
                .iter()
                .filter(|(k, _, _)| !k.is_private())
                .map(|(k, _, d)| (*k, d.unwrap_or_else(PropertyDescriptor::data_default)))
                .collect(),
            None => shapes
                .keys(self.shape)
                .iter()
                .enumerate()
                .filter(|(_, k)| !k.is_private())
                .map(|(i, k)| (*k, self.slot_desc_or_default(shapes, i as u32)))
                .collect(),
        }
    }

    /// Returns the accessor pair stored for shape-mode `slot` (empty when absent).
    #[inline]
    pub fn accessor_at(&self, slot: u32) -> AccessorPair {
        self.accessors
            .as_ref()
            .and_then(|m| m.get(&slot).copied())
            .unwrap_or_default()
    }

    /// Stores or clears the accessor pair for shape-mode `slot`.
    #[inline]
    fn put_accessor(&mut self, slot: u32, pair: Option<AccessorPair>) {
        match pair {
            Some(p) => {
                self.accessors
                    .get_or_insert_with(|| Box::new(FxHashMap::default()))
                    .insert(slot, p);
            }
            None => {
                if let Some(m) = self.accessors.as_mut() {
                    m.remove(&slot);
                    if m.is_empty() {
                        self.accessors = None;
                    }
                }
            }
        }
    }
}

/// Returns the accessor pair carried by `desc`, or `None` for data descriptors.
#[inline]
fn desc_accessor_pair(desc: &PropertyDescriptor) -> Option<AccessorPair> {
    match desc.kind {
        PropertyKind::Accessor { getter, setter } => Some(AccessorPair { getter, setter }),
        PropertyKind::Data => None,
    }
}

/// Returns the dictionary descriptor that encodes a private member of `attrs`.
#[inline]
fn private_dict_desc(attrs: SlotAttrs, pair: AccessorPair) -> PropertyDescriptor {
    if attrs.is_accessor() {
        PropertyDescriptor::accessor(
            pair.getter,
            pair.setter,
            PropertyAttributes::new(false, false, false),
        )
    } else {
        PropertyDescriptor::data(PropertyAttributes::new(attrs.writable(), false, false))
    }
}

/// Decodes a private member entry from a dictionary value and descriptor.
#[inline]
fn private_entry_from_dict(val: JsValue, desc: Option<PropertyDescriptor>) -> PrivateEntry {
    match desc.map(|d| (d.kind, d.attrs.writable)) {
        Some((PropertyKind::Accessor { getter, setter }, _)) => PrivateEntry::Accessor {
            get: getter,
            set: setter,
        },
        Some((PropertyKind::Data, false)) => PrivateEntry::Method(val),
        Some((PropertyKind::Data, true)) | None => PrivateEntry::Field(val),
    }
}

fn convert_object_to_dict(
    o: &mut JsObject,
    inline_row: &mut [JsValue; INLINE_PROP_SLOTS],
    shapes: &ShapeTable,
) {
    if o.dict.is_some() {
        return;
    }
    let mut dict = Box::new(DictProperties::default());
    let keys = shapes.keys(o.shape);
    if !keys.is_empty() {
        dict.entries.reserve(keys.len());
        dict.index.reserve(keys.len());
        for (idx, k) in keys.iter().enumerate() {
            let val = read_object_slot_parts(o, inline_row, idx as u32)
                .unwrap_or_else(JsValue::undefined);
            let desc = o.slot_desc(shapes, idx as u32);
            let pos = dict.entries.len();
            dict.index.insert(*k, pos);
            dict.entries.push((*k, val, desc));
        }
    }
    o.shape = ShapeId::ROOT;
    o.slot_len = 0;
    o.overflow = None;
    *inline_row = [JsValue::undefined(); INLINE_PROP_SLOTS];
    o.accessors = None;
    o.dict = Some(dict);
}

/// ECMAScript closure referencing a compiled bytecode prototype and its captured context.
#[derive(Debug, Clone)]
pub struct JsClosure {
    /// Index into the VM's function prototype table.
    pub proto_id: u32,
    /// Context that was current when the closure was created (`None` at top level).
    pub context: Option<Handle>,
    /// Whether this function is declared `async`.
    pub is_async: bool,
    /// Whether this function is declared as a generator (`function*`).
    pub is_generator: bool,
    /// Whether `prototype` should be lazily materialized on first access.
    pub has_lazy_proto: bool,
    /// Prototype object attached to constructors (`class` / `function`).
    pub prototype: Option<Handle>,
    /// Own property bag for constructor/function static properties and methods.
    pub props: Option<Handle>,
    /// Parent constructor handle for `class extends`.
    pub super_ctor: Option<Handle>,
    /// Custom prototype handle (`[[Prototype]]`) for class static inheritance / `Object.setPrototypeOf`.
    pub proto: Option<Handle>,
    /// Bound `this` value (used by arrow functions).
    pub bound_this: Option<JsValue>,
    /// Bound `new.target` value (used by arrow functions).
    pub bound_new_target: Option<JsValue>,
    /// Captured `with` scope objects active when this closure was created.
    pub captured_with_stack: Option<Box<Vec<JsValue>>>,
}

/// Heap context holding the captured variables of one scope.
///
/// Contexts form a chain through `parent`. Closures and frames hold the innermost context.
/// A slot holding [`JsValue::empty`] is an uninitialized (TDZ) binding.
#[derive(Debug, Clone)]
pub struct JsContext {
    /// Enclosing context (`None` for the outermost captured scope).
    pub parent: Option<Handle>,
    /// Captured variable slots.
    pub slots: Box<[JsValue]>,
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
    /// Frame context current at the suspension point.
    pub context: Option<Handle>,
    /// Bound `this` value.
    pub this_val: JsValue,
    /// Saved exception handler stack: `(catch_target, catch_reg, finally_target, context)`.
    pub try_stack: Vec<(u32, u16, u32, Option<Handle>)>,
    /// Saved pending `finally` rethrows across `yield`: `(finally_target, err, pending_exception)`.
    pub pending_throws: Vec<(u32, EcmaError, Option<JsValue>)>,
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

/// Canonicalizes an IEEE-754 `f64` for `SameValueZero` hashing and equality:
/// all `NaN` bit patterns collapse to canonical quiet `NaN`, and `-0.0` collapses to `+0.0`.
#[inline]
fn canonical_number_bits(n: f64) -> u64 {
    if n.is_nan() {
        0x7ff8_0000_0000_0000
    } else if n == 0.0 {
        0.0_f64.to_bits()
    } else {
        n.to_bits()
    }
}

/// Borrowed canonical `SameValueZero` lookup key (zero heap allocation).
#[derive(Debug, Clone)]
pub(crate) enum CollectionKeyRef<'a> {
    /// Canonical IEEE-754 number bits (`-0.0` -> `+0.0`, all `NaN` -> canonical `NaN`).
    Number(u64),
    /// UTF-8 string content compared by value, never handle identity.
    String(Cow<'a, str>),
    /// `BigInt` value compared by numeric value.
    BigInt(i128),
    /// Raw [`JsValue::to_bits`] for booleans, `null`, `undefined`, and heap handle identities.
    Bits(u64),
}

impl<'a> CollectionKeyRef<'a> {
    /// Extracts a canonical `SameValueZero` key from `val` using `heap`.
    #[inline]
    pub(crate) fn from_value(heap: &'a Heap, val: JsValue) -> Self {
        if let Some(n) = val.as_number() {
            Self::Number(canonical_number_bits(n))
        } else if let Some(s) = heap.as_str(val) {
            Self::String(s)
        } else if let Some(b) = heap.as_bigint(val) {
            Self::BigInt(b)
        } else {
            Self::Bits(val.to_bits())
        }
    }

    /// Converts this key into an owned key for insertion or removal.
    #[inline]
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_owned_key(self) -> OwnedCollectionKey {
        match self {
            Self::Number(bits) => OwnedCollectionKey::Number(bits),
            Self::String(s) => OwnedCollectionKey::String(s.into_owned()),
            Self::BigInt(b) => OwnedCollectionKey::BigInt(b),
            Self::Bits(bits) => OwnedCollectionKey::Bits(bits),
        }
    }
}

/// Owned canonical `SameValueZero` key stored inside [`CollectionIndex`].
#[derive(Debug, Clone)]
pub(crate) enum OwnedCollectionKey {
    /// Canonical IEEE-754 number bits.
    Number(u64),
    /// Owned UTF-8 string content.
    String(String),
    /// `BigInt` numeric value.
    BigInt(i128),
    /// Raw [`JsValue::to_bits`] for booleans, `null`, `undefined`, and heap handle identities.
    Bits(u64),
}

/// Partitioned hash index backing O(1) `SameValueZero` lookups on [`JsMap`] and [`JsSet`].
///
/// Partitioning by primitive category lets string lookups borrow `&str` with zero allocation.
#[derive(Debug, Clone, Default)]
struct CollectionIndex {
    strings: FxHashMap<String, usize>,
    numbers: FxHashMap<u64, usize>,
    bigints: FxHashMap<i128, usize>,
    bits: FxHashMap<u64, usize>,
}

impl CollectionIndex {
    #[inline]
    fn get(&self, key: &CollectionKeyRef<'_>) -> Option<usize> {
        match key {
            CollectionKeyRef::String(s) => self.strings.get(s.as_ref()).copied(),
            CollectionKeyRef::Number(bits) => self.numbers.get(bits).copied(),
            CollectionKeyRef::BigInt(b) => self.bigints.get(b).copied(),
            CollectionKeyRef::Bits(bits) => self.bits.get(bits).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, key: OwnedCollectionKey, slot: usize) {
        match key {
            OwnedCollectionKey::String(s) => {
                self.strings.insert(s, slot);
            }
            OwnedCollectionKey::Number(bits) => {
                self.numbers.insert(bits, slot);
            }
            OwnedCollectionKey::BigInt(b) => {
                self.bigints.insert(b, slot);
            }
            OwnedCollectionKey::Bits(bits) => {
                self.bits.insert(bits, slot);
            }
        }
    }

    #[inline]
    fn remove(&mut self, key: &OwnedCollectionKey) -> Option<usize> {
        match key {
            OwnedCollectionKey::String(s) => self.strings.remove(s.as_str()),
            OwnedCollectionKey::Number(bits) => self.numbers.remove(bits),
            OwnedCollectionKey::BigInt(b) => self.bigints.remove(b),
            OwnedCollectionKey::Bits(bits) => self.bits.remove(bits),
        }
    }

    fn clear(&mut self) {
        self.strings.clear();
        self.numbers.clear();
        self.bigints.clear();
        self.bits.clear();
    }

    fn remap(&mut self, remap: &[usize]) {
        for idx in self.strings.values_mut() {
            if let Some(&new_idx) = remap.get(*idx) {
                *idx = new_idx;
            }
        }
        for idx in self.numbers.values_mut() {
            if let Some(&new_idx) = remap.get(*idx) {
                *idx = new_idx;
            }
        }
        for idx in self.bigints.values_mut() {
            if let Some(&new_idx) = remap.get(*idx) {
                *idx = new_idx;
            }
        }
        for idx in self.bits.values_mut() {
            if let Some(&new_idx) = remap.get(*idx) {
                *idx = new_idx;
            }
        }
    }
}

/// Insertion-ordered collection entry storage with tombstone support.
///
/// Tombstones keep slot indices stable in O(1) on deletion. When tombstones exceed
/// half of the backing vector and `slots.len() > 64`, the owning collection compacts
/// the vector and remaps its hash index.
#[derive(Debug, Clone)]
pub struct CollectionEntries<T> {
    slots: Vec<Option<T>>,
    live_len: usize,
}

impl<T> Default for CollectionEntries<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            live_len: 0,
        }
    }
}

impl<T> CollectionEntries<T> {
    /// Returns the number of live (non-deleted) entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.live_len
    }

    /// Returns `true` when there are no live entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_len == 0
    }

    /// Returns the `index`-th live entry in insertion order, skipping tombstones.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.live_len {
            return None;
        }
        if self.live_len == self.slots.len() {
            return self.slots.get(index).and_then(Option::as_ref);
        }
        self.slots.iter().flatten().nth(index)
    }

    /// Iterates over all live entries in insertion order, skipping tombstones.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().flatten()
    }

    /// Clears all entries and resets the live count to zero.
    #[inline]
    pub fn clear(&mut self) {
        self.slots.clear();
        self.live_len = 0;
    }

    #[inline]
    fn needs_compact(&self) -> bool {
        let len = self.slots.len();
        let tombstones = len.saturating_sub(self.live_len);
        len > 64 && tombstones > len / 2
    }

    fn compact(&mut self, index: &mut CollectionIndex) {
        let mut new_slots = Vec::with_capacity(self.live_len);
        let mut remap = vec![usize::MAX; self.slots.len()];
        for (old_idx, slot) in self.slots.drain(..).enumerate() {
            if let Some(entry) = slot {
                let new_idx = new_slots.len();
                new_slots.push(Some(entry));
                if let Some(mapped) = remap.get_mut(old_idx) {
                    *mapped = new_idx;
                }
            }
        }
        self.slots = new_slots;
        index.remap(&remap);
    }
}

/// ECMAScript `Map` backed by insertion-ordered entries and an O(1) `SameValueZero` index.
#[derive(Debug, Clone, Default)]
pub struct JsMap {
    /// Ordered storage of `(key, value)` pairs with tombstones for deleted slots.
    pub entries: CollectionEntries<(JsValue, JsValue)>,
    index: CollectionIndex,
}

impl JsMap {
    /// Returns the backing slot index for `key` if present.
    #[inline]
    pub(crate) fn get_slot(&self, key: &CollectionKeyRef<'_>) -> Option<usize> {
        self.index.get(key)
    }

    /// Looks up the value associated with `key` in O(1).
    #[inline]
    pub(crate) fn get_by_key(&self, key: &CollectionKeyRef<'_>) -> Option<JsValue> {
        let slot = self.index.get(key)?;
        self.entries.slots.get(slot)?.as_ref().map(|(_, v)| *v)
    }

    /// Returns `true` if `key` is present in the map.
    #[inline]
    pub(crate) fn has_key(&self, key: &CollectionKeyRef<'_>) -> bool {
        self.index.get(key).is_some()
    }

    /// Overwrites the value stored in an existing live `slot` without changing order.
    #[inline]
    pub(crate) fn set_value_at(&mut self, slot: usize, value: JsValue) {
        if let Some(Some((_, v))) = self.entries.slots.get_mut(slot) {
            *v = value;
        }
    }

    /// Appends a new `(key, value)` entry and registers `owned_key` in the hash index.
    #[inline]
    pub(crate) fn insert_new_with_key(
        &mut self,
        owned_key: OwnedCollectionKey,
        key: JsValue,
        value: JsValue,
    ) {
        let slot = self.entries.slots.len();
        self.entries.slots.push(Some((key, value)));
        self.entries.live_len += 1;
        self.index.insert(owned_key, slot);
    }

    /// Removes the entry identified by `owned_key`, leaving a tombstone and compacting if sparse.
    #[inline]
    pub(crate) fn remove_by_owned_key(&mut self, owned_key: &OwnedCollectionKey) -> bool {
        let Some(slot) = self.index.remove(owned_key) else {
            return false;
        };
        if let Some(entry) = self.entries.slots.get_mut(slot)
            && entry.take().is_some()
        {
            self.entries.live_len = self.entries.live_len.saturating_sub(1);
        }
        if self.entries.needs_compact() {
            self.entries.compact(&mut self.index);
        }
        true
    }

    /// Removes all entries and clears the hash index.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }
}

/// ECMAScript `Set` backed by insertion-ordered unique values and an O(1) `SameValueZero` index.
#[derive(Debug, Clone, Default)]
pub struct JsSet {
    /// Ordered storage of unique values with tombstones for deleted slots.
    pub entries: CollectionEntries<JsValue>,
    index: CollectionIndex,
}

impl JsSet {
    /// Returns `true` if `key` is present in the set.
    #[inline]
    pub(crate) fn has_key(&self, key: &CollectionKeyRef<'_>) -> bool {
        self.index.get(key).is_some()
    }

    /// Appends a new unique `value` and registers `owned_key` in the hash index.
    #[inline]
    pub(crate) fn insert_new_with_key(&mut self, owned_key: OwnedCollectionKey, value: JsValue) {
        let slot = self.entries.slots.len();
        self.entries.slots.push(Some(value));
        self.entries.live_len += 1;
        self.index.insert(owned_key, slot);
    }

    /// Removes the entry identified by `owned_key`, leaving a tombstone and compacting if sparse.
    #[inline]
    pub(crate) fn remove_by_owned_key(&mut self, owned_key: &OwnedCollectionKey) -> bool {
        let Some(slot) = self.index.remove(owned_key) else {
            return false;
        };
        if let Some(entry) = self.entries.slots.get_mut(slot)
            && entry.take().is_some()
        {
            self.entries.live_len = self.entries.live_len.saturating_sub(1);
        }
        if self.entries.needs_compact() {
            self.entries.compact(&mut self.index);
        }
        true
    }

    /// Removes all entries and clears the hash index.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
    }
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
    /// Signed 8-bit integer elements (`Int8Array`).
    Int8,
    /// Unsigned 8-bit integer elements (`Uint8Array`).
    Uint8,
    /// Clamped unsigned 8-bit integer elements (`Uint8ClampedArray`).
    Uint8Clamped,
    /// Signed 16-bit integer elements (`Int16Array`).
    Int16,
    /// Unsigned 16-bit integer elements (`Uint16Array`).
    Uint16,
    /// Signed 32-bit integer elements (`Int32Array`).
    Int32,
    /// Unsigned 32-bit integer elements (`Uint32Array`).
    Uint32,
    /// IEEE-754 binary16 floating-point elements (`Float16Array`).
    Float16,
    /// IEEE-754 32-bit floating-point elements (`Float32Array`).
    Float32,
    /// IEEE-754 64-bit floating-point elements (`Float64Array`).
    Float64,
    /// Signed 64-bit integer elements (`BigInt64Array`).
    BigInt64,
    /// Unsigned 64-bit integer elements (`BigUint64Array`).
    BigUint64,
}

impl TypedArrayKind {
    /// Returns the element size in bytes.
    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 | Self::Float16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 | Self::BigInt64 | Self::BigUint64 => 8,
        }
    }

    /// Returns `true` if this typed array stores `BigInt` elements.
    #[inline]
    pub const fn is_bigint(self) -> bool {
        matches!(self, Self::BigInt64 | Self::BigUint64)
    }

    /// Returns the ECMAScript constructor name for this kind.
    #[inline]
    pub const fn ctor_name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Uint8Clamped => "Uint8ClampedArray",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float16 => "Float16Array",
            Self::Float32 => "Float32Array",
            Self::Float64 => "Float64Array",
            Self::BigInt64 => "BigInt64Array",
            Self::BigUint64 => "BigUint64Array",
        }
    }
}

/// Optional lazy-sync hook invoked before JS reads or writes an `ArrayBuffer`.
pub type BufferReadHook = std::rc::Rc<dyn Fn(&mut Vec<u8>)>;

/// Backing byte buffer for `ArrayBuffer` (optionally resizable).
#[derive(Clone)]
pub struct JsArrayBuffer {
    /// Raw byte storage.
    pub data: Vec<u8>,
    /// Optional maximum byte length for resizable buffers.
    pub max_byte_length: Option<usize>,
    /// Whether JS has written to this buffer since the last clear.
    pub dirty: bool,
    /// Optional lazy sync hook invoked before JS reads or writes `data`.
    pub on_before_read: Option<BufferReadHook>,
    /// Whether this buffer has been detached via host/transfer API.
    pub detached: bool,
    /// Whether this buffer is immutable (`transferToImmutable`).
    pub immutable: bool,
}

impl std::fmt::Debug for JsArrayBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsArrayBuffer")
            .field("len", &self.data.len())
            .field("max_byte_length", &self.max_byte_length)
            .field("dirty", &self.dirty)
            .field("has_on_before_read", &self.on_before_read.is_some())
            .field("detached", &self.detached)
            .field("immutable", &self.immutable)
            .finish()
    }
}

/// View over an [`HeapObject::ArrayBuffer`] or [`HeapObject::SharedArrayBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct JsTypedArray {
    /// Element interpretation.
    pub kind: TypedArrayKind,
    /// Backing `ArrayBuffer` or `SharedArrayBuffer` heap handle.
    pub buffer: Handle,
    /// Byte offset into the backing buffer.
    pub byte_offset: usize,
    /// Number of elements exposed by this view.
    pub length: usize,
    /// Whether this view tracks the backing resizable/growable buffer length.
    pub auto_length: bool,
}

/// Unstructured byte view over an `ArrayBuffer` or `SharedArrayBuffer`.
#[derive(Debug, Clone, Copy)]
pub struct JsDataView {
    /// Backing `ArrayBuffer` or `SharedArrayBuffer` heap handle.
    pub buffer: Handle,
    /// Byte offset into the backing buffer.
    pub byte_offset: usize,
    /// Number of bytes exposed by this view.
    pub byte_length: usize,
    /// Whether this view tracks the backing resizable/growable buffer length.
    pub auto_length: bool,
}

/// ECMAScript `Proxy` wrapping a target and handler object.
#[derive(Debug, Clone, Copy)]
pub struct JsProxy {
    /// Wrapped target object or function.
    pub target: JsValue,
    /// Handler object supplying trap functions.
    pub handler: JsValue,
    /// Whether this proxy has been revoked via `Proxy.revocable().revoke()`.
    pub revoked: bool,
    /// Whether the target was callable at proxy creation time (preserved after revocation).
    pub callable: bool,
}

/// ECMAScript `WeakMap` holding weak object keys.
#[derive(Debug, Clone, Default)]
pub struct JsWeakMap {
    /// Weak key handle and associated value pairs.
    pub entries: FxHashMap<Handle, JsValue>,
}

/// ECMAScript `WeakSet` holding weak object values.
#[derive(Debug, Clone, Default)]
pub struct JsWeakSet {
    /// Weak object handles.
    pub entries: FxHashSet<Handle>,
}

/// ECMAScript `WeakRef` holding a weak reference to an object.
#[derive(Debug, Clone, Copy)]
pub struct JsWeakRef {
    /// Target handle, cleared to `None` after the target is collected.
    pub target: Option<Handle>,
}

/// Single registration record inside a [`JsFinalizationRegistry`].
#[derive(Debug, Clone)]
pub struct FinalizationEntry {
    /// Weakly held target object.
    pub target: Handle,
    /// Held value passed to the cleanup callback after `target` is collected.
    pub held_value: JsValue,
    /// Optional weakly held unregister token.
    pub token: Option<Handle>,
}

/// ECMAScript `FinalizationRegistry` tracking weakly held targets for cleanup.
#[derive(Debug, Clone)]
pub struct JsFinalizationRegistry {
    /// Cleanup callback invoked with each collected target's `held_value`.
    pub callback: JsValue,
    /// Active registrations.
    pub entries: Vec<FinalizationEntry>,
}

/// Output shape produced by a lazy `%ArrayIterator%`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrayIterKind {
    /// Yields numeric indices (`Array.prototype.keys`).
    Keys,
    /// Yields element values (`Array.prototype.values`).
    Values,
    /// Yields `[index, value]` pairs (`Array.prototype.entries`).
    Entries,
}

/// Backing state for a lazy [`JsIterator`] helper object.
#[derive(Debug, Clone)]
pub enum IteratorSource {
    /// Delegates to a JS object with a `.next()` method or a generator handle.
    Wrapped(JsValue),
    /// Iterates elements of an `Array`.
    Array {
        /// Backing array handle.
        array: Handle,
        /// Next element index.
        index: usize,
    },
    /// Lazily iterates an array-like target per ES2024 `CreateArrayIterator`.
    ArrayLike {
        /// Target value (`[[IteratedArrayLike]]`).
        target: JsValue,
        /// Next element index (`[[ArrayLikeNextIndex]]`).
        next_index: usize,
        /// Kind of item yielded on each step (`[[ArrayLikeIterationKind]]`).
        kind: ArrayIterKind,
        /// Whether iteration has completed (`[[IteratedArrayLike]]` is `undefined`).
        exhausted: bool,
    },
    /// Iterates elements of a `TypedArray`.
    TypedArray {
        /// Backing typed array handle.
        array: Handle,
        /// Next element index.
        index: usize,
    },
    /// Iterates Unicode scalar values of a `String`.
    String {
        /// Source string text.
        text: String,
        /// Next character index.
        index: usize,
    },
    /// Iterates `[key, value]` entries of a `Map`.
    Map {
        /// Backing map handle.
        map: Handle,
        /// Next entry index.
        index: usize,
    },
    /// Iterates values of a `Set`.
    Set {
        /// Backing set handle.
        set: Handle,
        /// Next entry index.
        index: usize,
    },
    /// Lazily maps each element yielded by `source`.
    MapOp {
        /// Upstream iterator handle.
        source: Handle,
        /// Mapping callback `(value, index) => mapped`.
        callback: JsValue,
        /// Current 0-based index counter.
        index: usize,
    },
    /// Lazily filters elements yielded by `source`.
    FilterOp {
        /// Upstream iterator handle.
        source: Handle,
        /// Predicate callback `(value, index) => bool`.
        callback: JsValue,
        /// Current 0-based index counter.
        index: usize,
    },
    /// Yields at most `remaining` elements from `source`.
    TakeOp {
        /// Upstream iterator handle.
        source: Handle,
        /// Remaining elements allowed.
        remaining: usize,
    },
    /// Skips the first `remaining` elements from `source`.
    DropOp {
        /// Upstream iterator handle.
        source: Handle,
        /// Remaining elements to skip.
        remaining: usize,
    },
    /// Lazily maps and flattens one level of iterables yielded by `source`.
    FlatMapOp {
        /// Upstream iterator handle.
        source: Handle,
        /// Mapping callback `(value, index) => iterable`.
        callback: JsValue,
        /// Current 0-based index counter.
        index: usize,
        /// Currently active inner iterator, if any.
        inner: Option<JsValue>,
    },
}

/// ECMAScript `Iterator` helper object.
#[derive(Debug, Clone)]
pub struct JsIterator {
    /// Underlying source or lazy transform state.
    pub source: IteratorSource,
}

/// ECMAScript `RegExp` object backed by a compiled `regexr::Regex`.
#[derive(Debug, Clone)]
pub struct JsRegExp {
    /// Original pattern source string.
    pub source: String,
    /// Normalized flags string (`g`, `i`, `m`, `s`, `y`).
    pub flags: String,
    /// Whether case-insensitive matching (`i`) is enabled.
    pub ignore_case: bool,
    /// Whether multiline matching (`m`) is enabled.
    pub multiline: bool,
    /// Whether dot-all matching (`s`) is enabled.
    pub dot_all: bool,
    /// Whether global sticky progression (`g`) is enabled.
    pub global: bool,
    /// Whether sticky matching (`y`) is enabled.
    pub sticky: bool,
    /// Current `lastIndex` offset (byte index in UTF-8 input) for `g`/`y` mode.
    pub last_index: usize,
    /// Compiled `regexr` matcher.
    pub regex: std::sync::Arc<regexr::Regex>,
    /// Whether the pattern declares any named capture groups.
    pub has_named_groups: bool,
}

/// Heap-allocated object variants managed by [`Heap`].
#[derive(Debug)]
pub enum HeapObject {
    /// UTF-8 string value.
    String(JsString),
    /// Property-bearing object.
    Object(JsObject),
    /// Dense array.
    Array(Vec<JsValue>),
    /// Compiled closure.
    Function(JsClosure),
    /// Native or host function reference.
    NativeFn(NativeFnId),
    /// Promise object.
    Promise(Box<JsPromise>),
    /// Map collection.
    Map(Box<JsMap>),
    /// Set collection.
    Set(Box<JsSet>),
    /// Unique symbol value.
    Symbol(JsSymbol),
    /// Raw byte buffer (`ArrayBuffer`).
    ArrayBuffer(Box<JsArrayBuffer>),
    /// Typed array view (`Int8Array`..`BigUint64Array`).
    TypedArray(JsTypedArray),
    /// Regular expression (`RegExp`).
    RegExp(Box<JsRegExp>),
    /// Generator or async generator object.
    Generator(Box<JsGenerator>),
    /// ECMAScript `Proxy` object.
    Proxy(JsProxy),
    /// ECMAScript `WeakMap` collection.
    WeakMap(JsWeakMap),
    /// ECMAScript `WeakSet` collection.
    WeakSet(JsWeakSet),
    /// ECMAScript `WeakRef` handle wrapper.
    WeakRef(JsWeakRef),
    /// ECMAScript `FinalizationRegistry`.
    FinalizationRegistry(Box<JsFinalizationRegistry>),
    /// ECMAScript `BigInt` value.
    BigInt(i128),
    /// ECMAScript `DataView`.
    DataView(JsDataView),
    /// ECMAScript `SharedArrayBuffer`.
    SharedArrayBuffer(Vec<u8>),
    /// ECMAScript `Iterator` helper object.
    Iterator(JsIterator),
    /// Engine-internal captured-variable context.
    Context(JsContext),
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

    /// Estimates the byte footprint accounted against `max_heap_bytes`.
    pub fn byte_size(&self) -> usize {
        HEADER_BYTES
            + match self {
                Self::String(s) => match s {
                    JsString::Inline { .. } => 0,
                    JsString::Flat { text, .. } => text.len(),
                    JsString::Shared { text, .. } => text.len(),
                    JsString::Sliced { .. } | JsString::Cons { .. } => 0,
                },
                Self::Object(o) => {
                    let dict_len = o.dict.as_ref().map_or(0, |d| d.len());
                    (o.slot_len as usize)
                        .saturating_add(dict_len)
                        .saturating_mul(VALUE_BYTES)
                }
                Self::Array(a) => a.len().saturating_mul(VALUE_BYTES),
                Self::Function(_) => 8,
                Self::NativeFn(_) => 8,
                Self::Promise(p) => p.reactions.len().saturating_mul(24),
                Self::Map(m) => m.entries.len().saturating_mul(VALUE_BYTES * 2),
                Self::Set(s) => s.entries.len().saturating_mul(VALUE_BYTES),
                Self::Symbol(sym) => 8 + sym.description.as_ref().map_or(0, String::len),
                Self::ArrayBuffer(buf) => buf.data.len(),
                Self::TypedArray(_) => 24,
                Self::RegExp(re) => re.source.len().saturating_add(re.flags.len()),
                Self::Generator(g) => g.regs.len().saturating_mul(VALUE_BYTES),
                Self::Proxy(_) => 24,
                Self::WeakMap(wm) => wm.entries.len().saturating_mul(WEAK_MAP_ENTRY_BYTES),
                Self::WeakSet(ws) => ws.entries.len().saturating_mul(WEAK_SET_ENTRY_BYTES),
                Self::WeakRef(_) => 8,
                Self::FinalizationRegistry(fr) => fr.entries.len().saturating_mul(24),
                Self::BigInt(_) => 16,
                Self::DataView(_) => 24,
                Self::SharedArrayBuffer(buf) => buf.len(),
                Self::Iterator(_) => 32,
                Self::Context(c) => 8 + c.slots.len().saturating_mul(VALUE_BYTES),
            }
    }
}

/// Sentinel `shape_or_tag` meaning slow-path (dict-mode, descriptors, frozen, or non-fast object).
pub const FAST_META_SLOW: u32 = u32::MAX;

/// Sentinel `shape_or_tag` meaning a mutable, non-frozen array with direct `elements` pointer.
pub const FAST_META_ARRAY: u32 = u32::MAX - 1;

/// Bit set in `FastSlotMeta::shape_or_tag` for plain objects that have no accessors
/// and no dict storage, but are frozen or carry at least one non-writable descriptor.
/// Readers (`GetPropIc` / `ProtoIc`) mask this bit off before comparing `ShapeId`;
/// writers (`SetPropIc`) leave it intact so writes always take the slow path.
pub const FAST_META_READONLY_BIT: u32 = 1 << 30;

/// Sentinel `proto_index` (low 31 bits) meaning `proto == None`.
pub(crate) const FAST_META_NO_PROTO: u32 = 0x7FFF_FFFF;

/// Bit set in `FastSlotMeta::proto_index` for plain objects with `is_prototype == true`.
/// Readers (`GetPropIc` / `ProtoIc`) mask this bit off before comparing prototype index;
/// writers (`SetPropIc`) check `proto_index >= 0` (signed) so prototype writes take the slow path.
pub(crate) const FAST_META_IS_PROTOTYPE_BIT: u32 = 0x8000_0000;

/// Sentinel `len` tag marking a plain JS function with no bound `this`/`new.target`.
/// When `len == FAST_META_DIRECT_FN_TAG`, `shape_or_tag` holds `f.proto_id` and
/// `proto_index` holds the closure's context index ([`FAST_META_NO_CONTEXT`] when none).
pub const FAST_META_DIRECT_FN_TAG: u32 = u32::MAX - 2;

/// Sentinel `shape_or_tag` meaning a JS string with cached UTF-16 length in `len`.
pub const FAST_META_STRING: u32 = u32::MAX - 3;

/// Sentinel `shape_or_tag` meaning a captured-variable context.
///
/// `len` holds the slot count, `proto_index` the parent context index
/// ([`FAST_META_NO_CONTEXT`] when none), and `data_ptr` the slot array.
pub const FAST_META_CONTEXT: u32 = u32::MAX - 4;

/// Context index meaning "no context" in `FastSlotMeta` and `JitContext`.
pub const FAST_META_NO_CONTEXT: u32 = u32::MAX;

/// Sentinel `shape_or_tag` for a `Float32Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_F32: u32 = u32::MAX - 4;
/// Sentinel `shape_or_tag` for a `Float64Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_F64: u32 = u32::MAX - 5;
/// Sentinel `shape_or_tag` for an `Int32Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_I32: u32 = u32::MAX - 6;
/// Sentinel `shape_or_tag` for a `Uint32Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_U32: u32 = u32::MAX - 7;
/// Sentinel `shape_or_tag` for a `Uint8Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_U8: u32 = u32::MAX - 8;
/// Sentinel `shape_or_tag` for a `Uint8ClampedArray` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_U8C: u32 = u32::MAX - 9;
/// Sentinel `shape_or_tag` for an `Int16Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_I16: u32 = u32::MAX - 10;
/// Sentinel `shape_or_tag` for a `Uint16Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_U16: u32 = u32::MAX - 11;

/// Fixed-layout (`#[repr(C)]`) fast-access descriptor for native Cranelift JIT inline caches.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FastSlotMeta {
    /// `JsObject::shape.0` for plain mutable objects, `FAST_META_ARRAY` for arrays, or `FAST_META_SLOW`.
    pub shape_or_tag: u32,
    /// Number of valid `u64` elements at `data_ptr`.
    pub len: u32,
    /// Low 31 bits: direct prototype slot index, or `FAST_META_NO_PROTO` (`0x7FFF_FFFF`) when
    /// `None` / non-object. Bit 31: `FAST_META_IS_PROTOTYPE_BIT` (`0x8000_0000`) when set.
    pub proto_index: u32,
    /// Direct pointer to `JsValue` (`u64`) backing buffer (`JsObject::slots` or array elements).
    pub data_ptr: *mut u64,
}

impl Default for FastSlotMeta {
    #[inline]
    fn default() -> Self {
        Self {
            shape_or_tag: FAST_META_SLOW,
            len: 0,
            proto_index: u32::MAX,
            data_ptr: std::ptr::null_mut(),
        }
    }
}

/// Generation tag for slots allocated since the last GC cycle.
pub(crate) const GEN_YOUNG: u8 = 0;
/// Generation tag for slots that survived at least one GC cycle.
pub(crate) const GEN_OLD: u8 = 1;
/// Generation tag for old slots recorded in `Heap::remembered_set`.
pub(crate) const GEN_REMEMBERED: u8 = 3;

/// Bounded generational mark-sweep heap for ECMAScript objects and captured-variable contexts.
#[derive(Debug)]
pub struct Heap {
    slots: Vec<Option<HeapObject>>,
    inline_slots: Vec<[JsValue; INLINE_PROP_SLOTS]>,
    embedder_slots: Vec<u64>,
    fast_meta: Vec<FastSlotMeta>,
    fast_meta_enabled: bool,
    marks: Vec<bool>,
    string_is_ascii: Vec<bool>,
    slot_gen: Vec<u8>,
    young_slots: Vec<u32>,
    remembered_set: Vec<u32>,
    young_bytes: usize,
    minor_gc_threshold: usize,
    minor_gc_runs: u64,
    has_weak_or_finalizer: bool,
    free_list: Vec<u32>,
    free_array_vecs: Vec<Vec<JsValue>>,
    native_fn_roots: FxHashMap<u32, Box<[JsValue]>>,
    sab_max_byte_lengths: FxHashMap<u32, usize>,
    live_bytes: usize,
    max_heap_bytes: usize,
    /// Live-byte level at which the next full GC runs. Always `<= max_heap_bytes`.
    next_full_trigger: usize,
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
        let minor_gc_threshold = (max_heap_bytes / 8).clamp(64 * 1024, 512 * 1024);
        Self {
            slots: Vec::new(),
            inline_slots: Vec::new(),
            embedder_slots: Vec::new(),
            fast_meta: Vec::new(),
            fast_meta_enabled: false,
            marks: Vec::new(),
            string_is_ascii: Vec::new(),
            slot_gen: Vec::new(),
            young_slots: Vec::new(),
            remembered_set: Vec::new(),
            young_bytes: 0,
            minor_gc_threshold,
            minor_gc_runs: 0,
            has_weak_or_finalizer: false,
            free_list: Vec::new(),
            free_array_vecs: Vec::new(),
            native_fn_roots: FxHashMap::default(),
            sab_max_byte_lengths: FxHashMap::default(),
            live_bytes: 0,
            max_heap_bytes,
            next_full_trigger: Self::trigger_after_full_gc(0, 0, 0, max_heap_bytes),
            gc_runs: 0,
        }
    }

    /// Sets the embedder internal slot at heap index `idx`, lazily allocating the side table.
    #[inline]
    pub(crate) fn set_embedder_slot(&mut self, idx: u32, val: u64) {
        if self.embedder_slots.is_empty() {
            self.embedder_slots.resize(self.slots.len(), 0);
        }
        if let Some(slot) = self.embedder_slots.get_mut(idx as usize) {
            *slot = val;
        }
    }

    /// Reads the embedder internal slot at heap index `idx`, returning `0` if unset.
    #[inline]
    pub(crate) fn get_embedder_slot(&self, idx: u32) -> u64 {
        self.embedder_slots.get(idx as usize).copied().unwrap_or(0)
    }

    /// Returns a raw mutable pointer and length for the embedder internal slots side table.
    #[inline]
    pub(crate) fn embedder_slots_raw(&mut self) -> (*mut u64, usize) {
        (self.embedder_slots.as_mut_ptr(), self.embedder_slots.len())
    }

    /// Sets the `[[ArrayBufferMaxByteLength]]` internal slot for a growable `SharedArrayBuffer`.
    #[inline]
    pub(crate) fn set_sab_max_byte_length(&mut self, handle: Handle, max_len: usize) {
        self.sab_max_byte_lengths.insert(handle.index(), max_len);
    }

    /// Returns the `[[ArrayBufferMaxByteLength]]` internal slot for a growable `SharedArrayBuffer`,
    /// or `None` if fixed-length.
    #[inline]
    pub(crate) fn sab_max_byte_length(&self, handle: Handle) -> Option<usize> {
        self.sab_max_byte_lengths.get(&handle.index()).copied()
    }

    /// Computes the [`FastSlotMeta`] descriptor for `obj`.
    #[inline]
    pub(crate) fn compute_fast_meta(obj: &mut HeapObject) -> FastSlotMeta {
        match obj {
            HeapObject::Object(o) if o.dict.is_none() && o.shape.0 < FAST_META_READONLY_BIT => {
                // Shape id bits summarize public slot attributes, so this is O(1).
                let has_accessor = o.shape.has_accessor();
                let all_writable = !o.frozen && !o.shape.has_readonly();
                let shape_or_tag = if has_accessor {
                    FAST_META_SLOW
                } else if all_writable {
                    o.shape.0
                } else {
                    o.shape.0 | FAST_META_READONLY_BIT
                };
                let data_ptr = if o.slot_len as usize <= INLINE_PROP_SLOTS {
                    INLINE_SLOT_SENTINEL
                } else {
                    o.overflow
                        .as_mut()
                        .map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast::<u64>())
                };
                let base_proto = o.proto.map_or(FAST_META_NO_PROTO, |p| p.index());
                let proto_index = if o.is_prototype {
                    base_proto | FAST_META_IS_PROTOTYPE_BIT
                } else {
                    base_proto
                };
                FastSlotMeta {
                    shape_or_tag,
                    len: o.slot_len,
                    proto_index,
                    data_ptr,
                }
            }
            HeapObject::Array(a) => {
                let Ok(len) = u32::try_from(a.len()) else {
                    return FastSlotMeta::default();
                };
                FastSlotMeta {
                    shape_or_tag: FAST_META_ARRAY,
                    len,
                    proto_index: u32::MAX,
                    data_ptr: a.as_mut_ptr().cast::<u64>(),
                }
            }
            HeapObject::Function(f)
                if f.bound_this.is_none()
                    && f.bound_new_target.is_none()
                    && f.captured_with_stack.is_none() =>
            {
                FastSlotMeta {
                    shape_or_tag: f.proto_id,
                    len: FAST_META_DIRECT_FN_TAG,
                    proto_index: f.context.map_or(FAST_META_NO_CONTEXT, |c| c.index()),
                    data_ptr: std::ptr::null_mut(),
                }
            }
            HeapObject::Context(c) => {
                let Ok(len) = u32::try_from(c.slots.len()) else {
                    return FastSlotMeta::default();
                };
                FastSlotMeta {
                    shape_or_tag: FAST_META_CONTEXT,
                    len,
                    proto_index: c.parent.map_or(FAST_META_NO_CONTEXT, |p| p.index()),
                    data_ptr: c.slots.as_mut_ptr().cast::<u64>(),
                }
            }
            HeapObject::String(s) => {
                let Ok(len) = u32::try_from(s.utf16_len()) else {
                    return FastSlotMeta::default();
                };
                let (proto_index, data_ptr) = match s {
                    JsString::Inline { is_ascii: true, .. } => (2u32, std::ptr::null_mut()),
                    JsString::Inline { .. } => (0u32, std::ptr::null_mut()),
                    _ => match s.as_flat_str() {
                        Some(slice) if slice.is_ascii() => {
                            (1u32, slice.as_ptr().cast_mut().cast::<u64>())
                        }
                        _ => (0u32, std::ptr::null_mut()),
                    },
                };
                FastSlotMeta {
                    shape_or_tag: FAST_META_STRING,
                    len,
                    proto_index,
                    data_ptr,
                }
            }
            _ => FastSlotMeta::default(),
        }
    }

    /// Computes the [`FastSlotMeta`] descriptor for a `TypedArray` slot at `idx`,
    /// resolving its backing `ArrayBuffer` or `SharedArrayBuffer` pointer safely.
    pub(crate) fn compute_typed_array_fast_meta(&mut self, idx: usize) -> FastSlotMeta {
        let (kind, buffer, byte_offset, length) = match self.slots.get(idx).and_then(Option::as_ref)
        {
            Some(HeapObject::TypedArray(ta)) => (ta.kind, ta.buffer, ta.byte_offset, ta.length),
            _ => return FastSlotMeta::default(),
        };
        let (tag, elem_bytes) = match kind {
            TypedArrayKind::Float32 => (FAST_META_TA_F32, 4usize),
            TypedArrayKind::Float64 => (FAST_META_TA_F64, 8),
            TypedArrayKind::Int32 => (FAST_META_TA_I32, 4),
            TypedArrayKind::Uint32 => (FAST_META_TA_U32, 4),
            TypedArrayKind::Uint8 => (FAST_META_TA_U8, 1),
            TypedArrayKind::Uint8Clamped => (FAST_META_TA_U8C, 1),
            TypedArrayKind::Int16 => (FAST_META_TA_I16, 2),
            TypedArrayKind::Uint16 => (FAST_META_TA_U16, 2),
            TypedArrayKind::Int8
            | TypedArrayKind::Float16
            | TypedArrayKind::BigInt64
            | TypedArrayKind::BigUint64 => return FastSlotMeta::default(),
        };
        let Ok(len) = u32::try_from(length) else {
            return FastSlotMeta::default();
        };
        let Some(end_bytes) = length
            .checked_mul(elem_bytes)
            .and_then(|n| byte_offset.checked_add(n))
        else {
            return FastSlotMeta::default();
        };
        match self.slots.get_mut(buffer.index() as usize) {
            Some(Some(HeapObject::ArrayBuffer(b)))
                if b.max_byte_length.is_none()
                    && b.on_before_read.is_none()
                    && end_bytes <= b.data.len() =>
            {
                let data_ptr = b.data[byte_offset..].as_mut_ptr().cast::<u64>();
                let writable_flag = u32::from(b.dirty);
                FastSlotMeta {
                    shape_or_tag: tag,
                    len,
                    proto_index: writable_flag,
                    data_ptr,
                }
            }
            Some(Some(HeapObject::SharedArrayBuffer(b))) if end_bytes <= b.len() => {
                let data_ptr = b[byte_offset..].as_mut_ptr().cast::<u64>();
                FastSlotMeta {
                    shape_or_tag: tag,
                    len,
                    proto_index: 1,
                    data_ptr,
                }
            }
            _ => FastSlotMeta::default(),
        }
    }

    /// Refreshes or clears `fast_meta` for all `TypedArray` views backed by `buf_handle`.
    fn invalidate_typed_array_views(&mut self, buf_handle: Handle) {
        if !self.fast_meta_enabled {
            return;
        }
        for idx in 0..self.slots.len() {
            let matches = matches!(
                self.slots.get(idx).and_then(Option::as_ref),
                Some(HeapObject::TypedArray(ta)) if ta.buffer == buf_handle
            );
            if matches {
                let meta = self.compute_typed_array_fast_meta(idx);
                if let Some(fm) = self.fast_meta.get_mut(idx) {
                    *fm = meta;
                }
            }
        }
    }

    /// Enables and populates the parallel `fast_meta` side-table if not yet active.
    #[cfg(any(feature = "jit", test))]
    pub(crate) fn enable_fast_meta(&mut self) {
        if self.fast_meta_enabled {
            return;
        }
        self.fast_meta.clear();
        self.fast_meta.reserve(self.slots.len());
        for idx in 0..self.slots.len() {
            let meta = if matches!(
                self.slots.get(idx).and_then(Option::as_ref),
                Some(HeapObject::TypedArray(_))
            ) {
                self.compute_typed_array_fast_meta(idx)
            } else {
                self.slots
                    .get_mut(idx)
                    .and_then(Option::as_mut)
                    .map(Self::compute_fast_meta)
                    .unwrap_or_default()
            };
            self.fast_meta.push(meta);
        }
        self.fast_meta_enabled = true;
    }

    /// Recomputes `fast_meta` for `handle` from its current slot contents.
    #[inline]
    pub(crate) fn refresh_fast_meta(&mut self, handle: Handle) {
        if !self.fast_meta_enabled {
            return;
        }
        let idx = handle.index() as usize;
        let is_ta = matches!(
            self.slots.get(idx).and_then(Option::as_ref),
            Some(HeapObject::TypedArray(_))
        );
        let meta = if is_ta {
            self.compute_typed_array_fast_meta(idx)
        } else if let Some(Some(obj)) = self.slots.get_mut(idx) {
            Self::compute_fast_meta(obj)
        } else {
            return;
        };
        if let Some(dst) = self.fast_meta.get_mut(idx) {
            *dst = meta;
        }
    }

    /// Recomputes `fast_meta` for `handle` only if enabled and currently marked slow.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn refresh_fast_meta_if_slow(&mut self, handle: Handle) {
        if !self.fast_meta_enabled {
            return;
        }
        let idx = handle.index() as usize;
        if self
            .fast_meta
            .get(idx)
            .is_some_and(|fm| fm.shape_or_tag == FAST_META_SLOW)
        {
            self.refresh_fast_meta(handle);
        }
    }

    /// Reads a plain object slot value from inline or overflow storage.
    #[inline]
    pub(crate) fn get_object_slot(&self, handle: Handle, slot: u32) -> Option<JsValue> {
        let idx = handle.index() as usize;
        let Some(Some(HeapObject::Object(o))) = self.slots.get(idx) else {
            return None;
        };
        let row = self.inline_slots.get(idx)?;
        read_object_slot_parts(o, row, slot)
    }

    /// Copies shape, inline slots, and overflow slots from `src` into `dst`.
    #[inline]
    pub(crate) fn clone_object_slots_into(&mut self, src: Handle, dst: Handle, shape: ShapeId) {
        let src_idx = src.index() as usize;
        let dst_idx = dst.index() as usize;
        if src_idx == dst_idx {
            return;
        }
        let Some(src_row) = self.inline_slots.get(src_idx).copied() else {
            return;
        };
        let (slot_len, overflow) = match self.slots.get(src_idx).and_then(Option::as_ref) {
            Some(HeapObject::Object(sobj)) => (sobj.slot_len, sobj.overflow.clone()),
            _ => return,
        };
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(dst_idx)
        {
            *fm = FastSlotMeta::default();
        }
        if let Some(Some(HeapObject::Object(tobj))) = self.slots.get_mut(dst_idx)
            && let Some(dst_row) = self.inline_slots.get_mut(dst_idx)
        {
            tobj.shape = shape;
            tobj.slot_len = slot_len;
            tobj.overflow = overflow;
            *dst_row = src_row;
        }
        self.write_barrier(dst_idx);
        self.refresh_fast_meta(dst);
    }

    /// Records `idx` in `remembered_set` if it belongs to the old generation.
    #[inline]
    pub(crate) fn write_barrier(&mut self, idx: usize) {
        if let Some(g) = self.slot_gen.get_mut(idx)
            && *g == GEN_OLD
        {
            *g = GEN_REMEMBERED;
            self.remembered_set.push(idx as u32);
        }
    }

    /// Overwrites an existing plain object slot in place without invalidating `fast_meta`.
    #[inline]
    pub(crate) fn set_object_slot_in_place(
        &mut self,
        handle: Handle,
        slot: u32,
        val: JsValue,
    ) -> bool {
        let idx = handle.index() as usize;
        let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx) else {
            return false;
        };
        if slot >= o.slot_len {
            return false;
        }
        let slot_usize = slot as usize;
        let wrote = if slot_usize < INLINE_PROP_SLOTS {
            if let Some(row) = self.inline_slots.get_mut(idx) {
                row[slot_usize] = val;
                true
            } else {
                false
            }
        } else if let Some(ov) = o.overflow.as_mut()
            && let Some(cell) = ov.get_mut(slot_usize - INLINE_PROP_SLOTS)
        {
            *cell = val;
            true
        } else {
            false
        };
        if wrote {
            self.write_barrier(idx);
        }
        wrote
    }

    /// Returns a raw pointer to the parallel `inline_slots` slab.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn inline_slots_raw(&mut self) -> *mut u64 {
        self.inline_slots.as_mut_ptr().cast::<u64>()
    }

    /// Returns the raw pointer and length of the parallel `fast_meta` side-table.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn fast_meta_raw(&self) -> (*const FastSlotMeta, usize) {
        (self.fast_meta.as_ptr(), self.fast_meta.len())
    }

    /// Returns a raw pointer to the parallel `slot_gen` table for inline JIT write barriers.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn slot_gen_raw(&mut self) -> *mut u8 {
        self.slot_gen.as_mut_ptr()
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

    /// Updates the maximum heap limit in bytes (used after realm bootstrap).
    #[inline]
    pub fn set_max_heap_bytes(&mut self, max_heap_bytes: usize) {
        self.max_heap_bytes = max_heap_bytes;
        self.minor_gc_threshold = (max_heap_bytes / 8).clamp(64 * 1024, 512 * 1024);
        self.next_full_trigger =
            Self::trigger_after_full_gc(self.live_bytes, 0, self.live_bytes, max_heap_bytes);
    }

    /// Returns the number of completed mark-sweep GC cycles (major and minor combined).
    #[inline]
    pub const fn gc_runs(&self) -> u64 {
        self.gc_runs
    }

    /// Returns the number of completed minor (young-generation) GC cycles.
    #[inline]
    pub const fn minor_gc_runs(&self) -> u64 {
        self.minor_gc_runs
    }

    /// Returns the number of live `NativeFn` slots with attached GC roots.
    pub fn native_fn_roots_len(&self) -> usize {
        self.native_fn_roots.len()
    }

    /// Allocates a [`HeapObject::NativeFn`] with extra GC roots kept alive as long as the function lives.
    pub(crate) fn alloc_native_fn_rooted(
        &mut self,
        id: NativeFnId,
        roots: Box<[JsValue]>,
    ) -> EcmaResult<Handle> {
        let h = self.alloc(HeapObject::NativeFn(id))?;
        if !roots.is_empty() {
            self.native_fn_roots.insert(h.index(), roots);
        }
        Ok(h)
    }

    /// Computes the next full-GC trigger from the result of a full GC.
    ///
    /// Growth: `live_after * 2`, floored at [`MIN_FULL_GC_TRIGGER`], capped at `max_heap_bytes`.
    /// Thrash guard: a GC that frees under 1/16 of `live_before` defers the next full GC to the cap.
    const fn trigger_after_full_gc(
        live_after: usize,
        freed: usize,
        live_before: usize,
        max_heap_bytes: usize,
    ) -> usize {
        if freed.saturating_mul(16) < live_before {
            return max_heap_bytes;
        }
        let grown = live_after.saturating_mul(2);
        let target = if grown > MIN_FULL_GC_TRIGGER {
            grown
        } else {
            MIN_FULL_GC_TRIGGER
        };
        if target < max_heap_bytes {
            target
        } else {
            max_heap_bytes
        }
    }

    /// Returns the live-byte level at which the next full GC runs.
    #[inline]
    pub const fn next_full_trigger(&self) -> usize {
        self.next_full_trigger
    }

    /// Returns `true` when minor GC preconditions are satisfied.
    #[inline]
    pub(crate) fn can_minor_collect(&self) -> bool {
        !self.has_weak_or_finalizer
            && self.max_heap_bytes > 0
            && self.live_bytes < self.next_full_trigger
            && !self.young_slots.is_empty()
    }

    /// Returns `true` when young allocations or live bytes reach their collection threshold.
    #[inline]
    pub const fn should_collect(&self) -> bool {
        self.max_heap_bytes > 0
            && ((!self.has_weak_or_finalizer && self.young_bytes >= self.minor_gc_threshold)
                || self.live_bytes >= self.next_full_trigger)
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
        let is_ascii = match &obj {
            HeapObject::String(s) => s.is_ascii(),
            _ => false,
        };
        let is_weak_or_fin = matches!(
            obj,
            HeapObject::WeakMap(_)
                | HeapObject::WeakSet(_)
                | HeapObject::WeakRef(_)
                | HeapObject::FinalizationRegistry(_)
        );
        let is_ta = matches!(obj, HeapObject::TypedArray(_));
        let inline_str_row = match &obj {
            HeapObject::String(JsString::Inline {
                buf,
                len,
                is_ascii: true,
                ..
            }) => {
                let mut row = [JsValue::undefined(); INLINE_PROP_SLOTS];
                let mut raw = [0u8; INLINE_PROP_SLOTS * std::mem::size_of::<JsValue>()];
                let n = (*len as usize).min(INLINE_STR_MAX_BYTES);
                if let (Some(dst), Some(src)) = (raw.get_mut(..n), buf.get(..n)) {
                    dst.copy_from_slice(src);
                }
                for (i, slot) in row.iter_mut().enumerate() {
                    let start = i * 8;
                    let mut word = [0u8; 8];
                    if let Some(src) = raw.get(start..start + 8) {
                        word.copy_from_slice(src);
                    }
                    *slot = JsValue::from_bits(u64::from_ne_bytes(word));
                }
                row
            }
            _ => [JsValue::undefined(); INLINE_PROP_SLOTS],
        };
        let index = if let Some(idx) = self.free_list.pop() {
            if !self.native_fn_roots.is_empty() {
                self.native_fn_roots.remove(&idx);
            }
            if let Some(islot) = self.inline_slots.get_mut(idx as usize) {
                *islot = inline_str_row;
            }
            if !self.embedder_slots.is_empty()
                && let Some(eslot) = self.embedder_slots.get_mut(idx as usize)
            {
                *eslot = 0;
            }
            if let Some(slot) = self.slots.get_mut(idx as usize) {
                *slot = Some(obj);
            }
            if self.fast_meta_enabled {
                let meta = if is_ta {
                    self.compute_typed_array_fast_meta(idx as usize)
                } else {
                    self.slots
                        .get_mut(idx as usize)
                        .and_then(Option::as_mut)
                        .map(Self::compute_fast_meta)
                        .unwrap_or_default()
                };
                if let Some(fm) = self.fast_meta.get_mut(idx as usize) {
                    *fm = meta;
                }
            }
            if let Some(mark) = self.marks.get_mut(idx as usize) {
                *mark = false;
            }
            if let Some(flag) = self.string_is_ascii.get_mut(idx as usize) {
                *flag = is_ascii;
            }
            if let Some(g) = self.slot_gen.get_mut(idx as usize) {
                *g = GEN_YOUNG;
            }
            idx
        } else {
            let idx = u32::try_from(self.slots.len()).map_err(|_| EcmaError::OutOfMemory)?;
            self.slots.push(Some(obj));
            self.inline_slots.push(inline_str_row);
            if !self.embedder_slots.is_empty() {
                self.embedder_slots.push(0);
            }
            if self.fast_meta_enabled {
                let meta = if is_ta {
                    self.compute_typed_array_fast_meta(idx as usize)
                } else {
                    self.slots
                        .last_mut()
                        .and_then(Option::as_mut)
                        .map(Self::compute_fast_meta)
                        .unwrap_or_default()
                };
                self.fast_meta.push(meta);
            }
            self.marks.push(false);
            self.string_is_ascii.push(is_ascii);
            self.slot_gen.push(GEN_YOUNG);
            idx
        };
        if is_weak_or_fin {
            self.has_weak_or_finalizer = true;
        }
        self.young_slots.push(index);
        self.young_bytes = self.young_bytes.saturating_add(size);
        self.live_bytes = self.live_bytes.saturating_add(size);
        Ok(Handle::new(kind, index))
    }

    /// Allocates a context with `slots` uninitialized slots under `parent`.
    pub fn alloc_context(&mut self, parent: Option<Handle>, slots: usize) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Context(JsContext {
            parent,
            slots: vec![JsValue::empty(); slots].into_boxed_slice(),
        }))
    }

    /// Allocates a shallow copy of context `ctx` with the same parent and slot values.
    pub fn copy_context(&mut self, ctx: Handle) -> EcmaResult<Handle> {
        let copy = match self.get(ctx) {
            Some(HeapObject::Context(c)) => c.clone(),
            _ => return Err(EcmaError::TypeError("Invalid context".into())),
        };
        self.alloc(HeapObject::Context(copy))
    }

    /// Returns the parent of context `ctx`.
    #[inline]
    pub fn context_parent(&self, ctx: Handle) -> Option<Handle> {
        match self.get(ctx) {
            Some(HeapObject::Context(c)) => c.parent,
            _ => None,
        }
    }

    /// Walks `depth` parent links up from `ctx`.
    #[inline]
    pub fn context_at(&self, ctx: Option<Handle>, depth: u16) -> Option<Handle> {
        let mut cur = ctx?;
        for _ in 0..depth {
            cur = self.context_parent(cur)?;
        }
        Some(cur)
    }

    /// Reads slot `slot` of context `ctx`.
    #[inline]
    pub fn context_slot(&self, ctx: Handle, slot: u16) -> Option<JsValue> {
        match self.get(ctx) {
            Some(HeapObject::Context(c)) => c.slots.get(slot as usize).copied(),
            _ => None,
        }
    }

    /// Writes slot `slot` of context `ctx` and runs the write barrier.
    ///
    /// The slot array never moves, so the context's `fast_meta` entry stays valid.
    /// Returns `false` when `ctx` is not a context or `slot` is out of range.
    #[inline]
    pub fn set_context_slot(&mut self, ctx: Handle, slot: u16, val: JsValue) -> bool {
        let idx = ctx.index() as usize;
        let stored = match self.slots.get_mut(idx).and_then(Option::as_mut) {
            Some(HeapObject::Context(c)) => match c.slots.get_mut(slot as usize) {
                Some(cell) => {
                    *cell = val;
                    true
                }
                None => false,
            },
            _ => false,
        };
        if stored && val.as_handle().is_some() {
            self.write_barrier(idx);
        }
        stored
    }

    /// Allocates a string object, storing strings up to [`INLINE_STR_MAX_BYTES`] inline.
    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> EcmaResult<Handle> {
        self.alloc(HeapObject::String(JsString::from_str_inline_or_flat(s)))
    }

    /// Allocates an inline ASCII string without re-validating UTF-8 or ASCII.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn alloc_inline_ascii(&mut self, bytes: &[u8]) -> EcmaResult<Handle> {
        debug_assert!(bytes.len() <= INLINE_STR_MAX_BYTES && bytes.is_ascii());
        let mut buf = [0u8; INLINE_STR_MAX_BYTES];
        buf[..bytes.len()].copy_from_slice(bytes);
        self.alloc(HeapObject::String(JsString::Inline {
            buf,
            len: bytes.len() as u8,
            utf16_len: bytes.len() as u8,
            is_ascii: true,
        }))
    }

    /// Allocates a flat string object.
    pub fn alloc_string(&mut self, s: impl Into<String>) -> EcmaResult<JsValue> {
        let handle = self.alloc(HeapObject::String(JsString::from_flat(s.into())))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Concatenates two heap string handles, allocating a lazy [`JsString::Cons`] node when
    /// the combined byte length meets [`CONS_MIN_BYTES`].
    pub fn alloc_cons_string(&mut self, left: Handle, right: Handle) -> EcmaResult<Handle> {
        let (l_bytes, l_u16, l_ascii) = match self.get(left) {
            Some(HeapObject::String(s)) => (s.byte_len(), s.utf16_len(), s.is_ascii()),
            _ => return Err(EcmaError::TypeError("Expected string operand".into())),
        };
        let (r_bytes, r_u16, r_ascii) = match self.get(right) {
            Some(HeapObject::String(s)) => (s.byte_len(), s.utf16_len(), s.is_ascii()),
            _ => return Err(EcmaError::TypeError("Expected string operand".into())),
        };
        if l_bytes == 0 {
            return Ok(right);
        }
        if r_bytes == 0 {
            return Ok(left);
        }
        let total_bytes = l_bytes.saturating_add(r_bytes);
        let total_u16 = l_u16.saturating_add(r_u16);
        let (Ok(byte_len), Ok(utf16_len)) = (u32::try_from(total_bytes), u32::try_from(total_u16))
        else {
            let mut buf = String::with_capacity(total_bytes);
            self.append_string_to(left, &mut buf);
            self.append_string_to(right, &mut buf);
            return self.alloc(HeapObject::String(JsString::from_flat(buf)));
        };
        if total_bytes <= INLINE_STR_MAX_BYTES
            && let (Some(HeapObject::String(ls)), Some(HeapObject::String(rs))) =
                (self.get(left), self.get(right))
            && let (Some(l_str), Some(r_str)) = (ls.as_flat_str(), rs.as_flat_str())
        {
            let mut buf = [0u8; INLINE_STR_MAX_BYTES];
            let l_len = l_str.len();
            buf[..l_len].copy_from_slice(l_str.as_bytes());
            buf[l_len..total_bytes].copy_from_slice(r_str.as_bytes());
            return self.alloc(HeapObject::String(JsString::Inline {
                buf,
                len: total_bytes as u8,
                utf16_len: total_u16 as u8,
                is_ascii: l_ascii && r_ascii,
            }));
        }
        if total_bytes < CONS_MIN_BYTES {
            let mut buf = String::with_capacity(total_bytes);
            self.append_string_to(left, &mut buf);
            self.append_string_to(right, &mut buf);
            return self.alloc(HeapObject::String(JsString::from_flat(buf)));
        }
        self.alloc(HeapObject::String(JsString::Cons {
            left,
            right,
            byte_len,
            utf16_len,
            is_ascii: l_ascii && r_ascii,
        }))
    }

    /// Allocates a substring of `handle` over `[byte_start..byte_end]`, creating a zero-copy
    /// [`JsString::Sliced`] view when the slice length meets [`SLICE_MIN_BYTES`].
    pub fn alloc_sliced_string(
        &mut self,
        handle: Handle,
        byte_start: usize,
        byte_end: usize,
    ) -> EcmaResult<Handle> {
        if byte_end <= byte_start {
            return self.alloc(HeapObject::String(JsString::from_str_inline_or_flat("")));
        }
        let slice_len = byte_end - byte_start;
        if slice_len <= INLINE_STR_MAX_BYTES {
            let s = self
                .flatten_string(handle)
                .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
            let sub = s
                .get(byte_start..byte_end)
                .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
            let mut buf = [0u8; INLINE_STR_MAX_BYTES];
            buf[..slice_len].copy_from_slice(sub.as_bytes());
            let is_ascii = sub.is_ascii();
            let utf16_len = if is_ascii {
                slice_len as u8
            } else {
                sub.encode_utf16().count() as u8
            };
            return self.alloc(HeapObject::String(JsString::Inline {
                buf,
                len: slice_len as u8,
                utf16_len,
                is_ascii,
            }));
        }
        let _ = self
            .flatten_string(handle)
            .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
        let idx = handle.index() as usize;
        let (parent, abs_start, is_ascii, promoted) =
            match self.slots.get_mut(idx).and_then(Option::as_mut) {
                Some(HeapObject::String(s)) => match s {
                    JsString::Inline { .. } => {
                        return Err(EcmaError::RangeError("Invalid string slice bounds".into()));
                    }
                    JsString::Flat {
                        text,
                        utf16_len,
                        is_ascii,
                    } => {
                        let parent_len = text.len();
                        if slice_len < 64
                            && parent_len > SLICE_RETENTION_PARENT_MIN_BYTES
                            && slice_len.saturating_mul(SLICE_RETENTION_MAX_RATIO) < parent_len
                        {
                            let sub = text
                                .get(byte_start..byte_end)
                                .ok_or_else(|| {
                                    EcmaError::RangeError("Invalid string slice bounds".into())
                                })?
                                .to_owned();
                            return self.alloc(HeapObject::String(JsString::from_flat(sub)));
                        }
                        let shared: Arc<str> = Arc::from(text.as_str());
                        let is_ascii = *is_ascii;
                        let utf16_len = *utf16_len;
                        *s = JsString::Shared {
                            text: Arc::clone(&shared),
                            utf16_len,
                            is_ascii,
                        };
                        (shared, byte_start, is_ascii, true)
                    }
                    JsString::Shared { text, is_ascii, .. } => {
                        let parent_len = text.len();
                        if slice_len < 64
                            && parent_len > SLICE_RETENTION_PARENT_MIN_BYTES
                            && slice_len.saturating_mul(SLICE_RETENTION_MAX_RATIO) < parent_len
                        {
                            let sub = text
                                .get(byte_start..byte_end)
                                .ok_or_else(|| {
                                    EcmaError::RangeError("Invalid string slice bounds".into())
                                })?
                                .to_owned();
                            return self.alloc(HeapObject::String(JsString::from_flat(sub)));
                        }
                        (Arc::clone(text), byte_start, *is_ascii, false)
                    }
                    JsString::Sliced {
                        parent,
                        byte_start: base,
                        byte_len,
                        is_ascii,
                        ..
                    } => {
                        if byte_end > *byte_len as usize {
                            return Err(EcmaError::RangeError("slice end out of bounds".into()));
                        }
                        let abs_start = (*base as usize) + byte_start;
                        let parent_len = parent.len();
                        if slice_len < 64
                            && parent_len > SLICE_RETENTION_PARENT_MIN_BYTES
                            && slice_len.saturating_mul(SLICE_RETENTION_MAX_RATIO) < parent_len
                        {
                            let abs_end = abs_start.saturating_add(slice_len);
                            let sub = parent
                                .get(abs_start..abs_end)
                                .ok_or_else(|| {
                                    EcmaError::RangeError("Invalid string slice bounds".into())
                                })?
                                .to_owned();
                            return self.alloc(HeapObject::String(JsString::from_flat(sub)));
                        }
                        (Arc::clone(parent), abs_start, *is_ascii, false)
                    }
                    JsString::Cons { .. } => {
                        return Err(EcmaError::TypeError("Expected string receiver".into()));
                    }
                },
                _ => return Err(EcmaError::TypeError("Expected string receiver".into())),
            };
        if promoted {
            self.refresh_fast_meta(handle);
        }
        let abs_end = abs_start.saturating_add(slice_len);
        let sub_str = parent
            .get(abs_start..abs_end)
            .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
        let utf16_len = if is_ascii {
            slice_len
        } else {
            sub_str.encode_utf16().count()
        };
        let (Ok(byte_start_u32), Ok(byte_len_u32), Ok(utf16_len_u32)) = (
            u32::try_from(abs_start),
            u32::try_from(slice_len),
            u32::try_from(utf16_len),
        ) else {
            return self.alloc(HeapObject::String(JsString::from_flat(sub_str.to_owned())));
        };
        self.alloc(HeapObject::String(JsString::Sliced {
            parent,
            byte_start: byte_start_u32,
            byte_len: byte_len_u32,
            utf16_len: utf16_len_u32,
            is_ascii,
        }))
    }

    fn append_string_to(&self, handle: Handle, out: &mut String) {
        let mut stack = vec![handle];
        while let Some(cur) = stack.pop() {
            match self.get(cur) {
                Some(HeapObject::String(JsString::Cons { left, right, .. })) => {
                    stack.push(*right);
                    stack.push(*left);
                }
                Some(HeapObject::String(s)) => {
                    if let Some(flat) = s.as_flat_str() {
                        out.push_str(flat);
                    }
                }
                _ => {}
            }
        }
    }

    /// Iteratively materializes a [`JsString::Cons`] rope (or flat/sliced string) without recursion.
    pub fn collect_cons_string(&self, handle: Handle) -> String {
        let cap = match self.get(handle) {
            Some(HeapObject::String(s)) => s.byte_len(),
            _ => return String::new(),
        };
        let mut out = String::with_capacity(cap);
        self.append_string_to(handle, &mut out);
        out
    }

    /// Returns the cached UTF-16 code unit length of a string handle in O(1).
    #[inline]
    pub fn str_utf16_len(&self, handle: Handle) -> Option<usize> {
        if handle.kind() != HeapKind::String {
            return None;
        }
        match self.get(handle)? {
            HeapObject::String(s) => Some(s.utf16_len()),
            _ => None,
        }
    }

    /// Flattens a [`JsString::Cons`] rope in place and returns its contiguous `&str`.
    pub fn flatten_string(&mut self, handle: Handle) -> Option<&str> {
        self.flatten_string_info(handle).map(|(s, _)| s)
    }

    /// Flattens a [`JsString::Cons`] rope in place if needed and returns `(text, is_ascii)`.
    pub fn flatten_string_info(&mut self, handle: Handle) -> Option<(&str, bool)> {
        if handle.kind() != HeapKind::String {
            return None;
        }
        let idx = handle.index() as usize;
        let is_cons = matches!(
            self.slots.get(idx)?.as_ref()?,
            HeapObject::String(JsString::Cons { .. })
        );
        if is_cons {
            let flat = self.collect_cons_string(handle);
            let added_bytes = flat.len();
            let js_str = JsString::from_flat(flat);
            let is_ascii = js_str.is_ascii();
            self.live_bytes = self.live_bytes.saturating_add(added_bytes);
            if let Some(flag) = self.string_is_ascii.get_mut(idx) {
                *flag = is_ascii;
            }
            if let Some(slot) = self.slots.get_mut(idx) {
                *slot = Some(HeapObject::String(js_str));
            }
            self.refresh_fast_meta(handle);
        }
        match self.slots.get(idx)?.as_ref()? {
            HeapObject::String(s) => {
                let is_ascii = self.string_is_ascii.get(idx).copied().unwrap_or(false);
                Some((s.as_flat_str()?, is_ascii))
            }
            _ => None,
        }
    }

    /// Allocates a `BigInt` object.
    pub fn alloc_bigint(&mut self, n: i128) -> EcmaResult<JsValue> {
        let handle = self.alloc(HeapObject::BigInt(n))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates an empty ordinary object with root shape.
    pub fn alloc_object(&mut self, proto: Option<Handle>) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Object(JsObject {
            shape: ShapeId::ROOT,
            slot_len: 0,
            overflow: None,
            proto,
            accessors: None,
            dict: None,
            frozen: false,
            extensible: true,
            is_prototype: false,
            host_data: None,
        }))
    }

    /// Allocates an ordinary object with `shape` and up to `INLINE_PROP_SLOTS` initialized inline slots.
    pub(crate) fn alloc_object_with_inline(
        &mut self,
        proto: Option<Handle>,
        shape: ShapeId,
        slots: &[JsValue],
    ) -> EcmaResult<Handle> {
        let count = slots.len().min(INLINE_PROP_SLOTS);
        let handle = self.alloc(HeapObject::Object(JsObject {
            shape,
            slot_len: count as u32,
            overflow: None,
            proto,
            accessors: None,
            dict: None,
            frozen: false,
            extensible: true,
            is_prototype: false,
            host_data: None,
        }))?;
        let idx = handle.index() as usize;
        if let Some(dst) = self
            .inline_slots
            .get_mut(idx)
            .and_then(|r| r.get_mut(..count))
        {
            dst.copy_from_slice(&slots[..count]);
        }
        if self.fast_meta_enabled {
            self.refresh_fast_meta(handle);
        }
        Ok(handle)
    }

    /// Allocates an ordinary object with `shape` and three initialized inline slots.
    pub(crate) fn alloc_object_with_inline_3(
        &mut self,
        proto: Option<Handle>,
        shape: ShapeId,
        slots: [JsValue; 3],
    ) -> EcmaResult<Handle> {
        self.alloc_object_with_inline(proto, shape, &slots)
    }

    /// Marks an ordinary object as having been installed as a prototype.
    #[inline]
    pub(crate) fn mark_as_prototype(&mut self, handle: Handle) {
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            o.is_prototype = true;
        }
        if self.fast_meta_enabled {
            self.refresh_fast_meta(handle);
        }
    }

    /// Returns a reusable small array backing vector with capacity at least `min_cap`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn take_reusable_array_vec(&mut self, min_cap: usize) -> Vec<JsValue> {
        if min_cap <= 16
            && let Some(mut v) = self.free_array_vecs.pop()
        {
            if v.capacity() < min_cap {
                v.reserve(min_cap);
            }
            return v;
        }
        Vec::with_capacity(min_cap)
    }

    /// Allocates a dense array object.
    pub fn alloc_array(&mut self, elements: Vec<JsValue>) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Array(elements))
    }

    /// Allocates a pending promise object.
    pub fn alloc_promise(&mut self) -> EcmaResult<Handle> {
        self.alloc(HeapObject::Promise(Box::new(JsPromise {
            state: PromiseState::Pending,
            reactions: Vec::new(),
        })))
    }

    /// Borrows a heap object by handle.
    ///
    /// Only heap internals use this. Other code goes through the typed views.
    #[inline]
    pub(in crate::heap) fn get(&self, handle: Handle) -> Option<&HeapObject> {
        self.slots.get(handle.index() as usize)?.as_ref()
    }

    /// Mutably borrows a heap object by handle.
    ///
    /// Invalidates its `fast_meta` entry to [`FAST_META_SLOW`] before returning so callers
    /// cannot leave a stale `data_ptr` or `shape_or_tag` visible to native JIT code.
    #[inline]
    pub(in crate::heap) fn get_mut(&mut self, handle: Handle) -> Option<&mut HeapObject> {
        let idx = handle.index() as usize;
        self.prepare_write(idx);
        self.slots.get_mut(idx)?.as_mut()
    }

    /// Clears the `fast_meta` entry at `idx` and runs the write barrier before a cell write.
    #[inline]
    fn prepare_write(&mut self, idx: usize) {
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        self.write_barrier(idx);
    }

    /// Returns the string contents if `handle` references a string object.
    #[inline]
    pub fn get_string(&self, handle: Handle) -> Option<Cow<'_, str>> {
        if handle.kind() != HeapKind::String {
            return None;
        }
        match self.get(handle)? {
            HeapObject::String(s) => match s.as_flat_str() {
                Some(flat) => Some(Cow::Borrowed(flat)),
                None => Some(Cow::Owned(self.collect_cons_string(handle))),
            },
            _ => None,
        }
    }

    /// Returns `(text, is_ascii)` if `handle` references a string object.
    #[inline]
    pub fn get_string_info(&self, handle: Handle) -> Option<(Cow<'_, str>, bool)> {
        if handle.kind() != HeapKind::String {
            return None;
        }
        let idx = handle.index() as usize;
        match self.slots.get(idx)?.as_ref()? {
            HeapObject::String(s) => {
                let is_ascii = self.string_is_ascii.get(idx).copied().unwrap_or(false);
                match s.as_flat_str() {
                    Some(flat) => Some((Cow::Borrowed(flat), is_ascii)),
                    None => Some((Cow::Owned(self.collect_cons_string(handle)), is_ascii)),
                }
            }
            _ => None,
        }
    }

    /// Returns the string contents if `value` is a string handle.
    #[inline]
    pub fn as_str(&self, value: JsValue) -> Option<Cow<'_, str>> {
        self.get_string(value.as_handle()?)
    }

    /// Returns `(text, is_ascii)` if `value` is a string handle.
    #[inline]
    pub fn as_str_info(&self, value: JsValue) -> Option<(Cow<'_, str>, bool)> {
        self.get_string_info(value.as_handle()?)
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

    /// Fast single-element push onto a plain mutable array without double slot lookup.
    ///
    /// Returns `None` on OOM, length overflow, or non-array slot so the caller falls back.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn array_push_fast(&mut self, handle: Handle, val: JsValue) -> Option<i32> {
        if self.live_bytes.saturating_add(8) > self.max_heap_bytes {
            return None;
        }
        let idx = handle.index() as usize;
        let Some(Some(HeapObject::Array(elems))) = self.slots.get_mut(idx) else {
            return None;
        };
        if elems.len() >= i32::MAX as usize {
            return None;
        }
        elems.push(val);
        let new_len = elems.len();
        let data_ptr = elems.as_mut_ptr().cast::<u64>();
        self.live_bytes = self.live_bytes.saturating_add(8);
        if self.fast_meta_enabled
            && let Some(dst) = self.fast_meta.get_mut(idx)
        {
            dst.len = new_len as u32;
            dst.data_ptr = data_ptr;
        }
        if val.as_handle().is_some() {
            self.write_barrier(idx);
        }
        Some(new_len as i32)
    }

    /// Fast pop from a plain mutable array without double slot lookup.
    ///
    /// Returns `Some(undefined)` when empty, or `None` on sparse holes or non-array slot.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn array_pop_fast(&mut self, handle: Handle) -> Option<JsValue> {
        let idx = handle.index() as usize;
        let Some(Some(HeapObject::Array(elems))) = self.slots.get_mut(idx) else {
            return None;
        };
        let Some(last) = elems.last().copied() else {
            return Some(JsValue::undefined());
        };
        if last.is_empty() {
            return None;
        }
        let popped = elems.pop()?;
        let new_len = elems.len();
        self.live_bytes = self.live_bytes.saturating_sub(8);
        if self.fast_meta_enabled
            && let Some(dst) = self.fast_meta.get_mut(idx)
        {
            dst.len = new_len as u32;
        }
        Some(popped)
    }

    /// Returns the `BigInt` value if `value` is a `BigInt` handle.
    #[inline]
    pub fn as_bigint(&self, value: JsValue) -> Option<i128> {
        let handle = value.as_handle()?;
        if handle.kind() != HeapKind::BigInt {
            return None;
        }
        match self.get(handle)? {
            HeapObject::BigInt(n) => Some(*n),
            _ => None,
        }
    }

    /// Borrows the raw byte slice of an `ArrayBuffer` or `SharedArrayBuffer`.
    #[inline]
    pub fn buffer_bytes(&self, handle: Handle) -> Option<&[u8]> {
        match self.get(handle)? {
            HeapObject::ArrayBuffer(b) => Some(b.data.as_slice()),
            HeapObject::SharedArrayBuffer(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// Borrows the raw byte slice of an `ArrayBuffer` or `SharedArrayBuffer`,
    /// running any registered `on_before_read` hook first.
    #[inline]
    pub fn buffer_bytes_synced(&mut self, handle: Handle) -> Option<&[u8]> {
        match self.get_mut(handle)? {
            HeapObject::ArrayBuffer(b) => {
                if let Some(hook) = b.on_before_read.clone() {
                    hook(&mut b.data);
                }
                Some(b.data.as_slice())
            }
            HeapObject::SharedArrayBuffer(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// Mutably borrows the raw byte slice of an `ArrayBuffer` or `SharedArrayBuffer`.
    ///
    /// Runs any registered `on_before_read` hook first and marks `ArrayBuffer` dirty.
    #[inline]
    pub fn buffer_bytes_mut(&mut self, handle: Handle) -> Option<&mut [u8]> {
        match self.get_mut(handle)? {
            HeapObject::ArrayBuffer(b) => {
                if let Some(hook) = b.on_before_read.clone() {
                    hook(&mut b.data);
                }
                b.dirty = true;
                Some(b.data.as_mut_slice())
            }
            HeapObject::SharedArrayBuffer(b) => Some(b.as_mut_slice()),
            _ => None,
        }
    }

    /// Returns `true` if an `ArrayBuffer` was mutated by JS since the last clear,
    /// `true` for `SharedArrayBuffer`, or `false` otherwise.
    #[inline]
    pub fn is_buffer_dirty(&self, handle: Handle) -> bool {
        match self.get(handle) {
            Some(HeapObject::ArrayBuffer(b)) => b.dirty,
            Some(HeapObject::SharedArrayBuffer(_)) => true,
            _ => false,
        }
    }

    /// Clears the dirty flag on an `ArrayBuffer`.
    #[inline]
    pub fn clear_buffer_dirty(&mut self, handle: Handle) {
        if let Some(HeapObject::ArrayBuffer(b)) = self.get_mut(handle) {
            b.dirty = false;
            self.invalidate_typed_array_views(handle);
        }
    }

    /// Installs or clears the lazy read-sync hook on an `ArrayBuffer`.
    #[inline]
    pub fn set_buffer_read_hook(&mut self, handle: Handle, hook: Option<BufferReadHook>) {
        if let Some(HeapObject::ArrayBuffer(b)) = self.get_mut(handle) {
            b.on_before_read = hook;
            self.invalidate_typed_array_views(handle);
        }
    }

    /// Sets a named property on an ordinary object, transitioning its hidden class if needed.
    ///
    /// Respects frozen, non-extensible objects and non-writable data descriptors by leaving the
    /// existing slot unchanged (sloppy-mode semantics).
    pub fn set_property(
        &mut self,
        handle: Handle,
        key: &str,
        value: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        let k = shapes.atoms.key(key);
        self.set_property_key(handle, k, value, shapes)
    }

    /// Sets a property by [`PropertyKey`]. See [`Heap::set_property`].
    pub fn set_property_key(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        let (is_dict, shape, slot_count, frozen, extensible, existing_slot, writable) = match self
            .get(handle)
        {
            Some(HeapObject::Object(o)) => {
                if let Some(dict) = o.dict.as_ref() {
                    let existing = dict.get_index(key).map(|i| i as u32);
                    let writable = existing
                        .and_then(|i| dict.entries.get(i as usize))
                        .and_then(|e| e.2)
                        .is_none_or(|d| matches!(d.kind, PropertyKind::Data) && d.attrs.writable);
                    (
                        true,
                        o.shape,
                        dict.len(),
                        o.frozen,
                        o.extensible,
                        existing,
                        writable,
                    )
                } else {
                    let found = shapes.find(o.shape, key);
                    let writable = found.is_none_or(|(_, attrs)| attrs.is_writable_data());
                    (
                        false,
                        o.shape,
                        o.slot_len as usize,
                        o.frozen,
                        o.extensible,
                        found.map(|(slot, _)| slot),
                        writable,
                    )
                }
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
            let idx = handle.index() as usize;
            if self.fast_meta_enabled
                && let Some(fm) = self.fast_meta.get_mut(idx)
            {
                *fm = FastSlotMeta::default();
            }
            if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx) {
                if let Some(dict) = o.dict.as_mut() {
                    if let Some(entry) = dict.entries.get_mut(slot as usize) {
                        entry.1 = value;
                    }
                } else if let Some(row) = self.inline_slots.get_mut(idx) {
                    write_object_slot_parts(o, row, slot, value);
                }
            }
            self.write_barrier(idx);
            self.refresh_fast_meta(handle);
            return Ok(slot);
        }
        if frozen || !extensible {
            return Ok(0);
        }
        if is_dict {
            self.grow_accounting(VALUE_BYTES)?;
            if let Some(HeapObject::Object(o)) = self.get_mut(handle)
                && let Some(dict) = o.dict.as_mut()
            {
                let (idx, _) = dict.insert(key, value, None);
                return Ok(idx as u32);
            }
            return Ok(0);
        }
        if slot_count >= self.dict_threshold(handle) {
            self.grow_accounting(VALUE_BYTES)?;
            return Ok(self.insert_into_dict(handle, key, value, None, shapes));
        }
        let (new_shape, slot, added) =
            match shapes.try_transition_key(shape, key, SlotAttrs::DEFAULT) {
                Ok(res) => res,
                Err(EcmaError::OutOfMemory) => {
                    self.grow_accounting(VALUE_BYTES)?;
                    return Ok(self.insert_into_dict(handle, key, value, None, shapes));
                }
                Err(e) => return Err(e),
            };
        if added && slot as usize >= slot_count {
            self.grow_accounting(VALUE_BYTES)?;
        }
        let idx = handle.index() as usize;
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx)
            && let Some(row) = self.inline_slots.get_mut(idx)
        {
            o.shape = new_shape;
            write_object_slot_parts(o, row, slot, value);
        }
        self.write_barrier(idx);
        self.refresh_fast_meta(handle);
        Ok(slot)
    }

    /// Returns the own-property count at which `handle` leaves shape mode.
    #[inline]
    fn dict_threshold(&self, handle: Handle) -> usize {
        if matches!(self.get(handle), Some(HeapObject::Object(o)) if o.is_prototype) {
            PROTO_DICT_MODE_THRESHOLD
        } else {
            DICT_MODE_THRESHOLD
        }
    }

    /// Converts `handle` to dictionary mode and inserts `key`.
    ///
    /// The caller accounts for any new entry. Returns the dictionary entry index.
    fn insert_into_dict(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        desc: Option<PropertyDescriptor>,
        shapes: &ShapeTable,
    ) -> u32 {
        let idx = handle.index() as usize;
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        self.write_barrier(idx);
        if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx)
            && let Some(row) = self.inline_slots.get_mut(idx)
        {
            convert_object_to_dict(o, row, shapes);
            if let Some(dict) = o.dict.as_mut() {
                let (entry, _) = dict.insert(key, value, desc);
                return entry as u32;
            }
        }
        0
    }

    /// Converts `handle` to dictionary mode without adding a property.
    fn convert_to_dict(&mut self, handle: Handle, shapes: &ShapeTable) {
        let idx = handle.index() as usize;
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        self.write_barrier(idx);
        if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx)
            && let Some(row) = self.inline_slots.get_mut(idx)
        {
            convert_object_to_dict(o, row, shapes);
        }
        self.refresh_fast_meta(handle);
    }

    /// Transitions a plain ordinary object from `old_shape` to `new_shape` by writing
    /// `val` into inline slot `slot` without allocating, running GC, or throwing.
    ///
    /// Returns `true` when the fast transition succeeded, or `false` if any guard failed.
    #[inline]
    pub(crate) fn transition_object_inline_slot(
        &mut self,
        handle: Handle,
        old_shape: ShapeId,
        new_shape: ShapeId,
        slot: u32,
        val: JsValue,
        expected_proto: Handle,
    ) -> bool {
        if (slot as usize) >= INLINE_PROP_SLOTS {
            return false;
        }
        let idx = handle.index() as usize;
        let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx) else {
            return false;
        };
        if o.shape != old_shape
            || o.slot_len != slot
            || !o.extensible
            || o.frozen
            || o.is_prototype
            || o.dict.is_some()
            || !old_shape.is_plain()
            || !new_shape.is_plain()
            || o.proto != Some(expected_proto)
        {
            return false;
        }
        let Some(row) = self.inline_slots.get_mut(idx) else {
            return false;
        };
        o.shape = new_shape;
        o.slot_len = slot + 1;
        row[slot as usize] = val;
        if val.as_handle().is_some() {
            self.write_barrier(idx);
        }
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            fm.shape_or_tag = new_shape.0;
            fm.len = slot + 1;
            fm.data_ptr = INLINE_SLOT_SENTINEL;
            fm.proto_index = expected_proto.index();
        }
        true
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
        let k = shapes.atoms.key(key);
        self.define_property_key(handle, k, value, desc, shapes)
    }

    /// Defines a property by [`PropertyKey`]. See [`Heap::define_property`].
    ///
    /// In shape mode the attributes live in the shape. A changed attribute moves the
    /// object to a reconfigured shape with the same slot layout.
    pub fn define_property_key(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        desc: PropertyDescriptor,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        let (is_dict, shape, slot_count, frozen, existing_slot, existing_desc, existing_val) =
            match self.get(handle) {
                Some(HeapObject::Object(o)) => {
                    if let Some(dict) = o.dict.as_ref() {
                        let existing = dict.get_index(key).map(|i| i as u32);
                        let (existing_val, existing_desc) = existing
                            .and_then(|i| dict.entries.get(i as usize))
                            .map_or((JsValue::undefined(), None), |(_, v, d)| (*v, *d));
                        (
                            true,
                            o.shape,
                            dict.len(),
                            o.frozen,
                            existing,
                            existing_desc,
                            existing_val,
                        )
                    } else {
                        let existing = shapes.lookup_key(o.shape, key);
                        let existing_desc = existing.and_then(|s| o.slot_desc(shapes, s));
                        let existing_val = existing
                            .and_then(|s| {
                                self.inline_slots
                                    .get(handle.index() as usize)
                                    .and_then(|row| read_object_slot_parts(o, row, s))
                            })
                            .unwrap_or_else(JsValue::undefined);
                        (
                            false,
                            o.shape,
                            o.slot_len as usize,
                            o.frozen,
                            existing,
                            existing_desc,
                            existing_val,
                        )
                    }
                }
                _ => {
                    return Err(EcmaError::TypeError(
                        "Cannot define property on non-object".into(),
                    ));
                }
            };
        if existing_slot.is_none() && (frozen || !self.is_extensible(handle)) {
            return Err(EcmaError::TypeError(format!(
                "Cannot define property '{}': object is not extensible",
                shapes.key_name(key)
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
                    "Cannot redefine non-configurable property '{}'",
                    shapes.key_name(key)
                )));
            }
            if matches!(prev.kind, PropertyKind::Data) && !prev.attrs.writable {
                let same_value = value.to_bits() == existing_val.to_bits()
                    || (value.as_f64().is_some_and(f64::is_nan)
                        && existing_val.as_f64().is_some_and(f64::is_nan));
                if !same_value {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot redefine non-configurable property '{}'",
                        shapes.key_name(key)
                    )));
                }
                return Ok(existing_slot.unwrap_or(0));
            }
        }
        let stored_val = match desc.kind {
            PropertyKind::Data => value,
            PropertyKind::Accessor { .. } => JsValue::undefined(),
        };
        let stored_desc = desc.is_non_default().then_some(desc);
        if is_dict {
            if existing_slot.is_none() {
                self.grow_accounting(VALUE_BYTES)?;
            }
            if let Some(HeapObject::Object(o)) = self.get_mut(handle)
                && let Some(dict) = o.dict.as_mut()
            {
                let (idx, _) = dict.insert(key, stored_val, stored_desc);
                return Ok(idx as u32);
            }
            return Ok(0);
        }
        if existing_slot.is_none() && slot_count >= self.dict_threshold(handle) {
            self.grow_accounting(VALUE_BYTES)?;
            return Ok(self.insert_into_dict(handle, key, stored_val, stored_desc, shapes));
        }
        let attrs = SlotAttrs::from_descriptor(&desc);
        let step = match existing_slot {
            Some(slot) => shapes
                .try_reconfigure(shape, slot, attrs)
                .map(|s| (s, slot, false)),
            None => shapes.try_transition_key(shape, key, attrs),
        };
        let (new_shape, slot, added) = match step {
            Ok(res) => res,
            Err(EcmaError::OutOfMemory) => {
                if existing_slot.is_none() {
                    self.grow_accounting(VALUE_BYTES)?;
                }
                return Ok(self.insert_into_dict(handle, key, stored_val, stored_desc, shapes));
            }
            Err(e) => return Err(e),
        };
        if added && slot as usize >= slot_count {
            self.grow_accounting(VALUE_BYTES)?;
        }
        let idx = handle.index() as usize;
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx)
            && let Some(row) = self.inline_slots.get_mut(idx)
        {
            o.shape = new_shape;
            write_object_slot_parts(o, row, slot, stored_val);
            o.put_accessor(slot, desc_accessor_pair(&desc));
        }
        self.write_barrier(idx);
        self.refresh_fast_meta(handle);
        Ok(slot)
    }

    /// Returns the own slot value and [`PropertyDescriptor`] for `key`, if present.
    pub fn get_property_descriptor(
        &self,
        handle: Handle,
        key: &str,
        shapes: &ShapeTable,
    ) -> Option<(JsValue, PropertyDescriptor)> {
        self.get_property_descriptor_key(handle, shapes.atoms.lookup_key(key)?, shapes)
    }

    /// Returns the own slot value and descriptor for `key`. See [`Heap::get_property_descriptor`].
    pub fn get_property_descriptor_key(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<(JsValue, PropertyDescriptor)> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        if let Some(dict) = o.dict.as_ref() {
            let (val, desc) = dict.get(key)?;
            return Some((val, desc.unwrap_or_else(PropertyDescriptor::data_default)));
        }
        let slot = shapes.lookup_key(o.shape, key)?;
        let val = self
            .inline_slots
            .get(handle.index() as usize)
            .and_then(|row| read_object_slot_parts(o, row, slot))
            .unwrap_or_else(JsValue::undefined);
        Some((val, o.slot_desc_or_default(shapes, slot)))
    }

    /// Returns `true` if `slot` on `handle` is enumerable (defaults to `true`).
    #[inline]
    pub fn is_enumerable_slot(&self, handle: Handle, slot: u32, shapes: &ShapeTable) -> bool {
        match self.get(handle) {
            Some(HeapObject::Object(o)) => {
                if let Some(dict) = o.dict.as_ref() {
                    dict.entries
                        .get(slot as usize)
                        .and_then(|e| e.2)
                        .is_none_or(|desc| desc.attrs.enumerable)
                } else {
                    shapes.slot_attrs(o.shape, slot).enumerable()
                }
            }
            _ => true,
        }
    }

    /// Returns the accessor pair of `key` on `handle`, if `key` is an own accessor.
    pub fn accessor_pair(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<AccessorPair> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        if let Some(dict) = o.dict.as_ref() {
            let (_, desc) = dict.get(key)?;
            return desc.as_ref().and_then(desc_accessor_pair);
        }
        let (slot, attrs) = shapes.find(o.shape, key)?;
        attrs.is_accessor().then(|| o.accessor_at(slot))
    }

    /// Replaces the getter/setter pair of an existing own accessor `key`.
    ///
    /// Returns `false` when `key` is absent or not an accessor. Attributes are unchanged.
    pub fn set_accessor_pair(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        pair: AccessorPair,
        shapes: &ShapeTable,
    ) -> bool {
        let Some(HeapObject::Object(o)) = self.get_mut(handle) else {
            return false;
        };
        let done = if let Some(dict) = o.dict.as_mut() {
            match dict
                .get_index(key)
                .and_then(|i| dict.entries.get_mut(i))
                .and_then(|e| e.2.as_mut())
            {
                Some(d) if matches!(d.kind, PropertyKind::Accessor { .. }) => {
                    d.kind = PropertyKind::Accessor {
                        getter: pair.getter,
                        setter: pair.setter,
                    };
                    true
                }
                _ => false,
            }
        } else {
            match shapes.find(o.shape, key) {
                Some((slot, attrs)) if attrs.is_accessor() => {
                    o.put_accessor(slot, Some(pair));
                    true
                }
                _ => false,
            }
        };
        if done {
            self.write_barrier(handle.index() as usize);
        }
        done
    }

    /// Returns `true` if new properties can be added to `handle`.
    pub fn is_extensible(&self, handle: Handle) -> bool {
        match self.get(handle) {
            Some(HeapObject::Object(o)) => !o.frozen && o.extensible,
            _ => false,
        }
    }

    /// Prevents new properties from being added to `handle`.
    pub fn prevent_extensions(&mut self, handle: Handle) {
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            o.extensible = false;
        }
    }

    /// Removes an own configurable property `key` from an ordinary object.
    ///
    /// Returns `true` if the property was absent or successfully removed,
    /// `false` if the property exists and is non-configurable.
    pub fn remove_property(
        &mut self,
        handle: Handle,
        key: &str,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<bool> {
        let Some(k) = shapes.atoms.lookup_key(key) else {
            return Ok(true);
        };
        self.remove_property_key(handle, k, shapes)
    }

    /// Removes an own configurable property by [`PropertyKey`]. See [`Heap::remove_property`].
    pub fn remove_property_key(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<bool> {
        let Some(HeapObject::Object(o)) = self.get(handle) else {
            return Ok(true);
        };
        if let Some(dict) = o.dict.as_ref() {
            let Some((_, desc_opt)) = dict.get(key) else {
                return Ok(true);
            };
            if let Some(desc) = desc_opt
                && !desc.attrs.configurable
            {
                return Ok(false);
            }
            if let Some(HeapObject::Object(o)) = self.get_mut(handle)
                && let Some(dict) = o.dict.as_mut()
            {
                let _ = dict.remove(key);
            }
            self.shrink_accounting(VALUE_BYTES);
            return Ok(true);
        }
        let Some((target_slot, target_attrs)) = shapes.find(o.shape, key) else {
            return Ok(true);
        };
        if !target_attrs.configurable() {
            return Ok(false);
        }
        let obj_idx = handle.index() as usize;
        let inline_row = self
            .inline_slots
            .get(obj_idx)
            .copied()
            .unwrap_or([JsValue::undefined(); INLINE_PROP_SLOTS]);
        let entries: Vec<(PropertyKey, SlotAttrs, JsValue, Option<AccessorPair>)> = shapes
            .keys(o.shape)
            .iter()
            .zip(shapes.attrs(o.shape))
            .enumerate()
            .filter(|(idx, _)| *idx as u32 != target_slot)
            .map(|(idx, (k, a))| {
                let val = read_object_slot_parts(o, &inline_row, idx as u32)
                    .unwrap_or_else(JsValue::undefined);
                let pair = a.is_accessor().then(|| o.accessor_at(idx as u32));
                (*k, *a, val, pair)
            })
            .collect();

        let mut new_shape = ShapeId::ROOT;
        let mut new_slots = Vec::with_capacity(entries.len());
        let mut new_pairs: FxHashMap<u32, AccessorPair> = FxHashMap::default();
        for (k, a, v, pair) in entries {
            let (next, slot, _) = shapes.try_transition_key(new_shape, k, a)?;
            new_shape = next;
            if new_slots.len() <= slot as usize {
                new_slots.resize(slot as usize + 1, JsValue::undefined());
            }
            if let Some(s) = new_slots.get_mut(slot as usize) {
                *s = v;
            }
            if let Some(p) = pair {
                new_pairs.insert(slot, p);
            }
        }
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(obj_idx)
        {
            *fm = FastSlotMeta::default();
        }
        if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(obj_idx)
            && let Some(row) = self.inline_slots.get_mut(obj_idx)
        {
            *row = [JsValue::undefined(); INLINE_PROP_SLOTS];
            o.shape = new_shape;
            o.slot_len = new_slots.len() as u32;
            let inline_count = new_slots.len().min(INLINE_PROP_SLOTS);
            row[..inline_count].copy_from_slice(&new_slots[..inline_count]);
            o.overflow = if new_slots.len() > INLINE_PROP_SLOTS {
                Some(Box::new(new_slots.split_off(INLINE_PROP_SLOTS)))
            } else {
                None
            };
            o.accessors = if new_pairs.is_empty() {
                None
            } else {
                Some(Box::new(new_pairs))
            };
        }
        self.write_barrier(obj_idx);
        self.refresh_fast_meta(handle);
        self.shrink_accounting(VALUE_BYTES);
        Ok(true)
    }

    /// Freezes an ordinary object (`Object.freeze`): forbids new properties and
    /// marks all existing own properties non-configurable (and data properties
    /// non-writable). Private names are unaffected.
    pub fn freeze_object(&mut self, handle: Handle, shapes: &mut ShapeTable) -> EcmaResult<()> {
        self.seal_or_freeze(handle, shapes, true)
    }

    /// Seals an ordinary object (`Object.seal`): forbids new properties and marks all
    /// existing own properties non-configurable. Private names are unaffected.
    pub fn seal_object(&mut self, handle: Handle, shapes: &mut ShapeTable) -> EcmaResult<()> {
        self.seal_or_freeze(handle, shapes, false)
    }

    fn seal_or_freeze(
        &mut self,
        handle: Handle,
        shapes: &mut ShapeTable,
        freeze: bool,
    ) -> EcmaResult<()> {
        let shape = match self.get(handle) {
            Some(HeapObject::Object(o)) => o.dict.is_none().then_some(o.shape),
            _ => return Ok(()),
        };
        let mut new_shape = None;
        if let Some(shape) = shape {
            match shapes.try_reconfigure_with(shape, |k, a| {
                if k.is_private() { a } else { a.sealed(freeze) }
            }) {
                Ok(s) => new_shape = Some(s),
                Err(EcmaError::OutOfMemory) => self.convert_to_dict(handle, shapes),
                Err(e) => return Err(e),
            }
        }
        let idx = handle.index() as usize;
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        if let Some(HeapObject::Object(o)) = self.get_mut(handle) {
            if freeze {
                o.frozen = true;
            }
            o.extensible = false;
            if let Some(dict) = o.dict.as_mut() {
                for (k, _, desc_opt) in &mut dict.entries {
                    if k.is_private() {
                        continue;
                    }
                    let entry = desc_opt.get_or_insert_with(PropertyDescriptor::data_default);
                    entry.attrs.configurable = false;
                    if freeze && matches!(entry.kind, PropertyKind::Data) {
                        entry.attrs.writable = false;
                    }
                }
            } else if let Some(s) = new_shape {
                o.shape = s;
            }
        }
        self.refresh_fast_meta(handle);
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

    /// Adds or replaces a private member on an ordinary object.
    ///
    /// Private names are shape keys ([`PropertyKey::Private`]). `attrs` selects the kind:
    /// [`SlotAttrs::PRIVATE_FIELD`], [`SlotAttrs::PRIVATE_METHOD`] or
    /// [`SlotAttrs::PRIVATE_ACCESSOR`] with `pair`.
    fn put_private(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        attrs: SlotAttrs,
        pair: AccessorPair,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        let stored_val = if attrs.is_accessor() {
            JsValue::undefined()
        } else {
            value
        };
        let (is_dict, shape, slot_count, existing) = match self.get(handle) {
            Some(HeapObject::Object(o)) => match o.dict.as_ref() {
                Some(dict) => (
                    true,
                    o.shape,
                    dict.len(),
                    dict.get_index(key).map(|i| i as u32),
                ),
                None => (
                    false,
                    o.shape,
                    o.slot_len as usize,
                    shapes.lookup_key(o.shape, key),
                ),
            },
            _ => {
                return Err(EcmaError::TypeError(format!(
                    "Cannot initialize private member '{}' on non-object",
                    shapes.key_name(key)
                )));
            }
        };
        let desc = private_dict_desc(attrs, pair);
        if is_dict {
            if existing.is_none() {
                self.grow_accounting(VALUE_BYTES)?;
            }
            if let Some(HeapObject::Object(o)) = self.get_mut(handle)
                && let Some(dict) = o.dict.as_mut()
            {
                dict.insert(key, stored_val, Some(desc));
            }
            self.write_barrier(handle.index() as usize);
            return Ok(());
        }
        if existing.is_none() && slot_count >= self.dict_threshold(handle) {
            self.grow_accounting(VALUE_BYTES)?;
            self.insert_into_dict(handle, key, stored_val, Some(desc), shapes);
            return Ok(());
        }
        let step = match existing {
            Some(slot) => shapes
                .try_reconfigure(shape, slot, attrs)
                .map(|s| (s, slot, false)),
            None => shapes.try_transition_key(shape, key, attrs),
        };
        let (new_shape, slot, added) = match step {
            Ok(res) => res,
            Err(EcmaError::OutOfMemory) => {
                if existing.is_none() {
                    self.grow_accounting(VALUE_BYTES)?;
                }
                self.insert_into_dict(handle, key, stored_val, Some(desc), shapes);
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        if added && slot as usize >= slot_count {
            self.grow_accounting(VALUE_BYTES)?;
        }
        let idx = handle.index() as usize;
        if self.fast_meta_enabled
            && let Some(fm) = self.fast_meta.get_mut(idx)
        {
            *fm = FastSlotMeta::default();
        }
        if let Some(Some(HeapObject::Object(o))) = self.slots.get_mut(idx)
            && let Some(row) = self.inline_slots.get_mut(idx)
        {
            o.shape = new_shape;
            write_object_slot_parts(o, row, slot, stored_val);
            o.put_accessor(slot, attrs.is_accessor().then_some(pair));
        }
        self.write_barrier(idx);
        self.refresh_fast_meta(handle);
        Ok(())
    }

    /// Initializes a private data field slot (`#name`) on an object.
    pub fn init_private(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        self.put_private(
            handle,
            key,
            value,
            SlotAttrs::PRIVATE_FIELD,
            AccessorPair::default(),
            shapes,
        )
    }

    /// Initializes a private method slot (`#name`) on an object.
    pub fn init_private_method(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        self.put_private(
            handle,
            key,
            value,
            SlotAttrs::PRIVATE_METHOD,
            AccessorPair::default(),
            shapes,
        )
    }

    /// Initializes or updates the getter half of a private accessor slot (`#name`).
    pub fn init_private_getter(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        getter: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        let setter = match self.get_private(handle, key, shapes) {
            Some(PrivateEntry::Accessor { set, .. }) => set,
            _ => None,
        };
        let pair = AccessorPair {
            getter: Some(getter),
            setter,
        };
        self.put_private(
            handle,
            key,
            JsValue::undefined(),
            SlotAttrs::PRIVATE_ACCESSOR,
            pair,
            shapes,
        )
    }

    /// Initializes or updates the setter half of a private accessor slot (`#name`).
    pub fn init_private_setter(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        setter: JsValue,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        let getter = match self.get_private(handle, key, shapes) {
            Some(PrivateEntry::Accessor { get, .. }) => get,
            _ => None,
        };
        let pair = AccessorPair {
            getter,
            setter: Some(setter),
        };
        self.put_private(
            handle,
            key,
            JsValue::undefined(),
            SlotAttrs::PRIVATE_ACCESSOR,
            pair,
            shapes,
        )
    }

    /// Returns the shape slot and kind of private member `key` on a shape-mode object.
    ///
    /// Returns `None` for dictionary-mode objects and absent members. Inline caches use it.
    #[inline]
    pub fn private_slot(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<(ShapeId, u32, SlotAttrs)> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        if o.dict.is_some() {
            return None;
        }
        let (slot, attrs) = shapes.find(o.shape, key)?;
        Some((o.shape, slot, attrs))
    }

    /// Reads a private member entry (`#name`) from an object.
    pub fn get_private(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<PrivateEntry> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        if let Some(dict) = o.dict.as_ref() {
            let (val, desc) = dict.get(key)?;
            return Some(private_entry_from_dict(val, desc));
        }
        let (slot, attrs) = shapes.find(o.shape, key)?;
        if attrs.is_accessor() {
            let pair = o.accessor_at(slot);
            return Some(PrivateEntry::Accessor {
                get: pair.getter,
                set: pair.setter,
            });
        }
        let val = self
            .inline_slots
            .get(handle.index() as usize)
            .and_then(|row| read_object_slot_parts(o, row, slot))
            .unwrap_or_else(JsValue::undefined);
        if attrs.writable() {
            Some(PrivateEntry::Field(val))
        } else {
            Some(PrivateEntry::Method(val))
        }
    }

    /// Writes an existing private field slot (`#name`) on an object.
    /// Returns `false` if the slot is absent or not a [`PrivateEntry::Field`].
    ///
    /// Private fields stay writable on frozen objects.
    pub fn set_private(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        shapes: &ShapeTable,
    ) -> bool {
        let slot = match self.get(handle) {
            Some(HeapObject::Object(o)) => {
                if o.dict.is_some() {
                    None
                } else {
                    match shapes.find(o.shape, key) {
                        Some((slot, attrs)) if attrs.is_writable_data() => Some(slot),
                        _ => return false,
                    }
                }
            }
            _ => return false,
        };
        if let Some(slot) = slot {
            return self.set_object_slot_in_place(handle, slot, value);
        }
        let Some(HeapObject::Object(o)) = self.get_mut(handle) else {
            return false;
        };
        let Some(dict) = o.dict.as_mut() else {
            return false;
        };
        let wrote = match dict.get_index(key).and_then(|i| dict.entries.get_mut(i)) {
            Some(entry)
                if matches!(
                    entry.2,
                    Some(PropertyDescriptor {
                        kind: PropertyKind::Data,
                        attrs: PropertyAttributes { writable: true, .. },
                    })
                ) =>
            {
                entry.1 = value;
                true
            }
            _ => false,
        };
        if wrote {
            self.write_barrier(handle.index() as usize);
        }
        wrote
    }

    /// Returns `true` if `handle` owns a private member named `key`.
    pub fn has_private(&self, handle: Handle, key: PropertyKey, shapes: &ShapeTable) -> bool {
        let Some(HeapObject::Object(o)) = self.get(handle) else {
            return false;
        };
        match o.dict.as_ref() {
            Some(dict) => dict.get_index(key).is_some(),
            None => shapes.lookup_key(o.shape, key).is_some(),
        }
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
    ///
    /// Accessor properties read as `undefined`.
    pub fn get_own_property(
        &self,
        handle: Handle,
        key: &str,
        shapes: &ShapeTable,
    ) -> Option<JsValue> {
        self.get_own_property_key(handle, shapes.atoms.lookup_key(key)?, shapes)
    }

    /// Gets an own property by [`PropertyKey`]. See [`Heap::get_own_property`].
    pub fn get_own_property_key(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<JsValue> {
        let HeapObject::Object(o) = self.get(handle)? else {
            return None;
        };
        if let Some(dict) = o.dict.as_ref() {
            return dict.get_value(key);
        }
        let slot = shapes.lookup_key(o.shape, key)?;
        let row = self.inline_slots.get(handle.index() as usize)?;
        read_object_slot_parts(o, row, slot)
    }

    /// Runs tracing mark-sweep collection starting from `roots`.
    ///
    /// Returns the number of heap bytes reclaimed.
    pub fn collect_garbage(&mut self, roots: &[JsValue]) -> usize {
        self.collect_garbage_with_finalizers(roots, &FxHashMap::default())
            .0
    }

    /// Runs tracing mark-sweep collection, clears dead weak references, and returns
    /// `(reclaimed_bytes, pending_finalizer_jobs)` where each job is `(callback, held_value)`.
    pub(crate) fn collect_garbage_with_finalizers(
        &mut self,
        roots: &[JsValue],
        array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
    ) -> (usize, Vec<(JsValue, JsValue)>) {
        let empty_props = FxHashMap::default();
        let empty_protos = FxHashMap::default();
        let empty_async = FxHashMap::default();
        let mut live_continuations = FxHashSet::default();
        let empty_natives = NativeGcTables {
            natives: &[],
            native_props: &empty_props,
            native_protos: &empty_protos,
            async_continuations: &empty_async,
            regexp_match_slots: &[],
        };
        self.collect_garbage_with_proto_roots(
            roots,
            array_props,
            &empty_natives,
            &mut live_continuations,
            |_, _, _, _| {},
        )
    }

    /// Runs tracing mark-sweep collection with an optional post-mark hook that inspects
    /// marked heap slots to enqueue dependent cache roots (e.g. live-proto string and
    /// template caches) before weak-reference clearing and sweeping.
    pub(crate) fn collect_garbage_with_proto_roots<F>(
        &mut self,
        roots: &[JsValue],
        array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
        native_tables: &NativeGcTables<'_>,
        live_continuations: &mut FxHashSet<u64>,
        extra_roots_from_marked: F,
    ) -> (usize, Vec<(JsValue, JsValue)>)
    where
        F: FnOnce(&[Option<HeapObject>], &[bool], &mut Vec<Handle>, &FxHashSet<u64>),
    {
        self.marks.fill(false);
        let mut worklist = Vec::new();
        let mut weak_maps = Vec::new();
        let mut weak_sets = Vec::new();
        let mut weak_refs = Vec::new();
        let mut finalizers = Vec::new();
        let mut pending_ephemerons: FxHashMap<u32, Vec<Handle>> = FxHashMap::default();

        for root in roots {
            if let Some(handle) = root.as_handle() {
                worklist.push(handle);
            }
        }

        self.drain_mark_worklist(
            &mut worklist,
            &mut weak_maps,
            &mut weak_sets,
            &mut weak_refs,
            &mut finalizers,
            &mut pending_ephemerons,
            array_props,
            native_tables,
            live_continuations,
        );

        // Ephemeron fixed-point: scan each discovered WeakMap once and register
        // unmarked-key entries in `pending_ephemerons` so marking a key wakes its
        // dependent values immediately in O(N) total time.
        let mut processed_wms = 0usize;
        while processed_wms < weak_maps.len() || !worklist.is_empty() {
            while let Some(&wm_h) = weak_maps.get(processed_wms) {
                processed_wms += 1;
                let idx = wm_h.index() as usize;
                if let Some(Some(HeapObject::WeakMap(wm))) = self.slots.get(idx) {
                    for (&key_h, &val) in &wm.entries {
                        let Some(val_h) = val.as_handle() else {
                            continue;
                        };
                        if self
                            .marks
                            .get(val_h.index() as usize)
                            .copied()
                            .unwrap_or(true)
                        {
                            continue;
                        }
                        if self
                            .marks
                            .get(key_h.index() as usize)
                            .copied()
                            .unwrap_or(false)
                        {
                            worklist.push(val_h);
                        } else {
                            pending_ephemerons
                                .entry(key_h.index())
                                .or_default()
                                .push(val_h);
                        }
                    }
                }
            }
            if !worklist.is_empty() {
                self.drain_mark_worklist(
                    &mut worklist,
                    &mut weak_maps,
                    &mut weak_sets,
                    &mut weak_refs,
                    &mut finalizers,
                    &mut pending_ephemerons,
                    array_props,
                    native_tables,
                    live_continuations,
                );
            }
        }

        extra_roots_from_marked(&self.slots, &self.marks, &mut worklist, live_continuations);
        if !worklist.is_empty() {
            self.drain_mark_worklist(
                &mut worklist,
                &mut weak_maps,
                &mut weak_sets,
                &mut weak_refs,
                &mut finalizers,
                &mut pending_ephemerons,
                array_props,
                native_tables,
                live_continuations,
            );
        }

        // Clear dead weak entries and collect finalization jobs before sweeping.
        let mut pending_finalizations = Vec::new();
        for wr_h in weak_refs {
            let target_dead = match self
                .slots
                .get(wr_h.index() as usize)
                .and_then(Option::as_ref)
            {
                Some(HeapObject::WeakRef(wr)) => wr
                    .target
                    .is_some_and(|t| !self.marks.get(t.index() as usize).copied().unwrap_or(false)),
                _ => false,
            };
            if target_dead
                && let Some(Some(HeapObject::WeakRef(wr))) =
                    self.slots.get_mut(wr_h.index() as usize)
            {
                wr.target = None;
            }
        }
        let mut weak_reclaimed = 0usize;
        for wm_h in weak_maps {
            if let Some(Some(HeapObject::WeakMap(wm))) = self.slots.get_mut(wm_h.index() as usize) {
                let before_len = wm.entries.len();
                let marks = &self.marks;
                wm.entries
                    .retain(|k, _| marks.get(k.index() as usize).copied().unwrap_or(false));
                weak_reclaimed = weak_reclaimed.saturating_add(
                    before_len.saturating_sub(wm.entries.len()) * WEAK_MAP_ENTRY_BYTES,
                );
            }
        }
        for ws_h in weak_sets {
            if let Some(Some(HeapObject::WeakSet(ws))) = self.slots.get_mut(ws_h.index() as usize) {
                let before_len = ws.entries.len();
                let marks = &self.marks;
                ws.entries
                    .retain(|k| marks.get(k.index() as usize).copied().unwrap_or(false));
                weak_reclaimed = weak_reclaimed.saturating_add(
                    before_len.saturating_sub(ws.entries.len()) * WEAK_SET_ENTRY_BYTES,
                );
            }
        }
        for fr_h in finalizers {
            if let Some(Some(HeapObject::FinalizationRegistry(fr))) =
                self.slots.get_mut(fr_h.index() as usize)
            {
                let before_len = fr.entries.len();
                let callback = fr.callback;
                let marks = &self.marks;
                let mut alive = Vec::with_capacity(fr.entries.len());
                for entry in fr.entries.drain(..) {
                    if marks
                        .get(entry.target.index() as usize)
                        .copied()
                        .unwrap_or(false)
                    {
                        alive.push(entry);
                    } else {
                        pending_finalizations.push((callback, entry.held_value));
                    }
                }
                fr.entries = alive;
                weak_reclaimed =
                    weak_reclaimed.saturating_add(before_len.saturating_sub(fr.entries.len()) * 24);
            }
        }
        if weak_reclaimed > 0 {
            self.shrink_accounting(weak_reclaimed);
        }

        let before = self.live_bytes;
        let mut reclaimed = 0usize;

        let mut has_weak_or_fin = false;
        for idx in 0..self.slots.len() {
            let is_marked = self.marks.get(idx).copied().unwrap_or(false);
            if is_marked {
                if let Some(m) = self.marks.get_mut(idx) {
                    *m = false;
                }
                if let Some(g) = self.slot_gen.get_mut(idx) {
                    *g = GEN_OLD;
                }
                if matches!(
                    self.slots.get(idx).and_then(Option::as_ref),
                    Some(
                        HeapObject::WeakMap(_)
                            | HeapObject::WeakSet(_)
                            | HeapObject::WeakRef(_)
                            | HeapObject::FinalizationRegistry(_)
                    )
                ) {
                    has_weak_or_fin = true;
                }
            } else if let Some(obj) = self.slots.get_mut(idx).and_then(Option::take) {
                if let Some(islot) = self.inline_slots.get_mut(idx) {
                    *islot = [JsValue::undefined(); INLINE_PROP_SLOTS];
                }
                if self.fast_meta_enabled
                    && let Some(fm) = self.fast_meta.get_mut(idx)
                {
                    *fm = FastSlotMeta::default();
                }
                if !self.embedder_slots.is_empty()
                    && let Some(eslot) = self.embedder_slots.get_mut(idx)
                {
                    *eslot = 0;
                }
                if let Some(g) = self.slot_gen.get_mut(idx) {
                    *g = GEN_YOUNG;
                }
                reclaimed = reclaimed.saturating_add(obj.byte_size());
                if self.free_array_vecs.len() < 64
                    && let HeapObject::Array(mut elements) = obj
                    && elements.capacity() >= 2
                    && elements.capacity() <= 16
                {
                    elements.clear();
                    self.free_array_vecs.push(elements);
                }
                if let Ok(i) = u32::try_from(idx) {
                    if !self.native_fn_roots.is_empty() {
                        self.native_fn_roots.remove(&i);
                    }
                    if !self.sab_max_byte_lengths.is_empty() {
                        self.sab_max_byte_lengths.remove(&i);
                    }
                    self.free_list.push(i);
                }
            }
        }

        self.has_weak_or_finalizer = has_weak_or_fin;
        self.young_slots.clear();
        self.young_bytes = 0;
        self.remembered_set.clear();
        self.live_bytes = before.saturating_sub(reclaimed);
        self.next_full_trigger =
            Self::trigger_after_full_gc(self.live_bytes, reclaimed, before, self.max_heap_bytes);
        self.gc_runs = self.gc_runs.saturating_add(1);
        (reclaimed, pending_finalizations)
    }

    /// Runs a young-generation minor collection starting from `roots`
    /// and `remembered_set`. Survivors are promoted to `GEN_OLD` and dead young slots reclaimed.
    ///
    /// Returns the number of heap bytes reclaimed.
    pub(crate) fn collect_minor_garbage(
        &mut self,
        roots: &[JsValue],
        array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
        natives: &[crate::vm::NativeCallable],
        regexp_match_slots: &[Option<crate::vm::RegExpMatchMeta>],
    ) -> usize {
        if !self.can_minor_collect() {
            return 0;
        }
        let mut worklist: Vec<usize> = Vec::new();
        let mut trace_buf: Vec<Handle> = Vec::new();

        // Seed from explicit VM roots (young only).
        for root in roots {
            if let Some(h) = root.as_handle() {
                let i = h.index() as usize;
                if self.slot_gen.get(i) == Some(&GEN_YOUNG)
                    && let Some(m) = self.marks.get_mut(i)
                    && !*m
                {
                    *m = true;
                    worklist.push(i);
                }
            }
        }

        // Seed from every old slot in the remembered set.
        for &old_idx_u32 in &self.remembered_set {
            let old_idx = old_idx_u32 as usize;
            if let Some(obj) = self.slots.get(old_idx).and_then(Option::as_ref) {
                let inline_row = self.inline_slots.get(old_idx);
                trace_buf.clear();
                Self::trace_object(obj, inline_row, &mut trace_buf);
                if !self.native_fn_roots.is_empty()
                    && let Some(roots) = self.native_fn_roots.get(&old_idx_u32)
                {
                    for v in roots {
                        if let Some(h) = v.as_handle() {
                            trace_buf.push(h);
                        }
                    }
                }
                if !array_props.is_empty()
                    && Self::supports_array_props(obj)
                    && let Some(&crate::vm::ArrayPropBag::Obj(bag)) =
                        array_props.get(&Handle::new(obj.kind(), old_idx_u32))
                {
                    trace_buf.push(bag);
                }
                if matches!(obj, HeapObject::Array(_))
                    && let Some(m) = regexp_match_slots.get(old_idx).copied().flatten()
                {
                    if let Some(h) = m.input.as_handle() {
                        trace_buf.push(h);
                    }
                    if let Some(h) = m.groups.as_handle() {
                        trace_buf.push(h);
                    }
                }
                for h in trace_buf.drain(..) {
                    let i = h.index() as usize;
                    if self.slot_gen.get(i) == Some(&GEN_YOUNG)
                        && let Some(m) = self.marks.get_mut(i)
                        && !*m
                    {
                        *m = true;
                        worklist.push(i);
                    }
                }
            }
        }

        // Drain young-only mark worklist.
        while let Some(idx) = worklist.pop() {
            if let Some(obj) = self.slots.get(idx).and_then(Option::as_ref) {
                let inline_row = self.inline_slots.get(idx);
                trace_buf.clear();
                Self::trace_object(obj, inline_row, &mut trace_buf);
                if let HeapObject::NativeFn(id) = obj {
                    if !self.native_fn_roots.is_empty()
                        && let Some(roots) = self.native_fn_roots.get(&(idx as u32))
                    {
                        for v in roots {
                            if let Some(h) = v.as_handle() {
                                trace_buf.push(h);
                            }
                        }
                    }
                    match natives.get(id.0 as usize) {
                        Some(crate::vm::NativeCallable::Bound {
                            target,
                            this_arg,
                            bound_args,
                        }) => {
                            if let Some(h) = target.as_handle() {
                                trace_buf.push(h);
                            }
                            if let Some(h) = this_arg.as_handle() {
                                trace_buf.push(h);
                            }
                            for v in bound_args {
                                if let Some(h) = v.as_handle() {
                                    trace_buf.push(h);
                                }
                            }
                        }
                        Some(
                            crate::vm::NativeCallable::PromiseResolve { promise, .. }
                            | crate::vm::NativeCallable::PromiseReject { promise, .. },
                        ) => {
                            trace_buf.push(*promise);
                        }
                        Some(crate::vm::NativeCallable::PromiseAllFulfill {
                            cap_promise,
                            results_arr,
                            ..
                        }) => {
                            trace_buf.push(*cap_promise);
                            trace_buf.push(*results_arr);
                        }
                        Some(crate::vm::NativeCallable::PromiseAllReject { cap_promise }) => {
                            trace_buf.push(*cap_promise);
                        }
                        _ => {}
                    }
                }
                if !array_props.is_empty()
                    && Self::supports_array_props(obj)
                    && let Some(&crate::vm::ArrayPropBag::Obj(bag)) =
                        array_props.get(&Handle::new(obj.kind(), idx as u32))
                {
                    trace_buf.push(bag);
                }
                if matches!(obj, HeapObject::Array(_))
                    && let Some(m) = regexp_match_slots.get(idx).copied().flatten()
                {
                    if let Some(h) = m.input.as_handle() {
                        trace_buf.push(h);
                    }
                    if let Some(h) = m.groups.as_handle() {
                        trace_buf.push(h);
                    }
                }
                for h in trace_buf.drain(..) {
                    let i = h.index() as usize;
                    if self.slot_gen.get(i) == Some(&GEN_YOUNG)
                        && let Some(m) = self.marks.get_mut(i)
                        && !*m
                    {
                        *m = true;
                        worklist.push(i);
                    }
                }
            }
        }

        // Sweep only young slots; reuse the `young_slots` allocation.
        let mut young_slots = std::mem::take(&mut self.young_slots);
        let mut reclaimed = 0usize;
        for idx_u32 in young_slots.drain(..) {
            let idx = idx_u32 as usize;
            if self.slot_gen.get(idx) != Some(&GEN_YOUNG) {
                continue;
            }
            let is_marked = self.marks.get(idx).copied().unwrap_or(false);
            if is_marked {
                if let Some(m) = self.marks.get_mut(idx) {
                    *m = false;
                }
                if let Some(g) = self.slot_gen.get_mut(idx) {
                    *g = GEN_OLD;
                }
            } else if let Some(obj) = self.slots.get_mut(idx).and_then(Option::take) {
                if let Some(islot) = self.inline_slots.get_mut(idx) {
                    *islot = [JsValue::undefined(); INLINE_PROP_SLOTS];
                }
                if !self.embedder_slots.is_empty()
                    && let Some(eslot) = self.embedder_slots.get_mut(idx)
                {
                    *eslot = 0;
                }
                if self.fast_meta_enabled
                    && let Some(fm) = self.fast_meta.get_mut(idx)
                {
                    *fm = FastSlotMeta::default();
                }
                reclaimed = reclaimed.saturating_add(obj.byte_size());
                if self.free_array_vecs.len() < 64
                    && let HeapObject::Array(mut elements) = obj
                    && elements.capacity() >= 2
                    && elements.capacity() <= 16
                {
                    elements.clear();
                    self.free_array_vecs.push(elements);
                }
                if !self.native_fn_roots.is_empty() {
                    self.native_fn_roots.remove(&idx_u32);
                }
                if !self.sab_max_byte_lengths.is_empty() {
                    self.sab_max_byte_lengths.remove(&idx_u32);
                }
                self.free_list.push(idx_u32);
            }
        }
        self.young_slots = young_slots;
        self.young_bytes = 0;

        // Clear remembered-set entries back to GEN_OLD.
        for r in self.remembered_set.drain(..) {
            if let Some(g) = self.slot_gen.get_mut(r as usize)
                && *g == GEN_REMEMBERED
            {
                *g = GEN_OLD;
            }
        }

        self.live_bytes = self.live_bytes.saturating_sub(reclaimed);
        self.minor_gc_runs = self.minor_gc_runs.saturating_add(1);
        self.gc_runs = self.gc_runs.saturating_add(1);
        reclaimed
    }

    #[allow(clippy::too_many_arguments)]
    fn drain_mark_worklist(
        &mut self,
        worklist: &mut Vec<Handle>,
        weak_maps: &mut Vec<Handle>,
        weak_sets: &mut Vec<Handle>,
        weak_refs: &mut Vec<Handle>,
        finalizers: &mut Vec<Handle>,
        pending_ephemerons: &mut FxHashMap<u32, Vec<Handle>>,
        array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
        native_tables: &NativeGcTables<'_>,
        live_continuations: &mut FxHashSet<u64>,
    ) {
        while let Some(handle) = worklist.pop() {
            let idx = handle.index() as usize;
            let Some(mark) = self.marks.get_mut(idx) else {
                continue;
            };
            if *mark {
                continue;
            }
            *mark = true;
            if !pending_ephemerons.is_empty()
                && let Some(vals) = pending_ephemerons.remove(&handle.index())
            {
                for val_h in vals {
                    if !self
                        .marks
                        .get(val_h.index() as usize)
                        .copied()
                        .unwrap_or(true)
                    {
                        worklist.push(val_h);
                    }
                }
            }
            if let Some(obj) = self.slots.get(idx).and_then(Option::as_ref) {
                let inline_row = self.inline_slots.get(idx);
                match obj {
                    HeapObject::WeakMap(_) => weak_maps.push(handle),
                    HeapObject::WeakSet(_) => weak_sets.push(handle),
                    HeapObject::WeakRef(_) => weak_refs.push(handle),
                    HeapObject::FinalizationRegistry(_) => {
                        finalizers.push(handle);
                        Self::trace_object(obj, inline_row, worklist);
                    }
                    HeapObject::NativeFn(id) => {
                        if !self.native_fn_roots.is_empty()
                            && let Some(roots) = self.native_fn_roots.get(&(idx as u32))
                        {
                            for v in roots {
                                if let Some(h) = v.as_handle() {
                                    worklist.push(h);
                                }
                            }
                        }
                        match native_tables.natives.get(id.0 as usize) {
                            Some(
                                crate::vm::NativeCallable::HostCtor { prototype, .. }
                                | crate::vm::NativeCallable::BuiltinCtor { prototype, .. },
                            ) => {
                                worklist.push(*prototype);
                            }
                            Some(crate::vm::NativeCallable::Bound {
                                target,
                                this_arg,
                                bound_args,
                            }) => {
                                if let Some(h) = target.as_handle() {
                                    worklist.push(h);
                                }
                                if let Some(h) = this_arg.as_handle() {
                                    worklist.push(h);
                                }
                                for v in bound_args {
                                    if let Some(h) = v.as_handle() {
                                        worklist.push(h);
                                    }
                                }
                            }
                            Some(
                                crate::vm::NativeCallable::PromiseResolve { promise, .. }
                                | crate::vm::NativeCallable::PromiseReject { promise, .. },
                            ) => {
                                worklist.push(*promise);
                            }
                            Some(crate::vm::NativeCallable::PromiseAllFulfill {
                                cap_promise,
                                results_arr,
                                ..
                            }) => {
                                worklist.push(*cap_promise);
                                worklist.push(*results_arr);
                            }
                            Some(crate::vm::NativeCallable::PromiseAllReject { cap_promise }) => {
                                worklist.push(*cap_promise);
                            }
                            _ => {}
                        }
                        if let Some(&bag) = native_tables.native_props.get(&id.0) {
                            worklist.push(bag);
                        }
                        if let Some(&proto) = native_tables.native_protos.get(&id.0) {
                            worklist.push(proto);
                        }
                    }
                    HeapObject::Array(_) | HeapObject::Promise(_) => {
                        if matches!(obj, HeapObject::Array(_))
                            && let Some(m) =
                                native_tables.regexp_match_slots.get(idx).copied().flatten()
                        {
                            if let Some(h) = m.input.as_handle() {
                                worklist.push(h);
                            }
                            if let Some(h) = m.groups.as_handle() {
                                worklist.push(h);
                            }
                        }
                        if let HeapObject::Promise(p) = obj {
                            for r in &p.reactions {
                                if let PromiseReaction::Await { continuation_id } = r
                                    && live_continuations.insert(*continuation_id)
                                    && let Some(cont) =
                                        native_tables.async_continuations.get(continuation_id)
                                {
                                    worklist.push(cont.result_promise);
                                    if let Some(gen_h) = cont.generator {
                                        worklist.push(gen_h);
                                    }
                                    let extras = cont.frame.extras_or_default();
                                    for v in
                                        cont.regs.iter().chain(extras.with_stack.iter()).chain([
                                            &cont.frame.frame.this_val,
                                            &cont.frame.frame.callee,
                                            &extras.new_target,
                                        ])
                                    {
                                        if let Some(h) = v.as_handle() {
                                            worklist.push(h);
                                        }
                                    }
                                    for (_, _, exc) in &extras.pending_throws {
                                        if let Some(h) = exc.and_then(JsValue::as_handle) {
                                            worklist.push(h);
                                        }
                                    }
                                    if let Some(ctx) = cont.frame.frame.context() {
                                        worklist.push(ctx);
                                    }
                                    for h in &extras.try_stack {
                                        if let Some(ctx) = h.context {
                                            worklist.push(ctx);
                                        }
                                    }
                                }
                            }
                        }
                        Self::trace_object(obj, inline_row, worklist);
                    }
                    _ => {
                        Self::trace_object(obj, inline_row, worklist);
                    }
                }
                if !array_props.is_empty()
                    && Self::supports_array_props(obj)
                    && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = array_props.get(&handle)
                {
                    worklist.push(bag);
                }
            }
        }
    }

    #[inline]
    fn supports_array_props(obj: &HeapObject) -> bool {
        matches!(
            obj,
            HeapObject::Array(_)
                | HeapObject::Promise(_)
                | HeapObject::RegExp(_)
                | HeapObject::TypedArray(_)
                | HeapObject::Map(_)
                | HeapObject::Set(_)
                | HeapObject::WeakMap(_)
                | HeapObject::WeakSet(_)
                | HeapObject::ArrayBuffer(_)
                | HeapObject::SharedArrayBuffer(_)
                | HeapObject::DataView(_)
                | HeapObject::WeakRef(_)
                | HeapObject::FinalizationRegistry(_)
        )
    }

    fn trace_object(
        obj: &HeapObject,
        inline_row: Option<&[JsValue; INLINE_PROP_SLOTS]>,
        worklist: &mut Vec<Handle>,
    ) {
        match obj {
            HeapObject::String(JsString::Cons { left, right, .. }) => {
                worklist.push(*left);
                worklist.push(*right);
            }
            HeapObject::String(
                JsString::Inline { .. }
                | JsString::Flat { .. }
                | JsString::Shared { .. }
                | JsString::Sliced { .. },
            )
            | HeapObject::NativeFn(_)
            | HeapObject::Symbol(_)
            | HeapObject::ArrayBuffer(_)
            | HeapObject::SharedArrayBuffer(_)
            | HeapObject::BigInt(_)
            | HeapObject::RegExp(_)
            | HeapObject::WeakMap(_)
            | HeapObject::WeakSet(_)
            | HeapObject::WeakRef(_) => {}
            HeapObject::TypedArray(ta) => {
                worklist.push(ta.buffer);
            }
            HeapObject::DataView(dv) => {
                worklist.push(dv.buffer);
            }
            HeapObject::Proxy(px) => {
                if let Some(h) = px.target.as_handle() {
                    worklist.push(h);
                }
                if let Some(h) = px.handler.as_handle() {
                    worklist.push(h);
                }
            }
            HeapObject::FinalizationRegistry(fr) => {
                if let Some(h) = fr.callback.as_handle() {
                    worklist.push(h);
                }
                for entry in &fr.entries {
                    if let Some(h) = entry.held_value.as_handle() {
                        worklist.push(h);
                    }
                }
            }
            HeapObject::Iterator(it) => {
                match &it.source {
                    IteratorSource::Wrapped(v) => {
                        if let Some(h) = v.as_handle() {
                            worklist.push(h);
                        }
                    }
                    IteratorSource::Array { array, .. }
                    | IteratorSource::TypedArray { array, .. } => worklist.push(*array),
                    IteratorSource::ArrayLike {
                        target, exhausted, ..
                    } => {
                        if !*exhausted && let Some(h) = target.as_handle() {
                            worklist.push(h);
                        }
                    }
                    IteratorSource::String { .. } => {}
                    IteratorSource::Map { map, .. } => worklist.push(*map),
                    IteratorSource::Set { set, .. } => worklist.push(*set),
                    IteratorSource::MapOp {
                        source, callback, ..
                    }
                    | IteratorSource::FilterOp {
                        source, callback, ..
                    } => {
                        worklist.push(*source);
                        if let Some(h) = callback.as_handle() {
                            worklist.push(h);
                        }
                    }
                    IteratorSource::TakeOp { source, .. }
                    | IteratorSource::DropOp { source, .. } => worklist.push(*source),
                    IteratorSource::FlatMapOp {
                        source,
                        callback,
                        inner,
                        ..
                    } => {
                        worklist.push(*source);
                        if let Some(h) = callback.as_handle() {
                            worklist.push(h);
                        }
                        if let Some(v) = inner
                            && let Some(h) = v.as_handle()
                        {
                            worklist.push(h);
                        }
                    }
                }
            }
            HeapObject::Object(o) => {
                if let Some(proto) = o.proto {
                    worklist.push(proto);
                }
                let inline_count = (o.slot_len as usize).min(INLINE_PROP_SLOTS);
                if let Some(row) = inline_row {
                    for val in &row[..inline_count] {
                        if let Some(h) = val.as_handle() {
                            worklist.push(h);
                        }
                    }
                }
                if let Some(ov) = &o.overflow {
                    for val in ov.iter() {
                        if let Some(h) = val.as_handle() {
                            worklist.push(h);
                        }
                    }
                }
                if let Some(pairs) = &o.accessors {
                    for pair in pairs.values() {
                        if let Some(g) = pair.getter
                            && let Some(h) = g.as_handle()
                        {
                            worklist.push(h);
                        }
                        if let Some(s) = pair.setter
                            && let Some(h) = s.as_handle()
                        {
                            worklist.push(h);
                        }
                    }
                }
                if let Some(dict) = &o.dict {
                    for (_, val, desc_opt) in &dict.entries {
                        if let Some(h) = val.as_handle() {
                            worklist.push(h);
                        }
                        if let Some(desc) = desc_opt
                            && let PropertyKind::Accessor { getter, setter } = desc.kind
                        {
                            if let Some(g) = getter
                                && let Some(h) = g.as_handle()
                            {
                                worklist.push(h);
                            }
                            if let Some(s) = setter
                                && let Some(h) = s.as_handle()
                            {
                                worklist.push(h);
                            }
                        }
                    }
                }
                if let Some(host_data) = &o.host_data {
                    host_data.trace(&mut |val| {
                        if let Some(h) = val.as_handle() {
                            worklist.push(h);
                        }
                    });
                }
            }
            HeapObject::Array(elements) => {
                for val in elements {
                    if let Some(h) = val.as_handle() {
                        worklist.push(h);
                    }
                }
            }
            HeapObject::Function(f) => {
                if let Some(proto) = f.prototype {
                    worklist.push(proto);
                }
                if let Some(props) = f.props {
                    worklist.push(props);
                }
                if let Some(sup) = f.super_ctor {
                    worklist.push(sup);
                }
                if let Some(proto) = f.proto {
                    worklist.push(proto);
                }
                if let Some(this_val) = f.bound_this
                    && let Some(h) = this_val.as_handle()
                {
                    worklist.push(h);
                }
                if let Some(nt_val) = f.bound_new_target
                    && let Some(h) = nt_val.as_handle()
                {
                    worklist.push(h);
                }
                if let Some(ws) = f.captured_with_stack.as_deref() {
                    for wv in ws {
                        if let Some(h) = wv.as_handle() {
                            worklist.push(h);
                        }
                    }
                }
                if let Some(ctx) = f.context {
                    worklist.push(ctx);
                }
            }
            HeapObject::Context(c) => {
                if let Some(parent) = c.parent {
                    worklist.push(parent);
                }
                for v in c.slots.iter() {
                    if let Some(h) = v.as_handle() {
                        worklist.push(h);
                    }
                }
            }
            HeapObject::Promise(p) => {
                match p.state {
                    PromiseState::Pending => {}
                    PromiseState::Fulfilled(v) | PromiseState::Rejected(v) => {
                        if let Some(h) = v.as_handle() {
                            worklist.push(h);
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
                        worklist.push(*result_promise);
                        if let Some(v) = on_fulfilled
                            && let Some(h) = v.as_handle()
                        {
                            worklist.push(h);
                        }
                        if let Some(v) = on_rejected
                            && let Some(h) = v.as_handle()
                        {
                            worklist.push(h);
                        }
                    }
                }
            }
            HeapObject::Generator(g) => {
                for val in &g.regs {
                    if let Some(h) = val.as_handle() {
                        worklist.push(h);
                    }
                }
                for (_, _, exc) in &g.pending_throws {
                    if let Some(h) = exc.and_then(JsValue::as_handle) {
                        worklist.push(h);
                    }
                }
                if let Some(h) = g.this_val.as_handle() {
                    worklist.push(h);
                }
                if let Some(ctx) = g.context {
                    worklist.push(ctx);
                }
                for (_, _, _, ctx) in &g.try_stack {
                    if let Some(ctx) = ctx {
                        worklist.push(*ctx);
                    }
                }
            }
            HeapObject::Map(m) => {
                for (k, v) in m.entries.iter() {
                    if let Some(h) = k.as_handle() {
                        worklist.push(h);
                    }
                    if let Some(h) = v.as_handle() {
                        worklist.push(h);
                    }
                }
            }
            HeapObject::Set(s) => {
                for v in s.entries.iter() {
                    if let Some(h) = v.as_handle() {
                        worklist.push(h);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn fast_slot_meta_lifecycle_and_invalidation() {
        let mut heap = Heap::default();
        heap.enable_fast_meta();
        let mut shapes = ShapeTable::new();

        // Plain object starts fast with ROOT shape and len 0.
        let obj = heap.alloc_object(None).expect("alloc_object");
        let meta = heap.fast_meta[obj.index() as usize];
        assert_eq!(meta.shape_or_tag, ShapeId::ROOT.0);
        assert_eq!(meta.len, 0);

        // set_property updates shape, len, and keeps fast_meta valid.
        let _ = heap
            .set_property(obj, "x", JsValue::from_int(7), &mut shapes)
            .expect("set_property");
        let meta = heap.fast_meta[obj.index() as usize];
        assert_ne!(meta.shape_or_tag, FAST_META_SLOW);
        assert_ne!(meta.shape_or_tag, FAST_META_ARRAY);
        assert_eq!(meta.len, 1);
        assert!(!meta.data_ptr.is_null());

        // get_mut defensively invalidates fast_meta to FAST_META_SLOW.
        let _ = heap.get_mut(obj).expect("get_mut");
        assert_eq!(
            heap.fast_meta[obj.index() as usize].shape_or_tag,
            FAST_META_SLOW
        );
        assert!(heap.fast_meta[obj.index() as usize].data_ptr.is_null());

        // refresh_fast_meta restores the descriptor.
        heap.refresh_fast_meta(obj);
        let meta = heap.fast_meta[obj.index() as usize];
        assert_ne!(meta.shape_or_tag, FAST_META_SLOW);
        assert_eq!(meta.len, 1);

        // Array gets FAST_META_ARRAY tag and element count.
        let arr = heap
            .alloc_array(vec![JsValue::from_int(1), JsValue::from_int(2)])
            .expect("alloc_array");
        let meta = heap.fast_meta[arr.index() as usize];
        assert_eq!(meta.shape_or_tag, FAST_META_ARRAY);
        assert_eq!(meta.len, 2);
        assert!(!meta.data_ptr.is_null());

        // Non-writable data descriptor sets FAST_META_READONLY_BIT (readable by GetPropIc, blocked for SetPropIc).
        let desc_obj = heap.alloc_object(None).expect("alloc_object desc");
        let mut non_writable = PropertyDescriptor::data_default();
        non_writable.attrs.writable = false;
        let _ = heap
            .define_property(
                desc_obj,
                "k",
                JsValue::from_int(1),
                non_writable,
                &mut shapes,
            )
            .expect("define_property");
        let desc_shape = match heap.get(desc_obj) {
            Some(HeapObject::Object(o)) => o.shape.0,
            other => {
                assert!(
                    matches!(other, Some(HeapObject::Object(_))),
                    "expected Object"
                );
                return;
            }
        };
        assert_eq!(
            heap.fast_meta[desc_obj.index() as usize].shape_or_tag,
            desc_shape | FAST_META_READONLY_BIT
        );

        // Dict-mode object is slow-path.
        let dict_obj = heap.alloc_object(None).expect("alloc_object dict");
        if let Some(HeapObject::Object(o)) = heap.get_mut(dict_obj) {
            o.dict = Some(Box::new(DictProperties::default()));
        }
        heap.refresh_fast_meta(dict_obj);
        assert_eq!(
            heap.fast_meta[dict_obj.index() as usize].shape_or_tag,
            FAST_META_SLOW
        );

        // Frozen object sets FAST_META_READONLY_BIT (readable by GetPropIc, blocked for SetPropIc).
        // Freezing moves the object to a read-only shape.
        heap.freeze_object(obj, &mut shapes).expect("freeze_object");
        let frozen_shape = match heap.get(obj) {
            Some(HeapObject::Object(o)) => o.shape.0,
            other => {
                assert!(
                    matches!(other, Some(HeapObject::Object(_))),
                    "expected Object"
                );
                return;
            }
        };
        assert!(ShapeId(frozen_shape).has_readonly());
        assert_eq!(
            heap.fast_meta[obj.index() as usize].shape_or_tag,
            frozen_shape | FAST_META_READONLY_BIT
        );
    }

    #[test]
    fn fast_meta_lazy_enable_populates_existing_slots() {
        let mut heap = Heap::default();
        let mut shapes = ShapeTable::new();

        let obj = heap.alloc_object(None).expect("alloc_object");
        let _ = heap
            .set_property(obj, "a", JsValue::from_int(1), &mut shapes)
            .expect("set_property");
        let arr = heap
            .alloc_array(vec![JsValue::from_int(10), JsValue::from_int(20)])
            .expect("alloc_array");

        assert!(!heap.fast_meta_enabled);
        assert!(heap.fast_meta.is_empty());

        heap.enable_fast_meta();
        assert!(heap.fast_meta_enabled);
        assert_eq!(heap.fast_meta.len(), heap.slots.len());

        let obj_meta = heap.fast_meta[obj.index() as usize];
        assert_ne!(obj_meta.shape_or_tag, FAST_META_SLOW);
        assert_ne!(obj_meta.shape_or_tag, FAST_META_ARRAY);
        assert_eq!(obj_meta.len, 1);
        assert!(!obj_meta.data_ptr.is_null());

        let arr_meta = heap.fast_meta[arr.index() as usize];
        assert_eq!(arr_meta.shape_or_tag, FAST_META_ARRAY);
        assert_eq!(arr_meta.len, 2);
        assert!(!arr_meta.data_ptr.is_null());

        // Calling enable_fast_meta again is a no-op.
        heap.enable_fast_meta();
        assert_eq!(heap.fast_meta.len(), heap.slots.len());
    }

    #[test]
    fn heap_object_size_bounded() {
        assert!(
            std::mem::size_of::<HeapObject>() <= 96,
            "HeapObject grew to {} bytes",
            std::mem::size_of::<HeapObject>()
        );
    }

    #[test]
    fn inline_and_overflow_slots_survive_gc_and_realloc() {
        let mut heap = Heap::default();
        let mut shapes = ShapeTable::new();
        heap.enable_fast_meta();

        let obj = heap.alloc_object(None).expect("alloc_object");
        let kept_inline = heap.alloc_string("inline-kept").expect("alloc_string");
        let kept_overflow = heap.alloc_string("overflow-kept").expect("alloc_string");

        for (k, v) in [
            ("a", kept_inline),
            ("b", JsValue::from_int(2)),
            ("c", JsValue::from_int(3)),
            ("d", JsValue::from_int(4)),
        ] {
            let _ = heap.set_property(obj, k, v, &mut shapes).expect("set");
        }
        assert!(matches!(
            heap.get(obj),
            Some(HeapObject::Object(o)) if o.slot_len == 4 && o.overflow.is_none()
        ));
        let meta = heap.fast_meta[obj.index() as usize];
        assert_eq!(meta.len, 4);
        assert_eq!(meta.data_ptr, INLINE_SLOT_SENTINEL);

        // Force inline_slots Vec reallocation with thousands of allocations.
        for _ in 0..4096 {
            let _ = heap.alloc_object(None).expect("alloc filler");
        }
        let _ = heap.collect_garbage(&[JsValue::from_handle(obj)]);
        assert_eq!(heap.get_own_property(obj, "a", &shapes), Some(kept_inline));
        if let Some(h) = kept_inline.as_handle() {
            assert_eq!(heap.get_string(h).as_deref(), Some("inline-kept"));
        }

        // Grow from 4 -> 5+ properties, transitioning cleanly to overflow.
        let _ = heap
            .set_property(obj, "e", kept_overflow, &mut shapes)
            .expect("set e");
        let _ = heap
            .set_property(obj, "f", JsValue::from_int(6), &mut shapes)
            .expect("set f");
        assert!(matches!(
            heap.get(obj),
            Some(HeapObject::Object(o))
                if o.slot_len == 6 && o.overflow.as_ref().map(|v| v.len()) == Some(2)
        ));
        let meta = heap.fast_meta[obj.index() as usize];
        assert_eq!(meta.len, 6);
        assert_ne!(meta.data_ptr, INLINE_SLOT_SENTINEL);
        assert!(!meta.data_ptr.is_null());

        let _ = heap.collect_garbage(&[JsValue::from_handle(obj)]);
        assert_eq!(heap.get_object_slot(obj, 0), Some(kept_inline));
        assert_eq!(heap.get_object_slot(obj, 3), Some(JsValue::from_int(4)));
        assert_eq!(heap.get_object_slot(obj, 4), Some(kept_overflow));
        assert_eq!(heap.get_object_slot(obj, 5), Some(JsValue::from_int(6)));
        assert!(heap.set_object_slot_in_place(obj, 1, JsValue::from_int(22)));
        assert!(heap.set_object_slot_in_place(obj, 5, JsValue::from_int(66)));
        assert_eq!(heap.get_object_slot(obj, 1), Some(JsValue::from_int(22)));
        assert_eq!(heap.get_object_slot(obj, 5), Some(JsValue::from_int(66)));
    }

    #[test]
    fn minor_gc_promotes_survivors_and_preserves_old_to_young_refs() {
        let mut heap = Heap::new(1024 * 1024);
        let mut shapes = ShapeTable::default();

        // Allocate an object and promote it to GEN_OLD via a Major GC.
        let old_obj = heap.alloc_object(None).expect("alloc old_obj");
        let _ = heap.collect_garbage(&[JsValue::from_handle(old_obj)]);
        assert_eq!(heap.slot_gen[old_obj.index() as usize], GEN_OLD);
        assert_eq!(heap.minor_gc_runs(), 0);

        // Allocate a young object referenced only by `old_obj`, plus dead young garbage.
        let kept_young = heap.alloc_string("survivor").expect("alloc survivor");
        let dead_young = heap.alloc_string("garbage").expect("alloc garbage");
        let dead_h = dead_young.as_handle().expect("dead handle");
        let _ = heap
            .set_property(old_obj, "child", kept_young, &mut shapes)
            .expect("link old -> young");
        assert_eq!(heap.slot_gen[old_obj.index() as usize], GEN_REMEMBERED);

        let before = heap.live_bytes();
        // Run Minor GC with only `old_obj` in roots.
        let reclaimed = heap.collect_minor_garbage(
            &[JsValue::from_handle(old_obj)],
            &FxHashMap::default(),
            &[],
            &[],
        );
        assert!(reclaimed > 0);
        assert!(heap.minor_gc_runs() > 0);
        assert!(heap.live_bytes() < before);
        assert_eq!(heap.slot_gen[old_obj.index() as usize], GEN_OLD);
        let kept_h = kept_young.as_handle().expect("kept handle");
        assert_eq!(heap.slot_gen[kept_h.index() as usize], GEN_OLD);
        assert_eq!(heap.get_string(kept_h).as_deref(), Some("survivor"));
        assert!(heap.get(dead_h).is_none());
        assert_eq!(
            heap.get_own_property(old_obj, "child", &shapes),
            Some(kept_young)
        );
    }

    #[test]
    fn rope_concat_and_zero_copy_slice_survive_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::new().expect("realm");
        let res = realm
            .eval(
                r#"
                var s = "";
                for (var i = 0; i < 20000; i++) {
                    s += "abcd";
                }
                var sliced = s.slice(100, 1100);
                var __rope_test_res = [s.length, sliced.length, s, sliced];
                __rope_test_res;
                "#,
            )
            .expect("eval");
        realm.vm_mut().collect_garbage_auto();
        realm.vm_mut().collect_garbage();
        let arr_h = res.as_handle().expect("result array handle");
        let (len_v, slice_len_v, s_v, sliced_v) = match realm.vm().heap.get(arr_h) {
            Some(HeapObject::Array(elems)) => (elems[0], elems[1], elems[2], elems[3]),
            other => {
                return Err(EcmaError::TypeError(format!(
                    "expected array, got {other:?}"
                )));
            }
        };
        assert_eq!(len_v.as_number(), Some(80_000.0));
        assert_eq!(slice_len_v.as_number(), Some(1_000.0));
        let s_h = s_v.as_handle().expect("rope string handle");
        let sliced_h = sliced_v.as_handle().expect("sliced string handle");
        assert_eq!(realm.vm().heap.str_utf16_len(s_h), Some(80_000));
        let expected_full = "abcd".repeat(20_000);
        assert_eq!(
            realm.vm().heap.get_string(s_h).as_deref(),
            Some(expected_full.as_str())
        );
        assert_eq!(
            realm.vm().heap.get_string(sliced_h).as_deref(),
            Some(&expected_full[100..1100])
        );
        let parent_arc = match realm.vm().heap.get(s_h) {
            Some(HeapObject::String(JsString::Shared { text, .. })) => Arc::clone(text),
            other => {
                return Err(EcmaError::TypeError(format!(
                    "expected promoted JsString::Shared, got {other:?}"
                )));
            }
        };
        match realm.vm().heap.get(sliced_h) {
            Some(HeapObject::String(JsString::Sliced {
                parent,
                byte_start,
                byte_len,
                utf16_len,
                is_ascii,
            })) => {
                assert!(Arc::ptr_eq(parent, &parent_arc));
                assert_eq!(*byte_start, 100);
                assert_eq!(*byte_len, 1000);
                assert_eq!(*utf16_len, 1000);
                assert!(*is_ascii);
            }
            other => {
                return Err(EcmaError::TypeError(format!(
                    "expected JsString::Sliced, got {other:?}"
                )));
            }
        }
        Ok(())
    }

    const MIB: usize = 1024 * 1024;

    #[test]
    fn full_trigger_doubles_live_bytes() {
        let t = Heap::trigger_after_full_gc(6 * MIB, 6 * MIB, 12 * MIB, 64 * MIB);
        assert_eq!(t, 12 * MIB);
    }

    #[test]
    fn full_trigger_has_four_mib_floor() {
        let t = Heap::trigger_after_full_gc(MIB, MIB, 2 * MIB, 64 * MIB);
        assert_eq!(t, 4 * MIB);
    }

    #[test]
    fn full_trigger_clamps_to_cap() {
        assert_eq!(
            Heap::trigger_after_full_gc(40 * MIB, 40 * MIB, 80 * MIB, 64 * MIB),
            64 * MIB
        );
        // Small caps clamp the floor too.
        assert_eq!(Heap::trigger_after_full_gc(0, 0, 0, MIB), MIB);
    }

    #[test]
    fn full_trigger_thrash_guard_defers_to_cap() {
        // Frees 1/32 of live: below the 1/16 bar.
        let live_before = 32 * MIB;
        let freed = MIB;
        let t = Heap::trigger_after_full_gc(live_before - freed, freed, live_before, 64 * MIB);
        assert_eq!(t, 64 * MIB);
        // Frees exactly 1/16: normal growth, capped.
        let freed = 2 * MIB;
        let t = Heap::trigger_after_full_gc(live_before - freed, freed, live_before, 128 * MIB);
        assert_eq!(t, 60 * MIB);
    }

    #[test]
    fn large_live_heap_does_not_force_full_gc_every_check() -> EcmaResult<()> {
        let mut heap = Heap::new(64 * MIB);
        let mut keep = Vec::new();
        for _ in 0..8 {
            let h = heap.alloc(HeapObject::String(JsString::from_flat("k".repeat(MIB))))?;
            keep.push(JsValue::from_handle(h));
        }
        assert!(heap.should_collect());
        heap.collect_garbage(&keep);
        // Live data survives, so the trigger moves above it.
        assert!(heap.live_bytes() >= 8 * MIB);
        assert!(heap.next_full_trigger() >= heap.live_bytes().saturating_mul(2).min(64 * MIB));
        assert!(!heap.should_collect());
        Ok(())
    }

    #[test]
    fn weak_map_does_not_trigger_major_gc_at_minor_threshold() -> EcmaResult<()> {
        let mut heap = Heap::new(16 * 1024 * 1024);
        assert_eq!(heap.minor_gc_threshold, 512 * 1024);
        let _wm = heap.alloc(HeapObject::WeakMap(JsWeakMap::default()))?;
        assert!(heap.has_weak_or_finalizer);

        // Allocate ~1 MiB (and up to minor_gc_threshold) without reaching next_full_trigger.
        let _s1 = heap.alloc(HeapObject::String(JsString::from_flat(
            "a".repeat(1024 * 1024),
        )))?;
        assert!(!heap.should_collect());
        let _s2 = heap.alloc(HeapObject::String(JsString::from_flat(
            "b".repeat(1024 * 1024),
        )))?;
        assert!(heap.young_bytes >= heap.minor_gc_threshold);
        assert!(heap.live_bytes < heap.next_full_trigger);
        assert!(!heap.should_collect());

        // Reaching next_full_trigger must still trigger collection.
        heap.live_bytes = heap.next_full_trigger;
        assert!(heap.should_collect());
        Ok(())
    }

    #[test]
    fn small_slice_of_large_string_copies_instead_of_pinning_parent() -> EcmaResult<()> {
        let mut heap = Heap::new(16 * 1024 * 1024);

        let large = heap.alloc(HeapObject::String(JsString::from_flat("x".repeat(4096))))?;
        let small_slice = heap.alloc_sliced_string(large, 10, 16)?;
        match heap.get(small_slice) {
            Some(HeapObject::String(JsString::Inline { buf, len, .. })) => {
                assert_eq!(&buf[..*len as usize], b"xxxxxx");
            }
            other => {
                return Err(EcmaError::TypeError(format!(
                    "expected JsString::Inline, got {other:?}"
                )));
            }
        }
        assert!(matches!(
            heap.get(large),
            Some(HeapObject::String(JsString::Flat { .. }))
        ));

        let medium = heap.alloc(HeapObject::String(JsString::from_flat("a".repeat(64))))?;
        let medium_slice = heap.alloc_sliced_string(medium, 0, 30)?;
        match heap.get(medium_slice) {
            Some(HeapObject::String(JsString::Sliced {
                byte_start,
                byte_len,
                ..
            })) => {
                assert_eq!(*byte_start, 0);
                assert_eq!(*byte_len, 30);
            }
            other => {
                return Err(EcmaError::TypeError(format!(
                    "expected JsString::Sliced, got {other:?}"
                )));
            }
        }
        Ok(())
    }

    #[test]
    fn deep_weakmap_chain_marks_in_linear_time() -> EcmaResult<()> {
        const CHAIN_LEN: usize = 20_000;
        let mut heap = Heap::default();
        let mut keys = Vec::with_capacity(CHAIN_LEN);
        for _ in 0..CHAIN_LEN {
            keys.push(heap.alloc_object(None)?);
        }
        let mut entries = FxHashMap::default();
        for pair in keys.windows(2) {
            if let [k, v] = pair {
                entries.insert(*k, JsValue::from_handle(*v));
            }
        }
        let wm = heap.alloc(HeapObject::WeakMap(JsWeakMap { entries }))?;

        // Rooting only the WeakMap and chain head must keep all 20,000 keys alive.
        let _ = heap.collect_garbage(&[JsValue::from_handle(wm), JsValue::from_handle(keys[0])]);
        for &k in &keys {
            assert!(heap.get(k).is_some());
        }
        if let Some(HeapObject::WeakMap(wm_obj)) = heap.get(wm) {
            assert_eq!(wm_obj.entries.len(), CHAIN_LEN - 1);
        } else {
            return Err(EcmaError::TypeError("expected WeakMap".to_string()));
        }

        // Unrooting the chain head must reclaim the entire chain and clear all entries.
        let _ = heap.collect_garbage(&[JsValue::from_handle(wm)]);
        for &k in &keys {
            assert!(heap.get(k).is_none());
        }
        if let Some(HeapObject::WeakMap(wm_obj)) = heap.get(wm) {
            assert!(wm_obj.entries.is_empty());
        } else {
            return Err(EcmaError::TypeError("expected WeakMap".to_string()));
        }
        Ok(())
    }

    #[test]
    fn inline_ascii_string_fast_meta_and_inline_slots() -> EcmaResult<()> {
        let mut heap = Heap {
            fast_meta_enabled: true,
            ..Heap::default()
        };
        let s = heap.alloc_str("item-42")?;
        let idx = s.index() as usize;
        let meta = heap.fast_meta[idx];
        assert_eq!(meta.shape_or_tag, FAST_META_STRING);
        assert_eq!(meta.proto_index, 2);
        assert_eq!(meta.len, 7);
        assert!(meta.data_ptr.is_null());
        let mut raw = [0u8; INLINE_PROP_SLOTS * std::mem::size_of::<JsValue>()];
        for (i, slot) in heap.inline_slots[idx].iter().enumerate() {
            raw[i * 8..(i + 1) * 8].copy_from_slice(&slot.to_bits().to_ne_bytes());
        }
        assert_eq!(&raw[..7], b"item-42");
        Ok(())
    }

    #[test]
    fn define_property_moves_attributes_into_the_shape() {
        let mut heap = Heap::default();
        let mut shapes = ShapeTable::new();
        let a = heap.alloc_object(None).expect("alloc a");
        let b = heap.alloc_object(None).expect("alloc b");
        for h in [a, b] {
            heap.set_property(h, "x", JsValue::from_int(1), &mut shapes)
                .expect("set x");
            heap.set_property(h, "y", JsValue::from_int(2), &mut shapes)
                .expect("set y");
        }
        let shape_of = |heap: &Heap, h: Handle| match heap.get(h) {
            Some(HeapObject::Object(o)) => o.shape,
            _ => ShapeId::ROOT,
        };
        assert_eq!(shape_of(&heap, a), shape_of(&heap, b));
        let ro = PropertyDescriptor::data(PropertyAttributes::new(false, true, true));
        heap.define_property(a, "x", JsValue::from_int(5), ro, &mut shapes)
            .expect("define x");
        let sa = shape_of(&heap, a);
        assert_ne!(sa, shape_of(&heap, b));
        assert!(sa.has_readonly());
        let (val, desc) = heap
            .get_property_descriptor(a, "x", &shapes)
            .expect("descriptor x");
        assert_eq!(val.as_int(), Some(5));
        assert!(!desc.attrs.writable);
        assert!(desc.attrs.enumerable);
        // Writes to a non-writable slot are ignored.
        heap.set_property(a, "x", JsValue::from_int(9), &mut shapes)
            .expect("set x again");
        assert_eq!(
            heap.get_own_property(a, "x", &shapes)
                .and_then(|v| v.as_int()),
            Some(5)
        );
        // Same redefinition on `b` reaches the same shape.
        heap.define_property(b, "x", JsValue::from_int(5), ro, &mut shapes)
            .expect("define b.x");
        assert_eq!(shape_of(&heap, a), shape_of(&heap, b));
        // Slot layout is kept, so `y` is still slot 1.
        assert_eq!(shapes.slot_of(sa, "y"), Some(1));
    }

    #[test]
    fn accessor_pairs_live_beside_the_slot() {
        let mut heap = Heap::default();
        let mut shapes = ShapeTable::new();
        let obj = heap.alloc_object(None).expect("alloc");
        let getter = JsValue::from_int(11);
        let setter = JsValue::from_int(22);
        let desc = PropertyDescriptor::accessor(
            Some(getter),
            Some(setter),
            PropertyAttributes::ACCESSOR_DEFAULT,
        );
        heap.define_property(obj, "acc", JsValue::undefined(), desc, &mut shapes)
            .expect("define accessor");
        let shape = match heap.get(obj) {
            Some(HeapObject::Object(o)) => o.shape,
            _ => ShapeId::ROOT,
        };
        assert!(shape.has_accessor());
        // The raw slot never exposes the pair.
        assert!(
            heap.get_own_property(obj, "acc", &shapes)
                .is_some_and(|v| v.is_undefined())
        );
        let key = shapes.atoms.key("acc");
        let pair = heap.accessor_pair(obj, key, &shapes).expect("pair");
        assert_eq!(pair.getter, Some(getter));
        assert_eq!(pair.setter, Some(setter));
        let (_, d) = heap
            .get_property_descriptor(obj, "acc", &shapes)
            .expect("descriptor");
        assert_eq!(
            d.kind,
            PropertyKind::Accessor {
                getter: Some(getter),
                setter: Some(setter)
            }
        );
        // Redefining as data drops the pair.
        heap.define_property(
            obj,
            "acc",
            JsValue::from_int(3),
            PropertyDescriptor::data_default(),
            &mut shapes,
        )
        .expect("redefine data");
        assert!(heap.accessor_pair(obj, key, &shapes).is_none());
        assert!(matches!(heap.get(obj), Some(HeapObject::Object(o)) if o.accessors.is_none()));
        // Removing a property rebuilds slots and keeps remaining accessors.
        heap.define_property(obj, "g", JsValue::undefined(), desc, &mut shapes)
            .expect("define g");
        assert!(
            heap.remove_property(obj, "acc", &mut shapes)
                .expect("remove")
        );
        let g = shapes.atoms.key("g");
        assert_eq!(
            heap.accessor_pair(obj, g, &shapes).and_then(|p| p.getter),
            Some(getter)
        );
    }

    #[test]
    fn private_names_are_shape_keys() {
        let mut heap = Heap::default();
        let mut shapes = ShapeTable::new();
        let obj = heap.alloc_object(None).expect("alloc");
        heap.set_property(obj, "pub", JsValue::from_int(1), &mut shapes)
            .expect("set pub");
        let field = shapes.atoms.private_key("#f\u{0}1");
        let method = shapes.atoms.private_key("#m\u{0}1");
        let acc = shapes.atoms.private_key("#a\u{0}1");
        heap.init_private(obj, field, JsValue::from_int(7), &mut shapes)
            .expect("init field");
        heap.init_private_method(obj, method, JsValue::from_int(8), &mut shapes)
            .expect("init method");
        heap.init_private_getter(obj, acc, JsValue::from_int(9), &mut shapes)
            .expect("init getter");
        heap.init_private_setter(obj, acc, JsValue::from_int(10), &mut shapes)
            .expect("init setter");

        let shape = match heap.get(obj) {
            Some(HeapObject::Object(o)) => o.shape,
            _ => ShapeId::ROOT,
        };
        assert!(shape.has_private());
        assert!(shape.is_plain());
        assert!(!shape.is_plain_public());
        assert!(matches!(
            heap.get_private(obj, field, &shapes),
            Some(PrivateEntry::Field(v)) if v.as_int() == Some(7)
        ));
        assert!(matches!(
            heap.get_private(obj, method, &shapes),
            Some(PrivateEntry::Method(v)) if v.as_int() == Some(8)
        ));
        assert!(matches!(
            heap.get_private(obj, acc, &shapes),
            Some(PrivateEntry::Accessor { get: Some(g), set: Some(s) })
                if g.as_int() == Some(9) && s.as_int() == Some(10)
        ));
        let (pshape, slot, attrs) = heap.private_slot(obj, field, &shapes).expect("slot");
        assert_eq!(pshape, shape);
        assert_eq!(slot, 1);
        assert_eq!(attrs, SlotAttrs::PRIVATE_FIELD);
        // Private names are invisible to string lookups with the same text.
        assert!(heap.get_own_property(obj, "#f\u{0}1", &shapes).is_none());
        // Methods are read-only, fields are writable.
        assert!(!heap.set_private(obj, method, JsValue::from_int(0), &shapes));
        assert!(heap.set_private(obj, field, JsValue::from_int(70), &shapes));
        assert!(matches!(
            heap.get_private(obj, field, &shapes),
            Some(PrivateEntry::Field(v)) if v.as_int() == Some(70)
        ));
        // Freeze leaves private fields writable.
        heap.freeze_object(obj, &mut shapes).expect("freeze");
        assert!(heap.set_private(obj, field, JsValue::from_int(71), &shapes));
        assert!(!heap.is_extensible(obj));
        let pub_desc = heap
            .get_property_descriptor(obj, "pub", &shapes)
            .expect("pub desc");
        assert!(!pub_desc.1.attrs.writable);
        assert!(heap.has_private(obj, field, &shapes));
        let other = heap.alloc_object(None).expect("alloc other");
        assert!(!heap.has_private(other, field, &shapes));
    }

    #[test]
    fn private_names_survive_dictionary_mode() {
        let mut heap = Heap::default();
        let mut shapes = ShapeTable::new();
        let obj = heap.alloc_object(None).expect("alloc");
        let field = shapes.atoms.private_key("#f\u{0}2");
        heap.init_private(obj, field, JsValue::from_int(1), &mut shapes)
            .expect("init");
        for i in 0..(DICT_MODE_THRESHOLD + 2) {
            heap.set_property(
                obj,
                &format!("p{i}"),
                JsValue::from_int(i as i32),
                &mut shapes,
            )
            .expect("set");
        }
        assert!(matches!(heap.get(obj), Some(HeapObject::Object(o)) if o.dict.is_some()));
        assert!(matches!(
            heap.get_private(obj, field, &shapes),
            Some(PrivateEntry::Field(v)) if v.as_int() == Some(1)
        ));
        assert!(heap.set_private(obj, field, JsValue::from_int(2), &shapes));
        heap.freeze_object(obj, &mut shapes).expect("freeze");
        assert!(heap.set_private(obj, field, JsValue::from_int(3), &shapes));
        assert!(matches!(
            heap.get_private(obj, field, &shapes),
            Some(PrivateEntry::Field(v)) if v.as_int() == Some(3)
        ));
    }

    #[test]
    fn context_depth_walk_and_copy_isolation() -> EcmaResult<()> {
        let mut heap = Heap::default();
        let root = heap.alloc_context(None, 2)?;
        let mid = heap.alloc_context(Some(root), 1)?;
        let leaf = heap.alloc_context(Some(mid), 2)?;

        assert!(heap.context_slot(root, 0).is_some_and(JsValue::is_empty));
        assert!(heap.set_context_slot(root, 0, JsValue::from_int(10)));
        assert!(heap.set_context_slot(root, 1, JsValue::from_int(20)));
        assert!(heap.set_context_slot(mid, 0, JsValue::from_int(30)));
        assert!(heap.set_context_slot(leaf, 0, JsValue::from_int(40)));
        assert!(heap.set_context_slot(leaf, 1, JsValue::from_int(50)));
        assert!(!heap.set_context_slot(mid, 1, JsValue::from_int(99)));
        assert_eq!(heap.context_slot(mid, 1), None);

        assert_eq!(heap.context_at(None, 0), None);
        assert_eq!(heap.context_at(Some(leaf), 0), Some(leaf));
        assert_eq!(heap.context_at(Some(leaf), 1), Some(mid));
        assert_eq!(heap.context_at(Some(leaf), 2), Some(root));
        assert_eq!(heap.context_at(Some(leaf), 3), None);
        assert_eq!(heap.context_parent(root), None);
        assert_eq!(heap.context_parent(mid), Some(root));
        assert_eq!(heap.context_parent(leaf), Some(mid));

        assert_eq!(
            heap.context_at(Some(leaf), 2)
                .and_then(|c| heap.context_slot(c, 1))
                .and_then(|v| v.as_int()),
            Some(20)
        );
        assert_eq!(
            heap.context_at(Some(leaf), 1)
                .and_then(|c| heap.context_slot(c, 0))
                .and_then(|v| v.as_int()),
            Some(30)
        );

        let copied = heap.copy_context(leaf)?;
        assert_eq!(heap.context_parent(copied), Some(mid));
        assert_eq!(
            heap.context_slot(copied, 0).and_then(|v| v.as_int()),
            Some(40)
        );
        assert!(heap.set_context_slot(copied, 0, JsValue::from_int(400)));
        assert_eq!(
            heap.context_slot(leaf, 0).and_then(|v| v.as_int()),
            Some(40)
        );
        assert_eq!(
            heap.context_slot(copied, 0).and_then(|v| v.as_int()),
            Some(400)
        );
        assert_eq!(
            heap.context_slot(copied, 1).and_then(|v| v.as_int()),
            Some(50)
        );
        Ok(())
    }
}
