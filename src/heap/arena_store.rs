//! Arena cell word layouts and side-table storage for [`crate::gc::Gc`].
//!
//! Zero `unsafe`. Every arena cell begins with the two-word [`crate::gc::Header`]
//! (words `0..2`). Kind-specific body words start at offset `2`:
//!
//! - **`Object`** (`HeapKind::Object`):
//!   - `word0`: `shape`, `kind`, `state`, `size_class`, `flags` (`EXTENSIBLE`,
//!     `FROZEN`, `IS_PROTOTYPE`, `DICT_MODE`, `HAS_HOST_DATA`).
//!   - `word1`: `proto` handle (`0` = null), `storage` = out-of-line `KIND_SLOTS`
//!     cell handle (`0` = none).
//!   - words `2..2 + INLINE_PROP_SLOTS`: inline property slots (`u64` `JsValue` bits).
//!   - word `2 + INLINE_PROP_SLOTS`: initialized `slot_len` (`u32` in low bits).
//!
//! - **`KIND_SLOTS`** (internal out-of-line property slot bag):
//!   - `word0`: `kind = KIND_SLOTS`.
//!   - word `2`: initialized slot count `len` (`u32` in low bits).
//!   - words `3..3 + len`: property slot values (`u64` `JsValue` bits).
//!
//! - **`Context`** (`HeapKind::Context`):
//!   - `word0`: `kind = HeapKind::Context`.
//!   - `word1`: `proto` = parent context handle (`0` = null), `storage` = `len`
//!     (number of captured variable slots).
//!   - words `2..2 + len`: captured variable slots (`u64` `JsValue` bits).
//!
//! - **`Array`** (`HeapKind::Array`):
//!   - `word0`: `kind = HeapKind::Array`, `flags` (`EXTENSIBLE`, `FROZEN`,
//!     `IS_PROTOTYPE`, `HAS_ELEMENTS`, `HAS_HOST_DATA`).
//!   - `word1`: `proto` handle (`0` = null), `storage` = own property bag handle
//!     (`0` = none).
//!   - word `2`: `u32` payload slot index in [`SideTables::arrays`].
//!     (Element `Vec<JsValue>` stays in the side table so `ArrayView` can keep
//!     exposing `&[JsValue]` / `&mut Vec<JsValue>` without caller churn.)
//!
//! - **`Function`** (`HeapKind::Function`):
//!   - `word0`: `kind = HeapKind::Function`.
//!   - `word1`: `proto` handle (`0` = null).
//!   - word `2`: `u32` payload slot index in [`SideTables::functions`].
//!
//! - **All other `HeapKind` payloads**:
//!   - `word0`: `kind = HeapKind::* as u8`.
//!   - word `2`: `u32` payload slot index in the matching [`SlotTable`] on
//!     [`SideTables`].

use super::{
    DictProperties, FAST_META_SLOW, FAST_META_TA_F32, FAST_META_TA_F64, FAST_META_TA_I16,
    FAST_META_TA_I32, FAST_META_TA_U8, FAST_META_TA_U8C, FAST_META_TA_U16, FAST_META_TA_U32,
    INLINE_PROP_SLOTS, JsArrayBuffer, JsClosure, JsDataView, JsFinalizationRegistry, JsGenerator,
    JsIterator, JsMap, JsPromise, JsProxy, JsRegExp, JsSet, JsString, JsSymbol, JsTypedArray,
    JsWeakMap, JsWeakRef, JsWeakSet, NativeFnId, TypedArrayKind, VALUE_BYTES, WEAK_MAP_ENTRY_BYTES,
    WEAK_SET_ENTRY_BYTES,
};
use crate::fxhash::FxHashMap;
use crate::gc::header::{HEADER_WORDS, encode_word1};
use crate::gc::{Arena, CellFlags, CellInit, Gc, GcError, GcHost, Tracer};
use crate::property::{AccessorPair, HostData};
use crate::value::{Handle, HeapKind, JsValue};

/// Internal GC cell kind for out-of-line object property slot storage.
///
/// Reserved well outside the `HeapKind` discriminant range (`0..=22`).
pub const KIND_SLOTS: u8 = 250;

/// Body word offset of the first inline property slot in an `Object` cell.
pub const OBJ_INLINE_OFFSET: u32 = HEADER_WORDS;

/// Body word offset of the initialized `slot_len: u32` field in an `Object` cell.
pub const OBJ_SLOT_LEN_OFFSET: u32 = HEADER_WORDS + INLINE_PROP_SLOTS as u32;

/// Total word size of an `Object` arena cell (header + inline slots + `slot_len`).
pub const OBJ_CELL_WORDS: u32 = OBJ_SLOT_LEN_OFFSET + 1;

/// Body word offset of the initialized slot count in a `KIND_SLOTS` cell.
pub const SLOTS_LEN_OFFSET: u32 = HEADER_WORDS;

/// Body word offset of the first value word in a `KIND_SLOTS` cell.
pub const SLOTS_DATA_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of a `KIND_SLOTS` cell holding `capacity` values.
#[inline]
pub const fn slots_cell_words(capacity: u32) -> u32 {
    SLOTS_DATA_OFFSET + capacity
}

/// Body word offset of the first captured variable slot in a `Context` cell.
pub const CTX_SLOTS_OFFSET: u32 = HEADER_WORDS;

/// Total word size of a `Context` cell holding `len` captured variable slots.
#[inline]
pub const fn ctx_cell_words(len: u32) -> u32 {
    CTX_SLOTS_OFFSET + len
}

/// Body word offset of the `u32` side-table payload index for non-inline cells.
pub const PAYLOAD_INDEX_OFFSET: u32 = HEADER_WORDS;

/// Total word size of a cell whose payload lives in a [`SlotTable`].
pub const PAYLOAD_CELL_WORDS: u32 = HEADER_WORDS + 1;

/// Header flag on `HeapKind::Function` cells marking eligibility for direct JIT calls
/// (no bound `this`, no bound `new.target`, no captured `with` stack).
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on function cells.
pub const FN_FLAG_DIRECT: CellFlags = CellFlags::HAS_ELEMENTS;

/// Total word size of a `Function` arena cell (`header + payload_idx + spare`).
pub const FN_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Body word offset of the cached raw element data pointer (`u64`) on a `TypedArray` cell.
pub const TA_DATA_PTR_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of a `TypedArray` arena cell (`header + payload_idx + data_ptr`).
pub const TA_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Body word offset of the cached element slice pointer (`u64`) on an `Array` cell.
pub const ARRAY_DATA_PTR_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of an `Array` arena cell (`header + payload_idx + data_ptr`).
pub const ARRAY_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Header flag on `HeapKind::String` cells indicating all bytes are ASCII (`< 0x80`).
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on string cells.
pub const STR_FLAG_ASCII: CellFlags = CellFlags::HAS_ELEMENTS;

/// Body word offset of the cached flat ASCII byte pointer (`u64`) on a `String` cell.
/// Holds `0` for `Inline`, `Cons`, and non-ASCII strings.
pub const STR_DATA_PTR_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of a `String` arena cell (`header + payload_idx + flat_ascii_ptr`).
pub const STR_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Computes the stable flat ASCII data pointer for a [`JsString`], or `0` if inline/cons/non-ASCII.
///
/// `JsString::Inline` bytes live inside `SlotTable<JsString>`'s backing `Vec`, which can
/// reallocate on future allocations, so inline strings always store `0`.
#[inline]
pub fn str_flat_ascii_ptr(s: &JsString) -> u64 {
    match s {
        JsString::Flat {
            text,
            is_ascii: true,
            ..
        } => text.as_ptr() as usize as u64,
        JsString::Shared {
            text,
            is_ascii: true,
            ..
        } => text.as_ptr() as usize as u64,
        JsString::Sliced {
            parent,
            byte_start,
            byte_len,
            is_ascii: true,
            ..
        } => {
            let start = *byte_start as usize;
            let end = start + *byte_len as usize;
            parent
                .get(start..end)
                .map_or(0, |sub| sub.as_ptr() as usize as u64)
        }
        _ => 0,
    }
}

/// Maps a [`TypedArrayKind`] to its inline header `shape` tag (`FAST_META_TA_*`),
/// or [`FAST_META_SLOW`] for kinds without a JIT fast path.
#[inline]
pub const fn ta_fast_tag(kind: TypedArrayKind) -> u32 {
    match kind {
        TypedArrayKind::Float32 => FAST_META_TA_F32,
        TypedArrayKind::Float64 => FAST_META_TA_F64,
        TypedArrayKind::Int32 => FAST_META_TA_I32,
        TypedArrayKind::Uint32 => FAST_META_TA_U32,
        TypedArrayKind::Uint8 => FAST_META_TA_U8,
        TypedArrayKind::Uint8Clamped => FAST_META_TA_U8C,
        TypedArrayKind::Int16 => FAST_META_TA_I16,
        TypedArrayKind::Uint16 => FAST_META_TA_U16,
        TypedArrayKind::Int8
        | TypedArrayKind::Float16
        | TypedArrayKind::BigInt64
        | TypedArrayKind::BigUint64 => FAST_META_SLOW,
    }
}

/// Returns `true` if closure `f` is eligible for direct JIT calls.
#[inline]
pub const fn fn_is_direct(f: &JsClosure) -> bool {
    f.bound_this.is_none() && f.bound_new_target.is_none() && f.captured_with_stack.is_none()
}

/// Maximum number of recycled array element vectors kept in [`SideTables::free_array_vecs`].
const MAX_FREE_ARRAY_VECS: usize = 64;

/// Dense slot table with O(1) alloc, lookup, and freelist reuse.
#[derive(Debug)]
pub struct SlotTable<T> {
    entries: Vec<Option<T>>,
    free: Vec<u32>,
}

impl<T> Default for SlotTable<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            free: Vec::new(),
        }
    }
}

impl<T> SlotTable<T> {
    /// Creates an empty slot table.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts `value` and returns its `u32` payload index.
    #[inline]
    pub fn alloc(&mut self, value: T) -> u32 {
        if let Some(idx) = self.free.pop() {
            self.entries[idx as usize] = Some(value);
            idx
        } else {
            let idx = self.entries.len() as u32;
            self.entries.push(Some(value));
            idx
        }
    }

    /// Returns a shared reference to the payload at `idx`, if occupied.
    #[inline]
    pub fn get(&self, idx: u32) -> Option<&T> {
        self.entries.get(idx as usize).and_then(Option::as_ref)
    }

    /// Returns a mutable reference to the payload at `idx`, if occupied.
    #[inline]
    pub fn get_mut(&mut self, idx: u32) -> Option<&mut T> {
        self.entries.get_mut(idx as usize).and_then(Option::as_mut)
    }

    /// Removes and returns the payload at `idx`, pushing `idx` onto the freelist.
    #[inline]
    pub fn free(&mut self, idx: u32) -> Option<T> {
        let slot = self.entries.get_mut(idx as usize)?;
        let value = slot.take()?;
        self.free.push(idx);
        Some(value)
    }

    /// Returns the total slot capacity (including freed slots).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no slots have ever been allocated.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all entries and the freelist.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.free.clear();
    }
}

/// Converts a raw `u8` GC cell kind byte back into a [`HeapKind`].
///
/// Returns `None` for internal kinds such as [`KIND_SLOTS`].
#[inline]
pub const fn heap_kind_from_u8(kind: u8) -> Option<HeapKind> {
    match kind {
        0 => Some(HeapKind::String),
        1 => Some(HeapKind::Object),
        2 => Some(HeapKind::Array),
        3 => Some(HeapKind::Function),
        4 => Some(HeapKind::NativeFn),
        5 => Some(HeapKind::Promise),
        6 => Some(HeapKind::Map),
        7 => Some(HeapKind::Set),
        8 => Some(HeapKind::Symbol),
        9 => Some(HeapKind::ArrayBuffer),
        10 => Some(HeapKind::TypedArray),
        11 => Some(HeapKind::RegExp),
        12 => Some(HeapKind::Generator),
        13 => Some(HeapKind::Proxy),
        14 => Some(HeapKind::WeakMap),
        15 => Some(HeapKind::WeakSet),
        16 => Some(HeapKind::WeakRef),
        17 => Some(HeapKind::FinalizationRegistry),
        18 => Some(HeapKind::BigInt),
        19 => Some(HeapKind::DataView),
        20 => Some(HeapKind::SharedArrayBuffer),
        21 => Some(HeapKind::Iterator),
        22 => Some(HeapKind::Context),
        _ => None,
    }
}

/// Side-table payloads and sparse per-handle metadata backing arena cells.
#[derive(Default)]
pub struct SideTables {
    /// Dense array element vectors (`HeapKind::Array`).
    pub arrays: SlotTable<Vec<JsValue>>,
    /// Recycled small array element vectors.
    pub free_array_vecs: Vec<Vec<JsValue>>,
    /// Bytecode closure payloads (`HeapKind::Function`).
    pub functions: SlotTable<JsClosure>,
    /// String payloads (`HeapKind::String`).
    pub strings: SlotTable<JsString>,
    /// Symbol payloads (`HeapKind::Symbol`).
    pub symbols: SlotTable<JsSymbol>,
    /// BigInt payloads (`HeapKind::BigInt`).
    pub bigints: SlotTable<i128>,
    /// Native function id payloads (`HeapKind::NativeFn`).
    pub native_fns: SlotTable<NativeFnId>,
    /// Promise payloads (`HeapKind::Promise`).
    pub promises: SlotTable<JsPromise>,
    /// Map payloads (`HeapKind::Map`).
    pub maps: SlotTable<JsMap>,
    /// Set payloads (`HeapKind::Set`).
    pub sets: SlotTable<JsSet>,
    /// WeakMap payloads (`HeapKind::WeakMap`).
    pub weak_maps: SlotTable<JsWeakMap>,
    /// WeakSet payloads (`HeapKind::WeakSet`).
    pub weak_sets: SlotTable<JsWeakSet>,
    /// WeakRef payloads (`HeapKind::WeakRef`).
    pub weak_refs: SlotTable<JsWeakRef>,
    /// FinalizationRegistry payloads (`HeapKind::FinalizationRegistry`).
    pub finalization_registries: SlotTable<JsFinalizationRegistry>,
    /// RegExp payloads (`HeapKind::RegExp`).
    pub regexps: SlotTable<JsRegExp>,
    /// ArrayBuffer payloads (`HeapKind::ArrayBuffer`).
    pub array_buffers: SlotTable<JsArrayBuffer>,
    /// SharedArrayBuffer byte buffers (`HeapKind::SharedArrayBuffer`).
    pub shared_array_buffers: SlotTable<Vec<u8>>,
    /// TypedArray payloads (`HeapKind::TypedArray`).
    pub typed_arrays: SlotTable<JsTypedArray>,
    /// DataView payloads (`HeapKind::DataView`).
    pub data_views: SlotTable<JsDataView>,
    /// Generator payloads (`HeapKind::Generator`).
    pub generators: SlotTable<JsGenerator>,
    /// Proxy payloads (`HeapKind::Proxy`).
    pub proxies: SlotTable<JsProxy>,
    /// Iterator helper payloads (`HeapKind::Iterator`).
    pub iterators: SlotTable<JsIterator>,

    /// Reverse map from arena cell offset to its `SlotTable` payload index.
    ///
    /// Populated only for cells whose payload lives in a `SlotTable` (not
    /// `Object`, `Context`, or `KIND_SLOTS`). Allows
    /// [`crate::gc::GcHost::cell_freed`] to reclaim the payload without an
    /// arena reference.
    pub payload_index: FxHashMap<u32, u32>,

    /// Sparse embedder host data attached to ordinary objects (keyed by cell offset).
    pub host_data: FxHashMap<u32, Box<dyn HostData>>,
    /// Sparse embedder internal slots (keyed by cell offset).
    pub embedder_slots: FxHashMap<u32, u64>,
    /// Sparse dictionary property storage for dict-mode objects (keyed by cell offset).
    pub dict_props: FxHashMap<u32, Box<DictProperties>>,
    /// Sparse accessor getter/setter pairs keyed by `(cell_offset -> slot -> AccessorPair)`.
    pub accessors: FxHashMap<u32, Box<FxHashMap<u32, AccessorPair>>>,
    /// Sparse `[[ArrayBufferMaxByteLength]]` for growable `SharedArrayBuffer`s.
    pub sab_max_byte_lengths: FxHashMap<u32, usize>,
    /// Sparse GC root arrays attached to `NativeFn` cells.
    pub native_fn_roots: FxHashMap<u32, Box<[JsValue]>>,

    /// Accumulated side-table payload bytes freed since the last drain.
    pub freed_side_bytes: usize,
}

impl std::fmt::Debug for SideTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SideTables")
            .field("payload_index_len", &self.payload_index.len())
            .finish()
    }
}

impl SideTables {
    /// Creates empty side tables.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Associates arena `cell_offset` with its side-table `payload_idx`.
    #[inline]
    pub fn bind_payload(&mut self, cell_offset: u32, payload_idx: u32) {
        self.payload_index.insert(cell_offset, payload_idx);
    }

    /// Looks up the side-table `payload_idx` for `cell_offset`.
    #[inline]
    pub fn payload_of(&self, cell_offset: u32) -> Option<u32> {
        self.payload_index.get(&cell_offset).copied()
    }

    /// Takes a recycled array element vector if available, or returns an empty `Vec`.
    #[inline]
    pub fn take_array_vec(&mut self) -> Vec<JsValue> {
        self.free_array_vecs.pop().unwrap_or_default()
    }

    /// Drains and returns the accumulated side-table payload bytes freed since the last call.
    #[inline]
    pub fn take_freed_side_bytes(&mut self) -> usize {
        std::mem::take(&mut self.freed_side_bytes)
    }

    /// Releases the side-table payload and all sparse per-handle maps for a freed cell.
    ///
    /// Called from [`crate::gc::GcHost::cell_freed`].
    pub fn free_cell(&mut self, cell_offset: u32, kind: u8, payload_idx: u32) {
        let mut freed_bytes = 0usize;
        if let Some(hk) = heap_kind_from_u8(kind) {
            match hk {
                HeapKind::Object | HeapKind::Context => {}
                HeapKind::Array => {
                    if let Some(mut elems) = self.arrays.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(elems.len().saturating_mul(VALUE_BYTES));
                        if self.free_array_vecs.len() < MAX_FREE_ARRAY_VECS
                            && elems.capacity() >= 2
                            && elems.capacity() <= 16
                        {
                            elems.clear();
                            self.free_array_vecs.push(elems);
                        }
                    }
                }
                HeapKind::Function => {
                    if self.functions.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(8);
                    }
                }
                HeapKind::String => {
                    if let Some(s) = self.strings.free(payload_idx) {
                        let bytes = match s {
                            JsString::Inline { .. } => 0,
                            JsString::Flat { text, .. } => text.len(),
                            JsString::Shared { text, .. } => text.len(),
                            JsString::Sliced { .. } | JsString::Cons { .. } => 0,
                        };
                        freed_bytes = freed_bytes.saturating_add(bytes);
                    }
                }
                HeapKind::Symbol => {
                    if let Some(sym) = self.symbols.free(payload_idx) {
                        let bytes = 8 + sym.description.as_ref().map_or(0, String::len);
                        freed_bytes = freed_bytes.saturating_add(bytes);
                    }
                }
                HeapKind::BigInt => {
                    if self.bigints.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(16);
                    }
                }
                HeapKind::NativeFn => {
                    if self.native_fns.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(8);
                    }
                }
                HeapKind::Promise => {
                    if let Some(p) = self.promises.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(p.reactions.len().saturating_mul(24));
                    }
                }
                HeapKind::Map => {
                    if let Some(m) = self.maps.free(payload_idx) {
                        freed_bytes = freed_bytes
                            .saturating_add(m.entries.len().saturating_mul(VALUE_BYTES * 2));
                    }
                }
                HeapKind::Set => {
                    if let Some(s) = self.sets.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(s.entries.len().saturating_mul(VALUE_BYTES));
                    }
                }
                HeapKind::WeakMap => {
                    if let Some(wm) = self.weak_maps.free(payload_idx) {
                        freed_bytes = freed_bytes
                            .saturating_add(wm.entries.len().saturating_mul(WEAK_MAP_ENTRY_BYTES));
                    }
                }
                HeapKind::WeakSet => {
                    if let Some(ws) = self.weak_sets.free(payload_idx) {
                        freed_bytes = freed_bytes
                            .saturating_add(ws.entries.len().saturating_mul(WEAK_SET_ENTRY_BYTES));
                    }
                }
                HeapKind::WeakRef => {
                    if self.weak_refs.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(8);
                    }
                }
                HeapKind::FinalizationRegistry => {
                    if let Some(fr) = self.finalization_registries.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(fr.entries.len().saturating_mul(24));
                    }
                }
                HeapKind::RegExp => {
                    if let Some(re) = self.regexps.free(payload_idx) {
                        freed_bytes = freed_bytes
                            .saturating_add(re.source.len().saturating_add(re.flags.len()));
                    }
                }
                HeapKind::ArrayBuffer => {
                    if let Some(buf) = self.array_buffers.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(buf.data.len());
                    }
                }
                HeapKind::SharedArrayBuffer => {
                    if let Some(buf) = self.shared_array_buffers.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(buf.len());
                    }
                }
                HeapKind::TypedArray => {
                    if self.typed_arrays.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(24);
                    }
                }
                HeapKind::DataView => {
                    if self.data_views.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(24);
                    }
                }
                HeapKind::Generator => {
                    if let Some(g) = self.generators.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(g.regs.len().saturating_mul(VALUE_BYTES));
                    }
                }
                HeapKind::Proxy => {
                    if self.proxies.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(24);
                    }
                }
                HeapKind::Iterator => {
                    if self.iterators.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(32);
                    }
                }
            }
        }
        self.freed_side_bytes = self.freed_side_bytes.saturating_add(freed_bytes);
        self.clear_sparse_for(cell_offset);
    }

    /// Removes `cell_offset` from `payload_index` and frees its payload and sparse maps.
    pub fn free_cell_by_offset(&mut self, cell_offset: u32, kind: u8) {
        let payload_idx = self.payload_index.remove(&cell_offset).unwrap_or(0);
        self.free_cell(cell_offset, kind, payload_idx);
    }

    /// Drops any sparse per-handle metadata attached to `cell_offset`.
    pub fn clear_sparse_for(&mut self, cell_offset: u32) {
        if !self.host_data.is_empty() {
            self.host_data.remove(&cell_offset);
        }
        if !self.embedder_slots.is_empty() {
            self.embedder_slots.remove(&cell_offset);
        }
        if !self.dict_props.is_empty()
            && let Some(dict) = self.dict_props.remove(&cell_offset)
        {
            self.freed_side_bytes = self
                .freed_side_bytes
                .saturating_add(dict.len().saturating_mul(VALUE_BYTES));
        }
        if !self.accessors.is_empty() {
            self.accessors.remove(&cell_offset);
        }
        if !self.sab_max_byte_lengths.is_empty() {
            self.sab_max_byte_lengths.remove(&cell_offset);
        }
        if !self.native_fn_roots.is_empty() {
            self.native_fn_roots.remove(&cell_offset);
        }
    }

    /// Returns the accessor pair for `(cell, slot)`, if present.
    #[inline]
    pub fn get_accessor(&self, cell: u32, slot: u32) -> Option<AccessorPair> {
        self.accessors
            .get(&cell)
            .and_then(|map| map.get(&slot).copied())
    }

    /// Installs or removes the accessor pair for `(cell, slot)`.
    #[inline]
    pub fn put_accessor(&mut self, cell: u32, slot: u32, pair: Option<AccessorPair>) {
        match pair {
            Some(p) => {
                self.accessors.entry(cell).or_default().insert(slot, p);
            }
            None => {
                let remove_entry = if let Some(map) = self.accessors.get_mut(&cell) {
                    map.remove(&slot);
                    map.is_empty()
                } else {
                    false
                };
                if remove_entry {
                    self.accessors.remove(&cell);
                }
            }
        }
    }
}

/// Minimal [`GcHost`] used during non-collecting allocations so lazy sweeping
/// releases side-table payloads of reclaimed cells.
pub struct SweepHost<'a>(pub &'a mut SideTables);

impl GcHost for SweepHost<'_> {
    fn trace_roots(&mut self, _arena: &Arena, _tracer: &mut Tracer<'_>) {}

    fn trace_cell(&mut self, _arena: &Arena, _cell: u32, _kind: u8, _tracer: &mut Tracer<'_>) {}

    fn cell_freed(&mut self, cell: u32, kind: u8) {
        if kind == KIND_SLOTS {
            return;
        }
        self.0.free_cell_by_offset(cell, kind);
    }
}

/// Reconstructs a typed [`Handle`] from an arena cell offset (`0` returns `None`).
#[inline]
pub fn handle_from_cell(gc: &Gc, cell: u32) -> Option<Handle> {
    if cell == 0 || !gc.is_allocated(cell) {
        return None;
    }
    let hk = heap_kind_from_u8(gc.kind(cell))?;
    Some(Handle::new(hk, cell))
}

/// Sets or clears a single [`CellFlags`] bit on `cell`.
#[inline]
pub fn set_cell_flag(gc: &mut Gc, cell: u32, flag: CellFlags, on: bool) {
    let cur = gc.flags(cell);
    let next = if on {
        cur.with(flag)
    } else {
        CellFlags::from_bits(cur.bits() & !flag.bits())
    };
    gc.set_flags(cell, next);
}

/// Reads property slot `slot` from an `Object` arena cell (inline or `KIND_SLOTS` overflow).
#[inline]
pub fn read_obj_slot(gc: &Gc, cell: u32, slot: u32) -> Option<JsValue> {
    let slot_len = gc.read(cell, OBJ_SLOT_LEN_OFFSET) as u32;
    if slot >= slot_len {
        return None;
    }
    if (slot as usize) < INLINE_PROP_SLOTS {
        return Some(JsValue::from_bits(gc.read(cell, OBJ_INLINE_OFFSET + slot)));
    }
    let storage = gc.storage(cell);
    if storage == 0 {
        return None;
    }
    let ov_idx = slot - INLINE_PROP_SLOTS as u32;
    let ov_len = gc.read(storage, SLOTS_LEN_OFFSET) as u32;
    if ov_idx >= ov_len {
        return None;
    }
    Some(JsValue::from_bits(
        gc.read(storage, SLOTS_DATA_OFFSET + ov_idx),
    ))
}

/// Allocates a `KIND_SLOTS` cell with room for at least `cap` values and copies `values` into it.
pub fn alloc_slots_cell(
    gc: &mut Gc,
    tables: &mut SideTables,
    cap: u32,
    values: &[JsValue],
) -> Result<u32, GcError> {
    let mut host = SweepHost(tables);
    let cell = gc.alloc_without_gc(&mut host, slots_cell_words(cap), CellInit::new(KIND_SLOTS))?;
    gc.write_raw(cell, SLOTS_LEN_OFFSET, values.len() as u64);
    for (i, &v) in values.iter().enumerate() {
        gc.write_value(cell, SLOTS_DATA_OFFSET + i as u32, v.to_bits());
    }
    Ok(cell)
}

/// Overwrites an already-initialized slot on an `Object` cell without allocating.
#[inline]
pub fn write_obj_slot_in_place(gc: &mut Gc, cell: u32, slot: u32, val: JsValue) -> bool {
    let slot_len = gc.read(cell, OBJ_SLOT_LEN_OFFSET) as u32;
    if slot >= slot_len {
        return false;
    }
    if (slot as usize) < INLINE_PROP_SLOTS {
        gc.write_value(cell, OBJ_INLINE_OFFSET + slot, val.to_bits());
        return true;
    }
    let storage = gc.storage(cell);
    if storage == 0 {
        return false;
    }
    let ov_idx = slot - INLINE_PROP_SLOTS as u32;
    let ov_len = gc.read(storage, SLOTS_LEN_OFFSET) as u32;
    if ov_idx >= ov_len {
        return false;
    }
    gc.write_value(storage, SLOTS_DATA_OFFSET + ov_idx, val.to_bits());
    true
}

/// Writes property slot `slot` on an `Object` cell, extending `slot_len` and growing
/// the out-of-line `KIND_SLOTS` cell if needed.
pub fn write_obj_slot(
    gc: &mut Gc,
    tables: &mut SideTables,
    cell: u32,
    slot: u32,
    val: JsValue,
) -> Result<(), GcError> {
    let slot_len = gc.read(cell, OBJ_SLOT_LEN_OFFSET) as u32;
    let undef = JsValue::undefined().to_bits();
    if (slot as usize) < INLINE_PROP_SLOTS {
        // Fill any skipped inline slots with `undefined`.
        for i in slot_len..slot {
            gc.write_raw(cell, OBJ_INLINE_OFFSET + i, undef);
        }
        gc.write_value(cell, OBJ_INLINE_OFFSET + slot, val.to_bits());
        if slot >= slot_len {
            gc.write_raw(cell, OBJ_SLOT_LEN_OFFSET, (slot + 1) as u64);
        }
        return Ok(());
    }
    // Fill any skipped inline slots with `undefined`.
    for i in slot_len..(INLINE_PROP_SLOTS as u32) {
        gc.write_raw(cell, OBJ_INLINE_OFFSET + i, undef);
    }
    let ov_idx = slot - INLINE_PROP_SLOTS as u32;
    let storage = gc.storage(cell);
    if storage != 0 {
        let ov_cap = gc
            .cell_words(storage)
            .unwrap_or(0)
            .saturating_sub(SLOTS_DATA_OFFSET);
        if ov_idx < ov_cap {
            let ov_len = gc.read(storage, SLOTS_LEN_OFFSET) as u32;
            for i in ov_len..ov_idx {
                gc.write_raw(storage, SLOTS_DATA_OFFSET + i, undef);
            }
            gc.write_value(storage, SLOTS_DATA_OFFSET + ov_idx, val.to_bits());
            if ov_idx >= ov_len {
                gc.write_raw(storage, SLOTS_LEN_OFFSET, (ov_idx + 1) as u64);
            }
            if slot >= slot_len {
                gc.write_raw(cell, OBJ_SLOT_LEN_OFFSET, (slot + 1) as u64);
            }
            return Ok(());
        }
        // Need to grow the KIND_SLOTS cell.
        let old_len = gc.read(storage, SLOTS_LEN_OFFSET) as u32;
        let new_len = old_len.max(ov_idx + 1);
        let new_cap = new_len.max(ov_cap.saturating_mul(2)).max(4);
        let mut host = SweepHost(tables);
        let new_cell = gc.alloc_without_gc(
            &mut host,
            slots_cell_words(new_cap),
            CellInit::new(KIND_SLOTS),
        )?;
        for i in 0..old_len {
            let bits = gc.read(storage, SLOTS_DATA_OFFSET + i);
            gc.write_value(new_cell, SLOTS_DATA_OFFSET + i, bits);
        }
        for i in old_len..ov_idx {
            gc.write_raw(new_cell, SLOTS_DATA_OFFSET + i, undef);
        }
        gc.write_value(new_cell, SLOTS_DATA_OFFSET + ov_idx, val.to_bits());
        gc.write_raw(new_cell, SLOTS_LEN_OFFSET, new_len as u64);
        gc.set_storage(cell, new_cell);
    } else {
        let new_len = ov_idx + 1;
        let new_cap = new_len.max(4);
        let mut host = SweepHost(tables);
        let new_cell = gc.alloc_without_gc(
            &mut host,
            slots_cell_words(new_cap),
            CellInit::new(KIND_SLOTS),
        )?;
        for i in 0..ov_idx {
            gc.write_raw(new_cell, SLOTS_DATA_OFFSET + i, undef);
        }
        gc.write_value(new_cell, SLOTS_DATA_OFFSET + ov_idx, val.to_bits());
        gc.write_raw(new_cell, SLOTS_LEN_OFFSET, new_len as u64);
        gc.set_storage(cell, new_cell);
    }
    if slot >= slot_len {
        gc.write_raw(cell, OBJ_SLOT_LEN_OFFSET, (slot + 1) as u64);
    }
    Ok(())
}

/// Synchronizes an `Array` arena cell's cached length (`word1.storage`) and element
/// pointer (`ARRAY_DATA_PTR_OFFSET`) from its side-table slice.
#[inline]
pub fn sync_array_cell(gc: &mut Gc, cell: u32, elems: &[JsValue]) {
    let len = elems.len().min(u32::MAX as usize) as u32;
    gc.write_raw(cell, 1, encode_word1(0, len));
    gc.write_raw(cell, ARRAY_DATA_PTR_OFFSET, elems.as_ptr() as usize as u64);
}

/// Synchronizes a `Function` arena cell's [`FN_FLAG_DIRECT`] flag and `word1`
/// (`proto`, `context`) from its closure payload.
#[inline]
pub fn sync_fn_cell(gc: &mut Gc, cell: u32, f: &JsClosure) {
    set_cell_flag(gc, cell, FN_FLAG_DIRECT, fn_is_direct(f));
    gc.write_raw(
        cell,
        1,
        encode_word1(
            f.proto.map_or(0, Handle::index),
            f.context.map_or(0, Handle::index),
        ),
    );
}

/// Computes `(writable_flag, elem_len, data_ptr)` for a typed array view over `bytes`.
#[inline]
fn ta_view_fields(ta: &JsTypedArray, bytes: &[u8], writable_ok: bool) -> (u32, u32, u64) {
    let elem_size = ta.kind.byte_width();
    if ta.byte_offset > bytes.len() {
        return (0, 0, 0);
    }
    let avail = bytes.len() - ta.byte_offset;
    let elem_len = if ta.auto_length {
        Some(avail / elem_size)
    } else {
        ta.length
            .checked_mul(elem_size)
            .filter(|&need| need <= avail)
            .map(|_| ta.length)
    };
    match elem_len {
        Some(n) => {
            let len = n.min(u32::MAX as usize) as u32;
            let ptr = bytes.as_ptr().wrapping_add(ta.byte_offset) as usize as u64;
            (u32::from(writable_ok), len, ptr)
        }
        None => (0, 0, 0),
    }
}

/// Synchronizes a `TypedArray` arena cell's inline header (`shape`, `writable`, `len`)
/// and raw element pointer (`TA_DATA_PTR_OFFSET`) from its backing buffer.
pub fn sync_typed_array_cell(gc: &mut Gc, tables: &SideTables, cell: u32) {
    let payload_idx = gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
    let Some(ta) = tables.typed_arrays.get(payload_idx) else {
        return;
    };
    let tag = ta_fast_tag(ta.kind);
    let buf_cell = ta.buffer.index();
    let (writable, len, data_ptr) = if !gc.is_allocated(buf_cell) {
        (0, 0, 0)
    } else {
        let buf_idx = gc.read(buf_cell, PAYLOAD_INDEX_OFFSET) as u32;
        match heap_kind_from_u8(gc.kind(buf_cell)) {
            Some(HeapKind::ArrayBuffer) => match tables.array_buffers.get(buf_idx) {
                Some(buf)
                    if !buf.detached
                        && buf.max_byte_length.is_none()
                        && buf.on_before_read.is_none() =>
                {
                    ta_view_fields(ta, &buf.data, !buf.immutable)
                }
                _ => (0, 0, 0),
            },
            Some(HeapKind::SharedArrayBuffer) => match tables.shared_array_buffers.get(buf_idx) {
                Some(buf) => ta_view_fields(ta, buf.as_slice(), true),
                None => (0, 0, 0),
            },
            _ => (0, 0, 0),
        }
    };
    gc.set_shape(cell, tag);
    gc.write_raw(cell, 1, encode_word1(writable, len));
    gc.write_raw(cell, TA_DATA_PTR_OFFSET, data_ptr);
}

/// Synchronizes a `String` arena cell's inline header ([`STR_FLAG_ASCII`], `utf16_len`)
/// and cached flat ASCII pointer ([`STR_DATA_PTR_OFFSET`]).
#[inline]
pub fn sync_string_cell(gc: &mut Gc, tables: &SideTables, cell: u32) {
    let payload_idx = gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
    let Some(s) = tables.strings.get(payload_idx) else {
        return;
    };
    set_cell_flag(gc, cell, STR_FLAG_ASCII, s.is_ascii());
    let len = s.utf16_len().min(u32::MAX as usize) as u32;
    gc.write_raw(cell, 1, encode_word1(0, len));
    gc.write_raw(cell, STR_DATA_PTR_OFFSET, str_flat_ascii_ptr(s));
}
