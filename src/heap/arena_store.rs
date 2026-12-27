//! Arena cell word layouts and side-table storage for [`crate::gc::Gc`].
//!
//! Zero `unsafe`. Every arena cell begins with the two-word [`crate::gc::Header`]
//! (words `0..2`). Kind-specific body words start at offset `2`:
//!
//! - **`Object`** (`HeapKind::Object`):
//!   - `word0`: `shape`, `kind`, `state`, `size_class`, `flags` (`EXTENSIBLE`,
//!     `FROZEN`, `IS_PROTOTYPE`, `DICT_MODE`, `HAS_HOST_DATA`, `HOST_COLLECTION`).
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
//!   - `word0`: `shape` = `proto_id`, `flags` (`FN_FLAG_DIRECT`, `HAS_SPARSE_DATA`).
//!   - `word1`: `proto` handle (`0` = null), `storage` = context handle.
//!   - words `2..6`: closure fields, laid out in `heap::fn_cell`.
//!
//! - **All other `HeapKind` payloads**:
//!   - `word0`: `kind = HeapKind::* as u8`.
//!   - word `2`: `u32` payload slot index in the matching [`SlotTable`] on
//!     [`SideTables`].

use super::fn_cell::WithStack;
use super::{
    DictProperties, FAST_META_ARRAY, FAST_META_INLINE_ARRAY, FAST_META_SLOW, FAST_META_TA_F32,
    FAST_META_TA_F64, FAST_META_TA_I8, FAST_META_TA_I16, FAST_META_TA_I32, FAST_META_TA_U8,
    FAST_META_TA_U8C, FAST_META_TA_U16, FAST_META_TA_U32, INLINE_PROP_SLOTS, JsArrayBuffer,
    JsDataView, JsFinalizationRegistry, JsGenerator, JsIterator, JsMap, JsPromise, JsProxy,
    JsRegExp, JsSet, JsString, JsSymbol, JsTypedArray, JsWeakMap, JsWeakRef, JsWeakSet, NativeFnId,
    TypedArrayKind, VALUE_BYTES, WEAK_MAP_ENTRY_BYTES, WEAK_SET_ENTRY_BYTES,
};
use crate::fxhash::FxHashMap;
use crate::gc::header::{HEADER_WORDS, encode_word1};
use crate::gc::{Arena, CellFlags, CellInit, Gc, GcError, GcHost, Tracer};
use crate::property::{AccessorPair, HostCollection, HostData};
use crate::value::{Handle, HeapKind, JsValue};

/// Internal GC cell kind for out-of-line object property slot storage.
///
/// Reserved well outside the `HeapKind` discriminant range (`0..=22`).
pub const KIND_SLOTS: u8 = 250;

pub(super) const NATIVE_FN_SIDE_BYTES: usize = 8;
pub(super) const WEAK_REF_SIDE_BYTES: usize = 8;
pub(super) const FINALIZATION_ENTRY_BYTES: usize = 24;
pub(super) const PROMISE_REACTION_BYTES: usize = 24;
pub(super) const TYPED_ARRAY_SIDE_BYTES: usize = 24;
pub(super) const DATA_VIEW_SIDE_BYTES: usize = 24;
pub(super) const PROXY_SIDE_BYTES: usize = 24;
pub(super) const ITERATOR_SIDE_BYTES: usize = 32;

#[inline]
pub(super) fn array_side_cost(len: usize) -> usize {
    len.saturating_mul(VALUE_BYTES)
}

#[inline]
pub(super) fn dict_side_cost(len: usize) -> usize {
    len.saturating_mul(VALUE_BYTES)
}

#[inline]
pub(super) fn string_side_cost(s: &JsString) -> usize {
    match s {
        JsString::Inline(_) | JsString::Sliced { .. } | JsString::Cons { .. } => 0,
        JsString::Flat { text, .. } => text.len(),
        JsString::Shared { text, .. } => text.len(),
        JsString::Utf16 { units } => units.len().saturating_mul(2),
    }
}

#[inline]
pub(super) fn symbol_side_cost(sym: &JsSymbol) -> usize {
    8 + sym.description.as_ref().map_or(0, String::len)
}

#[inline]
pub(super) fn promise_side_cost(reactions_len: usize) -> usize {
    reactions_len.saturating_mul(PROMISE_REACTION_BYTES)
}

#[inline]
pub(super) fn map_side_cost(len: usize) -> usize {
    len.saturating_mul(VALUE_BYTES * 2)
}

#[inline]
pub(super) fn set_side_cost(len: usize) -> usize {
    len.saturating_mul(VALUE_BYTES)
}

#[inline]
pub(super) fn weak_map_side_cost(len: usize) -> usize {
    len.saturating_mul(WEAK_MAP_ENTRY_BYTES)
}

#[inline]
pub(super) fn weak_set_side_cost(len: usize) -> usize {
    len.saturating_mul(WEAK_SET_ENTRY_BYTES)
}

#[inline]
pub(super) fn finalization_side_cost(len: usize) -> usize {
    len.saturating_mul(FINALIZATION_ENTRY_BYTES)
}

#[inline]
pub(super) fn regexp_side_cost(re: &JsRegExp) -> usize {
    re.source.len().saturating_add(re.flags.len())
}

#[inline]
pub(super) fn generator_side_cost(regs_len: usize) -> usize {
    regs_len.saturating_mul(VALUE_BYTES)
}

#[inline]
pub(super) fn large_bigint_side_cost(limbs_len: usize) -> usize {
    limbs_len.saturating_mul(8)
}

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

/// Total word size of a `Function` arena cell (header plus the closure fields).
pub const FN_CELL_WORDS: u32 = HEADER_WORDS + 4;

/// Body word offset of the cached raw element data pointer (`u64`) on a `TypedArray` cell.
pub const TA_DATA_PTR_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of a `TypedArray` arena cell (`header + payload_idx + data_ptr`).
pub const TA_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Body word offset of the cached element slice pointer (`u64`) on an `Array` cell.
pub const ARRAY_DATA_PTR_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of an `Array` arena cell (`header + payload_idx + data_ptr`).
pub const ARRAY_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Maximum number of elements stored inline in an `Array` arena cell.
pub const INLINE_ARRAY_CAP: usize = 8;

/// Header flag on `HeapKind::Array` cells indicating elements live inline in
/// words `HEADER_WORDS .. HEADER_WORDS + cap` instead of a [`SideTables::arrays`] `Vec`.
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on array cells.
pub const ARRAY_FLAG_INLINE: CellFlags = CellFlags::HAS_ELEMENTS;

/// Total word size for an inline `Array` cell holding up to `len` elements
/// (at least 4 words so size class 0 holds 2 inline elements).
#[inline]
pub const fn inline_array_cell_words(len: u32) -> u32 {
    let cap = if len < 2 { 2 } else { len };
    HEADER_WORDS + cap
}

/// Returns the inline element capacity of the array cell at `cell`.
#[inline]
pub fn inline_array_cap(gc: &Gc, cell: u32) -> usize {
    gc.cell_words(cell)
        .map_or(0, |w| w.saturating_sub(HEADER_WORDS) as usize)
}

const _: () = assert!(
    std::mem::size_of::<JsValue>() == std::mem::size_of::<u64>()
        && std::mem::align_of::<JsValue>() == std::mem::align_of::<u64>()
);

/// Returns a slice of the live elements stored inline in `cell`.
#[inline]
#[allow(unsafe_code)]
pub fn inline_array_slice(gc: &Gc, cell: u32) -> &[JsValue] {
    let len = gc.storage(cell);
    let words = gc.slice(cell, HEADER_WORDS, len);
    // SAFETY: `JsValue` is `#[repr(transparent)]` over `u64` (verified by const assert above).
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<JsValue>(), words.len()) }
}

/// Returns a mutable slice of the live elements stored inline in `cell`.
#[inline]
#[allow(unsafe_code)]
pub fn inline_array_slice_mut(gc: &mut Gc, cell: u32) -> &mut [JsValue] {
    let len = gc.storage(cell);
    let words = gc.slice_mut(cell, HEADER_WORDS, len);
    // SAFETY: `JsValue` is `#[repr(transparent)]` over `u64` (verified by const assert above).
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<JsValue>(), words.len()) }
}

/// Promotes an inline `Array` cell to a [`SideTables::arrays`] `Vec` payload.
///
/// Clears [`ARRAY_FLAG_INLINE`], preserves `FAST_META_SLOW` if already demoted,
/// otherwise updates `word0.shape` to `FAST_META_ARRAY`, writes the new slot index
/// and cached `data_ptr`, and returns the slot index.
pub fn promote_inline_array(gc: &mut Gc, tables: &mut SideTables, cell: u32) -> u32 {
    debug_assert_eq!(gc.kind(cell), HeapKind::Array as u8);
    let len = gc.storage(cell) as usize;
    let cap = inline_array_cap(gc, cell);
    let mut vec = tables.free_array_vecs.pop().unwrap_or_default();
    vec.clear();
    vec.reserve(len);
    for i in 0..len {
        let bits = gc.read(cell, HEADER_WORDS + i as u32);
        vec.push(JsValue::from_bits(bits));
    }
    for i in 0..cap {
        gc.write_raw(cell, HEADER_WORDS + i as u32, 0);
    }
    let idx = tables.arrays.alloc(vec);
    let flags = gc.flags(cell).without(ARRAY_FLAG_INLINE);
    gc.set_flags(cell, flags);
    if gc.shape(cell) == FAST_META_INLINE_ARRAY {
        gc.set_shape(cell, FAST_META_ARRAY);
    }
    gc.write_raw(cell, PAYLOAD_INDEX_OFFSET, idx as u64);
    if let Some(elems) = tables.arrays.get(idx) {
        sync_array_cell(gc, cell, elems);
    }
    idx
}

/// Header flag on `HeapKind::Object` cells marking an attached [`HostCollection`].
/// Dedicated bit 7 ([`CellFlags::HOST_COLLECTION`]), never shared with iteration watching.
pub const OBJ_FLAG_HOST_COLLECTION: CellFlags = CellFlags::HOST_COLLECTION;

/// Header flag on `HeapKind::Object` cells marking a [`HostCollection`] with
/// Web IDL `[LegacyOverrideBuiltIns]`, where supported named properties win over
/// own expando properties and inherited prototype properties.
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on `Object` cells.
pub const OBJ_FLAG_HOST_COLLECTION_OVERRIDE: CellFlags = CellFlags::HAS_ELEMENTS;

/// Header flag on `HeapKind::TypedArray` cells indicating the backing buffer is writable
/// (not detached, not resizable, no `on_before_read`, not immutable).
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on typed array cells.
pub const TA_FLAG_WRITABLE: CellFlags = CellFlags::HAS_ELEMENTS;

/// Header flag on `HeapKind::String` cells indicating all bytes are ASCII (`< 0x80`).
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on string cells.
pub const STR_FLAG_ASCII: CellFlags = CellFlags::HAS_ELEMENTS;

/// Header flag on `HeapKind::String` cells indicating `STR_DATA_PTR_OFFSET` holds
/// packed little-endian ASCII bytes (zero-padded) instead of a pointer: 1..=8 bytes in
/// a 4-word [`STR_CELL_WORDS`] cell, or 9..=30 bytes across 4 words in a 7-word
/// [`STR_INLINE_CELL_WORDS`] cell.
/// Repurposes [`CellFlags::DICT_MODE`], which is unused on string cells.
pub const STR_FLAG_PACKED_ASCII: CellFlags = CellFlags::DICT_MODE;

/// Body word offset on a `String` cell holding either packed ASCII bytes
/// (when [`STR_FLAG_PACKED_ASCII`] is set) or a cached flat ASCII pointer (`u64`).
pub const STR_DATA_PTR_OFFSET: u32 = HEADER_WORDS + 1;

/// Total word size of a `String` arena cell (`header + payload_idx + flat_ascii_ptr`).
pub const STR_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Total word size of a `String` arena cell with 9..=30 inline ASCII bytes
/// (`header + payload_idx + 4 inline byte words`).
pub const STR_INLINE_CELL_WORDS: u32 = HEADER_WORDS + 5;

/// Body word offset of the low 64 bits of an inline `BigInt` (`i128`) cell.
pub const BIGINT_LO_OFFSET: u32 = HEADER_WORDS;

/// Body word offset of the high 64 bits of an inline `BigInt` (`i128`) cell.
pub const BIGINT_HI_OFFSET: u32 = HEADER_WORDS + 1;

/// Header flag on `HeapKind::BigInt` cells marking a large value stored in
/// [`SideTables::large_bigint_cells`] instead of inline words `2..4`.
/// Repurposes [`CellFlags::HAS_ELEMENTS`], which is unused on `BigInt` cells.
pub const BIGINT_FLAG_LARGE: CellFlags = CellFlags::HAS_ELEMENTS;

/// Total word size of an inline `BigInt` (`i128`) arena cell (`header + lo + hi`).
pub const BIGINT_CELL_WORDS: u32 = HEADER_WORDS + 2;

/// Packs `1..=8` ASCII bytes into a zero-padded little-endian `u64`.
#[inline]
fn pack_short_ascii(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(buf)
}

/// Packs `1..=30` ASCII bytes into four zero-padded little-endian `u64` words.
#[inline]
pub fn pack_inline_ascii_words(bytes: &[u8]) -> [u64; 4] {
    let mut buf = [0u8; 32];
    let len = bytes.len().min(32);
    buf[..len].copy_from_slice(&bytes[..len]);
    [
        u64::from_le_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]),
        u64::from_le_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]),
        u64::from_le_bytes([
            buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
        ]),
        u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]),
    ]
}

/// Returns `(word, is_packed_ascii)` for a `String` cell's `STR_DATA_PTR_OFFSET` word.
#[inline]
pub fn str_cell_data_word(s: &JsString) -> (u64, bool) {
    let slice: Option<&[u8]> = match s {
        JsString::Inline(inline) if s.is_ascii() => Some(inline.as_str().as_bytes()),
        JsString::Flat {
            text,
            is_ascii: true,
            ..
        } => Some(text.as_bytes()),
        JsString::Shared {
            text,
            is_ascii: true,
            ..
        } => Some(text.as_bytes()),
        JsString::Sliced {
            parent,
            byte_start,
            byte_len,
            is_ascii: true,
            ..
        } => {
            let start = *byte_start as usize;
            let end = start + *byte_len as usize;
            parent.get(start..end).map(str::as_bytes)
        }
        _ => None,
    };
    if let Some(bytes) = slice {
        if !bytes.is_empty() && bytes.len() <= 8 {
            return (pack_short_ascii(bytes), true);
        }
        if matches!(s, JsString::Inline(_)) {
            if !bytes.is_empty() && bytes.len() <= 30 {
                return (pack_short_ascii(&bytes[..8]), true);
            }
        } else {
            return (bytes.as_ptr() as usize as u64, false);
        }
    }
    (0, false)
}

#[inline]
pub fn str_flat_ascii_ptr(s: &JsString) -> u64 {
    str_cell_data_word(s).0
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
        TypedArrayKind::Int8 => FAST_META_TA_I8,
        TypedArrayKind::Float16 | TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => {
            FAST_META_SLOW
        }
    }
}

/// Maximum number of recycled array element vectors kept in [`SideTables::free_array_vecs`].
const MAX_FREE_ARRAY_VECS: usize = 64;

/// Maximum number of recycled `JsMap` payloads kept in [`SideTables::free_maps`].
pub(super) const MAX_FREE_MAPS: usize = 32;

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

    /// Iterates over all occupied payloads in this slot table.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.entries.iter().filter_map(Option::as_ref)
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
    /// Sparse captured `with` stacks of closures (keyed by cell offset).
    pub with_stacks: FxHashMap<u32, WithStack>,
    /// Sparse captured active constructor handle for arrow functions inside derived constructors.
    pub active_fns: FxHashMap<u32, Handle>,
    /// Sparse per-closure script evaluation IDs for tagged template identity (keyed by cell offset).
    pub fn_eval_ids: FxHashMap<u32, u64>,
    /// Sparse per-closure owning realm IDs (keyed by cell offset; omitted for `RealmId::ROOT`).
    pub(crate) fn_realms: FxHashMap<u32, crate::vm::RealmId>,
    /// String payloads (`HeapKind::String`).
    pub strings: SlotTable<JsString>,
    /// Symbol payloads (`HeapKind::Symbol`).
    pub symbols: SlotTable<JsSymbol>,
    /// Native function id payloads (`HeapKind::NativeFn`).
    pub native_fns: SlotTable<NativeFnId>,
    /// Promise payloads (`HeapKind::Promise`).
    pub promises: SlotTable<JsPromise>,
    /// Map payloads (`HeapKind::Map`).
    pub maps: SlotTable<JsMap>,
    /// Recycled empty `JsMap` payloads (capped at [`MAX_FREE_MAPS`]).
    pub free_maps: Vec<JsMap>,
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

    /// Sparse embedder host data attached to ordinary objects (keyed by cell offset).
    pub host_data: FxHashMap<u32, Box<dyn HostData>>,
    /// Sparse embedder host collections attached to ordinary objects (keyed by cell offset).
    pub(crate) host_collections: FxHashMap<u32, std::rc::Rc<dyn HostCollection>>,
    /// Embedder internal slots, one per arena word, indexed by cell offset.
    /// `None` until the first use. A freed cell's slot reads 0.
    pub embedder_slots: Option<Box<[u64]>>,
    /// Sparse dictionary property storage for dict-mode objects (keyed by cell offset).
    pub dict_props: FxHashMap<u32, Box<DictProperties>>,
    /// Sparse accessor getter/setter pairs keyed by `(cell_offset -> slot -> AccessorPair)`.
    pub accessors: FxHashMap<u32, Box<FxHashMap<u32, AccessorPair>>>,
    /// Sparse `[[ArrayBufferMaxByteLength]]` for growable `SharedArrayBuffer`s.
    pub sab_max_byte_lengths: FxHashMap<u32, usize>,
    /// Sparse GC root arrays attached to `NativeFn` cells.
    pub native_fn_roots: FxHashMap<u32, Box<[JsValue]>>,
    /// Arbitrary-precision `BigInt` payloads outside `i128` (keyed by cell offset).
    pub large_bigint_cells: FxHashMap<u32, crate::bigint::LargeBigInt>,

    /// Accumulated side-table payload bytes freed since the last drain.
    pub freed_side_bytes: usize,
}

impl std::fmt::Debug for SideTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SideTables").finish()
    }
}

impl SideTables {
    /// Creates empty side tables.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drains and returns the accumulated side-table payload bytes freed since the last call.
    #[inline]
    pub fn take_freed_side_bytes(&mut self) -> usize {
        std::mem::take(&mut self.freed_side_bytes)
    }

    /// Recomputes the exact sum of side-table bytes across all live payloads.
    pub fn total_side_bytes(&self) -> usize {
        let mut total = 0usize;
        for elems in self.arrays.iter() {
            total = total.saturating_add(array_side_cost(elems.len()));
        }
        for s in self.strings.iter() {
            total = total.saturating_add(string_side_cost(s));
        }
        for sym in self.symbols.iter() {
            total = total.saturating_add(symbol_side_cost(sym));
        }
        for _ in self.native_fns.iter() {
            total = total.saturating_add(NATIVE_FN_SIDE_BYTES);
        }
        for p in self.promises.iter() {
            total = total.saturating_add(promise_side_cost(p.reactions.len()));
        }
        for m in self.maps.iter() {
            total = total.saturating_add(map_side_cost(m.entries.len()));
        }
        for s in self.sets.iter() {
            total = total.saturating_add(set_side_cost(s.entries.len()));
        }
        for wm in self.weak_maps.iter() {
            total = total.saturating_add(weak_map_side_cost(wm.entries.len()));
        }
        for ws in self.weak_sets.iter() {
            total = total.saturating_add(weak_set_side_cost(ws.entries.len()));
        }
        for _ in self.weak_refs.iter() {
            total = total.saturating_add(WEAK_REF_SIDE_BYTES);
        }
        for fr in self.finalization_registries.iter() {
            total = total.saturating_add(finalization_side_cost(fr.entries.len()));
        }
        for re in self.regexps.iter() {
            total = total.saturating_add(regexp_side_cost(re));
        }
        for buf in self.array_buffers.iter() {
            total = total.saturating_add(buf.data.len());
        }
        for buf in self.shared_array_buffers.iter() {
            total = total.saturating_add(buf.len());
        }
        for _ in self.typed_arrays.iter() {
            total = total.saturating_add(TYPED_ARRAY_SIDE_BYTES);
        }
        for _ in self.data_views.iter() {
            total = total.saturating_add(DATA_VIEW_SIDE_BYTES);
        }
        for g in self.generators.iter() {
            total = total.saturating_add(generator_side_cost(g.regs.len()));
        }
        for _ in self.proxies.iter() {
            total = total.saturating_add(PROXY_SIDE_BYTES);
        }
        for _ in self.iterators.iter() {
            total = total.saturating_add(ITERATOR_SIDE_BYTES);
        }
        for dict in self.dict_props.values() {
            total = total.saturating_add(dict_side_cost(dict.len()));
        }
        for stack in self.with_stacks.values() {
            total = total.saturating_add(stack.charged);
        }
        for b in self.large_bigint_cells.values() {
            total = total.saturating_add(large_bigint_side_cost(b.limbs.len()));
        }
        total
    }

    /// Releases the side-table payload and all sparse per-handle maps for a freed cell.
    ///
    /// Called from [`crate::gc::GcHost::cell_freed`].
    #[inline]
    pub fn free_cell(&mut self, cell_offset: u32, kind: u8, flags: CellFlags, payload_idx: u32) {
        // Read first: writing 0 would commit an untouched page.
        if let Some(slot) = self
            .embedder_slots
            .as_mut()
            .and_then(|slots| slots.get_mut(cell_offset as usize))
            && *slot != 0
        {
            *slot = 0;
        }
        const SPARSE_CELL_FLAGS: u8 = CellFlags::HAS_SPARSE_DATA.bits()
            | CellFlags::DICT_MODE.bits()
            | CellFlags::HAS_HOST_DATA.bits()
            | CellFlags::HOST_COLLECTION.bits();
        let mut freed_bytes = 0usize;
        let mut maybe_sparse = flags.bits() & SPARSE_CELL_FLAGS != 0;
        if let Some(hk) = heap_kind_from_u8(kind) {
            match hk {
                // Fields live in the arena. Sparse entries are dropped below.
                HeapKind::Object | HeapKind::Context => {}
                HeapKind::Function => {
                    if !self.fn_realms.is_empty() {
                        self.fn_realms.remove(&cell_offset);
                    }
                }
                HeapKind::String => {
                    if let Some(s) = self.strings.free(payload_idx) {
                        let cost = string_side_cost(&s);
                        if cost != 0 {
                            freed_bytes = freed_bytes.saturating_add(cost);
                        }
                    }
                    maybe_sparse = false;
                }
                HeapKind::Array => {
                    if !flags.contains(ARRAY_FLAG_INLINE)
                        && let Some(mut elems) = self.arrays.free(payload_idx)
                    {
                        freed_bytes = freed_bytes.saturating_add(array_side_cost(elems.len()));
                        if self.free_array_vecs.len() < MAX_FREE_ARRAY_VECS
                            && elems.capacity() >= 2
                            && elems.capacity() <= 16
                        {
                            elems.clear();
                            self.free_array_vecs.push(elems);
                        }
                    }
                }
                HeapKind::BigInt => {
                    if !self.large_bigint_cells.is_empty()
                        && let Some(b) = self.large_bigint_cells.remove(&cell_offset)
                    {
                        freed_bytes =
                            freed_bytes.saturating_add(large_bigint_side_cost(b.limbs.len()));
                    }
                }
                HeapKind::Symbol => {
                    if let Some(sym) = self.symbols.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(symbol_side_cost(&sym));
                    }
                    maybe_sparse = false;
                }
                HeapKind::NativeFn => {
                    if self.native_fns.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(NATIVE_FN_SIDE_BYTES);
                    }
                    if !self.native_fn_roots.is_empty() {
                        self.native_fn_roots.remove(&cell_offset);
                    }
                }
                HeapKind::Promise => {
                    if let Some(p) = self.promises.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(promise_side_cost(p.reactions.len()));
                    }
                }
                HeapKind::Map => {
                    if let Some(mut m) = self.maps.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(map_side_cost(m.entries.len()));
                        if self.free_maps.len() < MAX_FREE_MAPS {
                            m.clear();
                            self.free_maps.push(m);
                        }
                    }
                }
                HeapKind::Set => {
                    if let Some(s) = self.sets.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(set_side_cost(s.entries.len()));
                    }
                }
                HeapKind::WeakMap => {
                    if let Some(wm) = self.weak_maps.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(weak_map_side_cost(wm.entries.len()));
                    }
                }
                HeapKind::WeakSet => {
                    if let Some(ws) = self.weak_sets.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(weak_set_side_cost(ws.entries.len()));
                    }
                }
                HeapKind::WeakRef => {
                    if self.weak_refs.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(WEAK_REF_SIDE_BYTES);
                    }
                }
                HeapKind::FinalizationRegistry => {
                    if let Some(fr) = self.finalization_registries.free(payload_idx) {
                        freed_bytes =
                            freed_bytes.saturating_add(finalization_side_cost(fr.entries.len()));
                    }
                }
                HeapKind::RegExp => {
                    if let Some(re) = self.regexps.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(regexp_side_cost(&re));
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
                    if !self.sab_max_byte_lengths.is_empty() {
                        self.sab_max_byte_lengths.remove(&cell_offset);
                    }
                }
                HeapKind::TypedArray => {
                    if self.typed_arrays.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(TYPED_ARRAY_SIDE_BYTES);
                    }
                }
                HeapKind::DataView => {
                    if self.data_views.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(DATA_VIEW_SIDE_BYTES);
                    }
                }
                HeapKind::Generator => {
                    if let Some(g) = self.generators.free(payload_idx) {
                        freed_bytes = freed_bytes.saturating_add(generator_side_cost(g.regs.len()));
                    }
                }
                HeapKind::Proxy => {
                    if self.proxies.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(PROXY_SIDE_BYTES);
                    }
                }
                HeapKind::Iterator => {
                    if self.iterators.free(payload_idx).is_some() {
                        freed_bytes = freed_bytes.saturating_add(ITERATOR_SIDE_BYTES);
                    }
                }
            }
        }
        if freed_bytes != 0 {
            self.freed_side_bytes = self.freed_side_bytes.saturating_add(freed_bytes);
        }
        if maybe_sparse {
            self.clear_sparse_for(cell_offset);
        }
    }

    /// Returns the embedder slots, allocating `words` zeroed slots on first use.
    ///
    /// The zeroed allocation commits pages only on first write, and never moves.
    pub fn embedder_slots_mut(&mut self, words: usize) -> &mut [u64] {
        self.embedder_slots
            .get_or_insert_with(|| vec![0u64; words].into_boxed_slice())
    }

    /// Returns `true` if the sweeper must report a dead cell with this header.
    ///
    /// Fast host functions write embedder slots without flagging the cell, so
    /// every handle-bearing cell is reported once the slots exist.
    #[inline]
    pub fn needs_release(&self, kind: u8, flags: CellFlags) -> bool {
        owns_side_data(kind, flags) || (self.embedder_slots.is_some() && kind != KIND_SLOTS)
    }

    /// Drops any sparse per-handle metadata attached to `cell_offset`.
    #[inline]
    pub fn clear_sparse_for(&mut self, cell_offset: u32) {
        if !self.host_data.is_empty() {
            self.host_data.remove(&cell_offset);
        }
        if !self.host_collections.is_empty() {
            self.host_collections.remove(&cell_offset);
        }
        if !self.dict_props.is_empty()
            && let Some(dict) = self.dict_props.remove(&cell_offset)
        {
            self.freed_side_bytes = self
                .freed_side_bytes
                .saturating_add(dict_side_cost(dict.len()));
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
        if !self.with_stacks.is_empty()
            && let Some(stack) = self.with_stacks.remove(&cell_offset)
        {
            self.freed_side_bytes = self.freed_side_bytes.saturating_add(stack.charged);
        }
        if !self.active_fns.is_empty() {
            self.active_fns.remove(&cell_offset);
        }
        if !self.fn_eval_ids.is_empty() {
            self.fn_eval_ids.remove(&cell_offset);
        }
        if !self.fn_realms.is_empty() {
            self.fn_realms.remove(&cell_offset);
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
    ///
    /// Installing flags the cell so the sweeper releases the entry.
    #[inline]
    pub fn put_accessor(&mut self, gc: &mut Gc, cell: u32, slot: u32, pair: Option<AccessorPair>) {
        match pair {
            Some(p) => {
                set_cell_flag(gc, cell, CellFlags::HAS_SPARSE_DATA, true);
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

/// Returns `true` if a cell with this header can own data outside the arena.
///
/// Objects, contexts, `BigInt`s, closures and slot bags own none unless a flag
/// says so. Every other kind has a side-table payload.
#[inline]
pub const fn owns_side_data(kind: u8, flags: CellFlags) -> bool {
    if kind == KIND_SLOTS {
        return false;
    }
    if matches!(heap_kind_from_u8(kind), Some(HeapKind::Array)) && flags.contains(ARRAY_FLAG_INLINE)
    {
        return flags.contains(CellFlags::HAS_SPARSE_DATA);
    }
    if matches!(
        heap_kind_from_u8(kind),
        Some(HeapKind::Object | HeapKind::Context | HeapKind::BigInt | HeapKind::Function)
    ) {
        let sparse = CellFlags::HAS_SPARSE_DATA.bits()
            | CellFlags::DICT_MODE.bits()
            | CellFlags::HAS_HOST_DATA.bits()
            | CellFlags::HOST_COLLECTION.bits()
            | if matches!(heap_kind_from_u8(kind), Some(HeapKind::BigInt)) {
                BIGINT_FLAG_LARGE.bits()
            } else {
                0
            };
        return flags.bits() & sparse != 0;
    }
    true
}

/// Minimal [`GcHost`] used during non-collecting allocations so lazy sweeping
/// releases side-table payloads of reclaimed cells.
pub struct SweepHost<'a>(pub &'a mut SideTables);

impl GcHost for SweepHost<'_> {
    fn trace_roots(&mut self, _arena: &Arena, _tracer: &mut Tracer<'_>) {}

    fn trace_cell(&mut self, _arena: &Arena, _cell: u32, _kind: u8, _tracer: &mut Tracer<'_>) {}

    #[inline]
    fn needs_free_callback(&self, kind: u8, flags: CellFlags) -> bool {
        self.0.needs_release(kind, flags)
    }

    #[inline]
    fn cell_freed(&mut self, cell: u32, kind: u8, flags: CellFlags, payload_word: u64) {
        if kind == KIND_SLOTS {
            return;
        }
        self.0.free_cell(cell, kind, flags, payload_word as u32);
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

#[inline]
const fn encode_slots_len_cap(len: u32, cap: u32) -> u64 {
    ((cap as u64) << 32) | (len as u64)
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
    let actual_cap = gc
        .cell_words(cell)
        .unwrap_or(0)
        .saturating_sub(SLOTS_DATA_OFFSET);
    gc.write_raw(
        cell,
        SLOTS_LEN_OFFSET,
        encode_slots_len_cap(values.len() as u32, actual_cap),
    );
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
                gc.write_raw(
                    storage,
                    SLOTS_LEN_OFFSET,
                    encode_slots_len_cap(ov_idx + 1, ov_cap),
                );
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
        let actual_cap = gc
            .cell_words(new_cell)
            .unwrap_or(0)
            .saturating_sub(SLOTS_DATA_OFFSET);
        gc.write_raw(
            new_cell,
            SLOTS_LEN_OFFSET,
            encode_slots_len_cap(new_len, actual_cap),
        );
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
        let actual_cap = gc
            .cell_words(new_cell)
            .unwrap_or(0)
            .saturating_sub(SLOTS_DATA_OFFSET);
        gc.write_raw(
            new_cell,
            SLOTS_LEN_OFFSET,
            encode_slots_len_cap(new_len, actual_cap),
        );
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
    debug_assert_eq!(gc.kind(cell), HeapKind::Array as u8);
    let len = elems.len().min(u32::MAX as usize) as u32;
    gc.set_storage_raw(cell, len);
    gc.write_raw(cell, ARRAY_DATA_PTR_OFFSET, elems.as_ptr() as usize as u64);
}

/// Returns `true` if the fields cached in the cell at `cell` match its payload.
///
/// JIT code reads the cached lengths, pointers and flags. Every payload mutation
/// that changes one must run the matching `sync_*_cell`. Debug assertions call
/// this on payload access.
pub fn cache_is_current(gc: &Gc, tables: &SideTables, cell: u32) -> bool {
    let payload_idx = gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
    match heap_kind_from_u8(gc.kind(cell)) {
        Some(HeapKind::Array) => {
            if gc.flags(cell).contains(ARRAY_FLAG_INLINE) {
                gc.storage(cell) as usize <= inline_array_cap(gc, cell)
            } else {
                tables.arrays.get(payload_idx).is_none_or(|elems| {
                    let len = elems.len().min(u32::MAX as usize) as u32;
                    gc.storage(cell) == len
                        && gc.read(cell, ARRAY_DATA_PTR_OFFSET) == elems.as_ptr() as usize as u64
                })
            }
        }
        Some(HeapKind::String) => tables.strings.get(payload_idx).is_none_or(|s| {
            let len = s.utf16_len().min(u32::MAX as usize) as u32;
            gc.flags(cell).contains(STR_FLAG_ASCII) == s.is_ascii()
                && gc.storage(cell) == len
                && gc.read(cell, STR_DATA_PTR_OFFSET) == str_flat_ascii_ptr(s)
        }),
        Some(HeapKind::TypedArray) => tables.typed_arrays.get(payload_idx).is_none_or(|ta| {
            let (writable, len, data_ptr) = ta_cached_fields(gc, tables, ta);
            gc.shape(cell) == ta_fast_tag(ta.kind)
                && gc.flags(cell).contains(TA_FLAG_WRITABLE) == (writable != 0)
                && gc.storage(cell) == len
                && gc.read(cell, TA_DATA_PTR_OFFSET) == data_ptr
        }),
        _ => true,
    }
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
    debug_assert_eq!(gc.kind(cell), HeapKind::TypedArray as u8);
    let payload_idx = gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
    let Some(ta) = tables.typed_arrays.get(payload_idx) else {
        return;
    };
    let tag = ta_fast_tag(ta.kind);
    let (writable, len, data_ptr) = ta_cached_fields(gc, tables, ta);
    if gc.shape(cell) != FAST_META_SLOW {
        gc.set_shape(cell, tag);
    }
    set_cell_flag(gc, cell, TA_FLAG_WRITABLE, writable != 0);
    gc.set_storage_raw(cell, len);
    gc.write_raw(cell, TA_DATA_PTR_OFFSET, data_ptr);
}

/// Computes the fields a `TypedArray` cell caches from its backing buffer.
/// All zero sends JIT code to the slow path.
fn ta_cached_fields(gc: &Gc, tables: &SideTables, ta: &JsTypedArray) -> (u32, u32, u64) {
    let buf_cell = ta.buffer.index();
    if !gc.is_allocated(buf_cell) {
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
    }
}

/// Synchronizes a `String` arena cell's inline header ([`STR_FLAG_ASCII`], `utf16_len`)
/// and cached flat ASCII pointer ([`STR_DATA_PTR_OFFSET`]).
#[inline]
pub fn sync_string_cell(gc: &mut Gc, tables: &SideTables, cell: u32) {
    debug_assert_eq!(gc.kind(cell), HeapKind::String as u8);
    let payload_idx = gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
    let Some(s) = tables.strings.get(payload_idx) else {
        return;
    };
    let (data_word, is_packed) = str_cell_data_word(s);
    set_cell_flag(gc, cell, STR_FLAG_ASCII, s.is_ascii());
    set_cell_flag(gc, cell, STR_FLAG_PACKED_ASCII, is_packed);
    let len = s.utf16_len().min(u32::MAX as usize) as u32;
    gc.write_raw(cell, 1, encode_word1(gc.proto(cell), len));
    gc.write_raw(cell, STR_DATA_PTR_OFFSET, data_word);
}
