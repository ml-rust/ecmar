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
use crate::gc::{CellFlags, CellInit, Collection, Gc, GcConfig};
use crate::property::{
    AccessorPair, HostCollection, HostData, PropertyAttributes, PropertyDescriptor, PropertyKind,
};
use crate::shape::{ShapeId, ShapeTable, SlotAttrs};
use crate::value::{Handle, HeapKind, JsValue};

pub(crate) mod arena_store;
/// Arena words of an ordinary object cell, read by JIT inline allocation.
#[cfg(feature = "jit")]
pub(crate) const OBJ_CELL_WORDS: u32 = arena_store::OBJ_CELL_WORDS;
#[cfg(feature = "jit")]
pub(crate) use arena_store::TA_FLAG_WRITABLE;
mod fn_cell;
#[cfg(feature = "jit")]
pub(crate) use fn_cell::{
    FN_BOUND_NEW_TARGET_OFFSET, FN_BOUND_THIS_OFFSET, FN_PROPS_OFFSET, FN_PROTOTYPE_OFFSET,
    FN_STATE_ARROW_MASK, FN_STATE_BOUND_THIS, FN_STATE_HAS_EVAL_ID, FN_STATE_LAZY_PROTO,
    FN_STATE_OFFSET, FN_STATE_REALM_SHIFT, FN_SUPER_CTOR_OFFSET,
};
mod host;
pub(crate) use host::{CellEdgeVisitor, EdgeDesc, RangeKind, cell_kind_name, visit_cell_edges};
pub use host::{RetainEdge, RetainEdgeKind, format_retaining_path};
mod view;

#[allow(unused_imports)]
pub(crate) use arena_store::{
    ARRAY_CELL_WORDS, ARRAY_DATA_PTR_OFFSET, ARRAY_FLAG_INLINE, FN_CELL_WORDS, FN_FLAG_DIRECT,
    INLINE_ARRAY_CAP, LargeString, MAX_ARENA_ASCII_BYTES, MAX_ARENA_UTF8_BYTES,
    MAX_ARENA_UTF16_UNITS, PAYLOAD_INDEX_OFFSET, PROXY_CELL_WORDS, PROXY_HANDLER_OFFSET,
    PROXY_TARGET_OFFSET, STR_ENC_ASCII, STR_ENC_UTF8, STR_ENC_UTF16, STR_FLAG_ASCII,
    STR_FLAG_LARGE, STR_FLAG_LONE_SURROGATE, STR_KIND_FLAT_ASCII, STR_KIND_FLAT_UTF8,
    STR_KIND_FLAT_UTF16, STR_KIND_LARGE_FLAT, STR_KIND_MASK, STR_KIND_PART, STR_KIND_ROPE,
    STR_LARGE_CELL_WORDS, STR_PART_CELL_WORDS, STR_ROPE_CELL_WORDS, STR_WORD2_OFFSET,
    STR_WORD3_OFFSET, TA_CELL_WORDS, TA_DATA_PTR_OFFSET, inline_array_cell_words, str_kind,
    ta_fast_tag,
};
#[cfg(feature = "jit")]
#[allow(unused_imports)]
pub(crate) use arena_store::{
    STR_FLAT_DATA_BYTE_OFFSET, STR_HASH_BYTE_OFFSET, STR_UTF16_LEN_BYTE_OFFSET,
};
pub use view::{
    ArrayView, ArrayViewMut, CellMut, CellRef, CtxView, CtxViewMut, FnView, FnViewMut, ObjView,
    ObjViewMut,
};

/// Minimum combined byte length before concatenation allocates a lazy [`JsString::Cons`] rope node.
pub const CONS_MIN_BYTES: usize = INLINE_STR_MAX_BYTES + 1;

/// Maximum UTF-8 byte length stored inline inside [`JsString::Inline`] without a heap allocation.
pub const INLINE_STR_MAX_BYTES: usize = 30;

/// Maximum ASCII byte length for short flat joins/slices stored directly in a 4-word `FLAT_ASCII` cell.
const SHORT_JOIN_LIMIT: usize = 16;

/// Minimum slice byte length before substring operations allocate a zero-copy [`JsString::Sliced`] view.
pub const SLICE_MIN_BYTES: usize = 4;

/// Minimum root backing buffer length (in bytes) before the slice retention guard applies.
pub const SLICE_RETENTION_PARENT_MIN_BYTES: usize = 256;

/// Copy a slice into a standalone flat string when `slice_len * SLICE_RETENTION_MAX_RATIO < parent_len`
/// on parents larger than [`SLICE_RETENTION_PARENT_MIN_BYTES`], preventing small slices from pinning huge buffers.
pub const SLICE_RETENTION_MAX_RATIO: usize = 8;

mod inline_str {
    use super::INLINE_STR_MAX_BYTES;

    /// Validated inline UTF-8 byte buffer (`len <= INLINE_STR_MAX_BYTES`).
    /// Packs `is_ascii` into bit 7 of `len_and_ascii` so `size_of::<InlineStr>() == 32`.
    #[derive(Debug)]
    pub struct InlineStr {
        buf: [u8; INLINE_STR_MAX_BYTES],
        len_and_ascii: u8,
        utf16_len: u8,
    }

    const ASCII_FLAG: u8 = 0x80;
    const LEN_MASK: u8 = 0x7F;

    impl InlineStr {
        /// Constructs an `InlineStr` from a valid UTF-8 `&str`, returning `None` if it exceeds
        /// [`INLINE_STR_MAX_BYTES`].
        #[inline]
        pub fn new(s: &str) -> Option<Self> {
            let len = s.len();
            if len > INLINE_STR_MAX_BYTES {
                return None;
            }
            let mut buf = [0u8; INLINE_STR_MAX_BYTES];
            buf[..len].copy_from_slice(s.as_bytes());
            let is_ascii = s.is_ascii();
            let utf16_len = if is_ascii {
                len as u8
            } else {
                s.encode_utf16().count() as u8
            };
            Some(Self {
                buf,
                len_and_ascii: (len as u8) | if is_ascii { ASCII_FLAG } else { 0 },
                utf16_len,
            })
        }

        /// Constructs an `InlineStr` from two valid UTF-8 slices whose combined length fits in
        /// [`INLINE_STR_MAX_BYTES`].
        #[inline]
        pub fn from_pair(a: &str, b: &str, is_ascii: bool, utf16_len: u8) -> Option<Self> {
            let total = a.len().checked_add(b.len())?;
            if total > INLINE_STR_MAX_BYTES {
                return None;
            }
            let mut buf = [0u8; INLINE_STR_MAX_BYTES];
            buf[..a.len()].copy_from_slice(a.as_bytes());
            buf[a.len()..total].copy_from_slice(b.as_bytes());
            Some(Self {
                buf,
                len_and_ascii: (total as u8) | if is_ascii { ASCII_FLAG } else { 0 },
                utf16_len,
            })
        }

        /// Constructs an `InlineStr` from ASCII bytes (`<= INLINE_STR_MAX_BYTES` and `< 0x80`).
        #[inline]
        pub fn from_ascii_bytes(bytes: &[u8]) -> Option<Self> {
            let len = bytes.len();
            if len > INLINE_STR_MAX_BYTES || !bytes.is_ascii() {
                return None;
            }
            let mut buf = [0u8; INLINE_STR_MAX_BYTES];
            buf[..len].copy_from_slice(bytes);
            Some(Self {
                buf,
                len_and_ascii: (len as u8) | ASCII_FLAG,
                utf16_len: len as u8,
            })
        }

        /// Returns the UTF-8 byte length of the inline string.
        #[inline]
        pub const fn len(&self) -> usize {
            (self.len_and_ascii & LEN_MASK) as usize
        }

        /// Returns `true` when the inline string is empty.
        #[inline]
        pub const fn is_empty(&self) -> bool {
            (self.len_and_ascii & LEN_MASK) == 0
        }

        /// Returns the cached UTF-16 code unit length of the inline string.
        #[inline]
        pub const fn utf16_len(&self) -> usize {
            self.utf16_len as usize
        }

        /// Returns `true` when every byte is ASCII (`< 0x80`).
        #[inline]
        pub const fn is_ascii(&self) -> bool {
            (self.len_and_ascii & ASCII_FLAG) != 0
        }

        /// Returns the valid UTF-8 byte slice backing the inline string.
        #[inline]
        pub fn as_bytes(&self) -> &[u8] {
            &self.buf[..self.len()]
        }

        /// Returns the inline string as `&str` without re-validating UTF-8.
        #[inline]
        #[allow(unsafe_code)]
        pub fn as_str(&self) -> &str {
            // SAFETY: `buf` and `len_and_ascii` are private fields constructed exclusively by
            // `InlineStr::new` (from `&str`), `InlineStr::from_pair` (concatenation of two `&str`s),
            // and `InlineStr::from_ascii_bytes` (checked `bytes.is_ascii()`), with
            // `len <= INLINE_STR_MAX_BYTES`. Therefore `buf[..self.len()]` is always valid UTF-8.
            unsafe { std::str::from_utf8_unchecked(&self.buf[..self.len()]) }
        }
    }
}

pub use inline_str::InlineStr;

/// Reserved prefix for property keys / lexer tokens encoding UTF-16 strings with lone surrogates.
pub(crate) const UTF16_KEY_PREFIX: &str = "\u{0001}__u16_";

/// Returns `true` if `u` is a UTF-16 high (leading) surrogate (`0xD800..=0xDBFF`).
#[inline]
pub const fn is_high_surrogate(u: u16) -> bool {
    u >= 0xD800 && u <= 0xDBFF
}

/// Returns `true` if `u` is a UTF-16 low (trailing) surrogate (`0xDC00..=0xDFFF`).
#[inline]
pub const fn is_low_surrogate(u: u16) -> bool {
    u >= 0xDC00 && u <= 0xDFFF
}

/// Returns `true` if `units` contains at least one unpaired (lone) UTF-16 surrogate.
#[inline]
pub fn has_lone_surrogate_u16(units: &[u16]) -> bool {
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if is_high_surrogate(u) {
            if i + 1 < units.len() && is_low_surrogate(units[i + 1]) {
                i += 2;
                continue;
            }
            return true;
        }
        if is_low_surrogate(u) {
            return true;
        }
        i += 1;
    }
    false
}

/// Encodes a slice of UTF-16 code units into a reserved ASCII-hex string for the atom table.
pub fn encode_utf16_key(units: &[u16]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(UTF16_KEY_PREFIX.len() + units.len() * 4);
    out.push_str(UTF16_KEY_PREFIX);
    for &u in units {
        let _ = write!(out, "{u:04x}");
    }
    out
}

/// Decodes a string produced by [`encode_utf16_key`], or returns `None` if not encoded.
pub fn decode_utf16_key(s: &str) -> Option<Vec<u16>> {
    let hex = s.strip_prefix(UTF16_KEY_PREFIX)?;
    if hex.len() % 4 != 0 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        let chunk_str = std::str::from_utf8(chunk).ok()?;
        let u = u16::from_str_radix(chunk_str, 16).ok()?;
        out.push(u);
    }
    Some(out)
}

/// String storage representation supporting O(1) concatenation ropes and zero-copy slices.
#[derive(Debug)]
pub enum JsString {
    /// Small string stored inline inside the heap slot (`<= 30` UTF-8 bytes, zero Rust heap alloc/Drop).
    Inline(InlineStr),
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
    /// UTF-16 code units containing at least one lone surrogate.
    ///
    /// Invariant: a string uses this variant if and only if it contains at least one
    /// unpaired high (`0xD800..=0xDBFF`) or low (`0xDC00..=0xDFFF`) surrogate.
    Utf16 {
        /// Raw UTF-16 code units.
        units: Box<[u16]>,
    },
}

impl JsString {
    /// Constructs a [`JsString::Inline`] when `s.len() <= INLINE_STR_MAX_BYTES`, or [`JsString::Flat`] otherwise.
    #[inline]
    pub fn from_str_inline_or_flat(s: &str) -> Self {
        if let Some(inline) = InlineStr::new(s) {
            return Self::Inline(inline);
        }
        let len = s.len();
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

    /// Constructs a `JsString` from UTF-16 code units, enforcing the lone-surrogate invariant:
    /// returns UTF-8 (`Inline`/`Flat`) when all surrogates are validly paired, or [`JsString::Utf16`]
    /// if and only if at least one lone surrogate is present.
    #[inline]
    pub fn from_utf16(units: &[u16]) -> Self {
        if has_lone_surrogate_u16(units) {
            Self::Utf16 {
                units: units.into(),
            }
        } else {
            Self::from_flat(String::from_utf16_lossy(units))
        }
    }

    /// Owned variant of [`Self::from_utf16`], avoiding a copy when storing [`JsString::Utf16`].
    #[inline]
    pub fn from_utf16_vec(units: Vec<u16>) -> Self {
        if has_lone_surrogate_u16(&units) {
            Self::Utf16 {
                units: units.into_boxed_slice(),
            }
        } else {
            Self::from_flat(String::from_utf16_lossy(&units))
        }
    }

    /// Returns the raw UTF-16 code units if this is a [`JsString::Utf16`] string.
    #[inline]
    pub fn as_utf16_slice(&self) -> Option<&[u16]> {
        match self {
            Self::Utf16 { units } => Some(units),
            _ => None,
        }
    }

    /// Returns `true` if this string is stored in the [`JsString::Utf16`] variant.
    #[inline]
    pub const fn is_utf16(&self) -> bool {
        matches!(self, Self::Utf16 { .. })
    }

    /// Returns the byte length of this string (`units.len() * 2` for [`JsString::Utf16`]).
    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Inline(s) => s.len(),
            Self::Flat { text, .. } => text.len(),
            Self::Shared { text, .. } => text.len(),
            Self::Sliced { byte_len, .. } | Self::Cons { byte_len, .. } => *byte_len as usize,
            Self::Utf16 { units } => units.len().saturating_mul(2),
        }
    }

    /// Returns the cached UTF-16 code unit length in O(1).
    #[inline]
    pub const fn utf16_len(&self) -> usize {
        match self {
            Self::Inline(s) => s.utf16_len(),
            Self::Flat { utf16_len, .. }
            | Self::Shared { utf16_len, .. }
            | Self::Sliced { utf16_len, .. }
            | Self::Cons { utf16_len, .. } => *utf16_len as usize,
            Self::Utf16 { units } => units.len(),
        }
    }

    /// Returns `true` when every byte in this string is ASCII (< 0x80).
    #[inline]
    pub const fn is_ascii(&self) -> bool {
        match self {
            Self::Inline(s) => s.is_ascii(),
            Self::Flat { is_ascii, .. }
            | Self::Shared { is_ascii, .. }
            | Self::Sliced { is_ascii, .. }
            | Self::Cons { is_ascii, .. } => *is_ascii,
            Self::Utf16 { .. } => false,
        }
    }

    /// Returns the UTF-8 bytes of a flat string without UTF-8 validation, or `None` for a rope or [`JsString::Utf16`].
    #[inline]
    pub fn as_flat_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Inline(s) => Some(s.as_bytes()),
            Self::Flat { text, .. } => Some(text.as_bytes()),
            Self::Shared { text, .. } => Some(text.as_bytes()),
            Self::Sliced {
                parent,
                byte_start,
                byte_len,
                ..
            } => {
                let start = *byte_start as usize;
                parent.as_bytes().get(start..start + *byte_len as usize)
            }
            Self::Cons { .. } | Self::Utf16 { .. } => None,
        }
    }

    /// Returns a borrowed `&str` if this string is already inline, flat, shared, or sliced,
    /// or `None` for a rope or [`JsString::Utf16`].
    #[inline]
    pub fn as_flat_str(&self) -> Option<&str> {
        match self {
            Self::Inline(s) => Some(s.as_str()),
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
            Self::Cons { .. } | Self::Utf16 { .. } => None,
        }
    }
}

/// Default maximum heap size (16 MiB).
pub const DEFAULT_MAX_HEAP_BYTES: usize = 16 * 1024 * 1024;

/// Lower bound for the live-byte level that triggers a full GC (clamped to the heap cap).
const MIN_FULL_GC_TRIGGER: usize = 4 * 1024 * 1024;

/// Maximum progress floor added to live bytes for the full-GC trigger (16 MiB).
const MAX_FULL_GC_TRIGGER_FLOOR: usize = 16 * 1024 * 1024;

/// Estimated base size charged per object slot entry.
pub(crate) const VALUE_BYTES: usize = 8;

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
    pub(crate) instance_protos: &'a FxHashMap<Handle, Option<Handle>>,
    pub(crate) async_continuations: &'a FxHashMap<u64, crate::vm::AsyncContinuation>,
    pub(crate) regexp_match_slots: &'a FxHashMap<u32, crate::vm::RegExpMatchMeta>,
}

/// Maximum number of own properties in shape mode before converting to dictionary mode.
pub const DICT_MODE_THRESHOLD: usize = 64;

/// Maximum number of own properties in shape mode for prototype objects before converting to
/// dictionary mode, preserving prototype-chain ICs and `FastSlotMeta` on built-in prototypes.
pub const PROTO_DICT_MODE_THRESHOLD: usize = 128;

/// Slot stored in `DictProperties::entries`.
///
/// `#[repr(C)]` keeps [`Self::value`] at a fixed offset for inline JIT dictionary loads/stores.
/// Tombstones left by [`DictProperties::remove`] set `entry = None` and `value = JsValue::UNDEFINED`
/// so GC never retains deleted values while keeping existing entry indices stable until compaction.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DictSlot {
    /// Entry value at a fixed offset for inline JIT dictionary loads/stores.
    pub value: JsValue,
    /// Present entry key and descriptor, or `None` for a tombstone.
    pub entry: Option<(PropertyKey, Option<PropertyDescriptor>)>,
}

/// Sentinel `atom_plus1` marking a removed entry in [`DictProperties::fast_slots`].
///
/// Distinct from `0` (empty, terminates probe chain) so deletions and
/// data-to-accessor transitions preserve probe chains for later keys.
/// Valid atoms inserted into `fast_slots` satisfy `atom.0 < u32::MAX - 1`.
pub const FAST_SLOT_TOMBSTONE: u32 = u32::MAX;

/// Open-addressed probe slot for inline JIT dictionary string lookups.
///
/// Only own data properties keyed by interned `PropertyKey::String(atom)` with
/// `atom.0 < u32::MAX - 1` are inserted; accessors, symbols, private names, and
/// non-ordinary cells (`fast_ok == 0`) are excluded so the inline probe returns
/// only guaranteed own data values.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DictFastSlot {
    /// `atom.0 + 1`, `0` for an empty slot, or [`FAST_SLOT_TOMBSTONE`].
    pub atom_plus1: u32,
    /// Index into `DictProperties::entries`.
    pub entry_idx: u32,
}

const _: () = assert!(std::mem::size_of::<DictFastSlot>() == 8);

/// Insertion-ordered dictionary storage for objects with many or dynamic properties.
///
/// Entries include private names ([`PropertyKey::Private`]). Enumeration must skip them.
///
/// `#[repr(C)]` keeps `version`, `entries_ptr`, and fast-probe fields at fixed offsets for
/// inline dictionary-read ICs emitted by Cranelift. Always stored behind a
/// `Box<DictProperties>` in `SideTables`.
#[repr(C)]
#[derive(Debug, Default)]
pub struct DictProperties {
    /// Monotonic version bumped on add, delete, descriptor/attribute change, accessor change,
    /// or `entries` buffer reallocation.
    pub version: u64,
    /// Cached raw address of `entries.as_ptr()` (`0` when empty or uninitialized).
    pub entries_ptr: usize,
    /// Cached raw address of `fast_slots.as_ptr()` (`0` when empty or disabled).
    pub fast_ptr: usize,
    /// Power-of-two mask (`fast_slots.len() - 1`, or `0` when empty).
    pub fast_mask: u32,
    /// `1` for ordinary non-global, non-host dict objects eligible for inline probing.
    pub fast_ok: u8,
    /// Explicit padding to keep `#[repr(C)]` layout stable.
    pub _fast_pad: [u8; 3],
    /// Insertion-ordered slots (with `entry == None` tombstones left by `remove`).
    entries: Vec<DictSlot>,
    /// Number of live (non-tombstone) entries currently in `entries`.
    live_count: usize,
    /// Index into `entries` keyed by property key for O(1) lookup.
    pub index: FxHashMap<PropertyKey, usize>,
    /// Flat open-addressed string-atom probe table for inline JIT `GetIndex`.
    pub fast_slots: Vec<DictFastSlot>,
    /// Number of live own data string entries currently stored in `fast_slots`.
    pub fast_live: u32,
    /// Number of tombstone slots ([`FAST_SLOT_TOMBSTONE`]) currently stored in `fast_slots`.
    pub fast_tombstones: u32,
}

impl DictProperties {
    /// Byte offset of `version` from a `*const DictProperties`.
    pub const VERSION_OFFSET: usize = std::mem::offset_of!(Self, version);
    /// Byte offset of `entries_ptr` from a `*const DictProperties`.
    pub const ENTRIES_PTR_OFFSET: usize = std::mem::offset_of!(Self, entries_ptr);
    /// Byte offset of `fast_ptr` from a `*const DictProperties`.
    pub const FAST_PTR_OFFSET: usize = std::mem::offset_of!(Self, fast_ptr);
    /// Byte offset of `fast_mask` from a `*const DictProperties`.
    pub const FAST_MASK_OFFSET: usize = std::mem::offset_of!(Self, fast_mask);
    /// Byte offset of `fast_ok` from a `*const DictProperties`.
    pub const FAST_OK_OFFSET: usize = std::mem::offset_of!(Self, fast_ok);
    /// Byte stride of each [`DictFastSlot`].
    pub const FAST_SLOT_STRIDE: usize = 8;
    /// Byte stride of each entry in `entries`.
    pub const ENTRY_STRIDE: usize = std::mem::size_of::<DictSlot>();
    /// Byte offset of the `JsValue` field inside each [`DictSlot`].
    pub const ENTRY_VALUE_OFFSET: usize = std::mem::offset_of!(DictSlot, value);

    /// Creates an empty dictionary with pre-allocated capacity for `cap` entries.
    pub fn with_capacity(cap: usize) -> Self {
        let mut dict = Self {
            version: 1,
            entries_ptr: 0,
            fast_ptr: 0,
            fast_mask: 0,
            fast_ok: 0,
            _fast_pad: [0; 3],
            entries: Vec::with_capacity(cap),
            live_count: 0,
            index: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            fast_slots: Vec::new(),
            fast_live: 0,
            fast_tombstones: 0,
        };
        dict.bump_version();
        dict
    }

    /// Bumps `version` and refreshes `entries_ptr` after a structural or metadata change.
    #[inline]
    pub fn bump_version(&mut self) {
        self.version = self.version.wrapping_add(1);
        self.entries_ptr = self.entries.as_ptr() as usize;
    }

    /// Returns `(entries_ptr, raw_len)` for cached JIT global dictionary bounds checks.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn entries_ptr_len(&self) -> (*mut u8, u32) {
        (
            self.entries.as_ptr().cast_mut().cast::<u8>(),
            self.entries.len() as u32,
        )
    }

    /// Returns an iterator over live `(key, value, optional_descriptor)` entries in insertion order.
    #[inline]
    pub fn iter(
        &self,
    ) -> impl Iterator<Item = (PropertyKey, JsValue, Option<PropertyDescriptor>)> + '_ {
        self.entries.iter().filter_map(|slot| {
            let (k, desc) = slot.entry?;
            Some((k, slot.value, desc))
        })
    }

    /// Returns a mutable iterator over live `(key, &mut optional_descriptor)` entries.
    #[inline]
    pub fn iter_mut_desc(
        &mut self,
    ) -> impl Iterator<Item = (PropertyKey, &mut Option<PropertyDescriptor>)> + '_ {
        self.entries.iter_mut().filter_map(|slot| {
            let (k, desc) = slot.entry.as_mut()?;
            Some((*k, desc))
        })
    }

    /// Returns `(key, value, optional_descriptor)` at raw index `idx`, if in bounds and live.
    #[inline]
    pub fn get_entry(
        &self,
        idx: usize,
    ) -> Option<(PropertyKey, JsValue, Option<PropertyDescriptor>)> {
        let slot = self.entries.get(idx)?;
        let (k, desc) = slot.entry?;
        Some((k, slot.value, desc))
    }

    /// Returns `(key, &mut value, &mut optional_descriptor)` at raw index `idx`, if in bounds and live.
    #[inline]
    pub fn get_entry_mut(
        &mut self,
        idx: usize,
    ) -> Option<(PropertyKey, &mut JsValue, &mut Option<PropertyDescriptor>)> {
        let slot = self.entries.get_mut(idx)?;
        let (k, desc) = slot.entry.as_mut()?;
        Some((*k, &mut slot.value, desc))
    }

    /// Returns `atom.0 + 1` if `(key, desc)` is eligible for `fast_slots`.
    #[inline]
    fn fast_atom_plus1(key: PropertyKey, desc: Option<PropertyDescriptor>) -> Option<u32> {
        if let PropertyKey::String(a) = key
            && a.0 < u32::MAX - 1
            && desc.is_none_or(|d| matches!(d.kind, PropertyKind::Data))
        {
            Some(a.0 + 1)
        } else {
            None
        }
    }

    /// Clears `fast_slots` and resets all probe-table metadata.
    #[inline]
    fn clear_fast_slots(&mut self) {
        self.fast_slots.clear();
        self.fast_ptr = 0;
        self.fast_mask = 0;
        self.fast_live = 0;
        self.fast_tombstones = 0;
    }

    /// Returns `true` when `fast_slots` is empty or at >= 75% load (live + tombstones).
    #[inline]
    fn fast_slots_need_rebuild(&self) -> bool {
        let cap = self.fast_slots.len();
        if cap == 0 {
            return true;
        }
        let used = (self.fast_live as usize).saturating_add(self.fast_tombstones as usize);
        used.saturating_mul(4) >= cap.saturating_mul(3)
    }

    /// Rebuilds the flat probe table for own data string properties.
    pub fn rebuild_fast_slots(&mut self) {
        if self.live_count == 0 || self.fast_ok == 0 {
            self.clear_fast_slots();
            return;
        }
        let cap = self
            .live_count
            .saturating_mul(2)
            .next_power_of_two()
            .max(16);
        let mut table = vec![DictFastSlot::default(); cap];
        let mask = (cap - 1) as u32;
        let mut live = 0u32;
        for (idx, entry_slot) in self.entries.iter().enumerate() {
            let Some((k, desc)) = entry_slot.entry else {
                continue;
            };
            if let Some(atom_p1) = Self::fast_atom_plus1(k, desc) {
                let mut slot = atom_p1.wrapping_mul(0x9E37_79B1) & mask;
                while table.get(slot as usize).is_some_and(|s| s.atom_plus1 != 0) {
                    slot = slot.wrapping_add(1) & mask;
                }
                if let Some(cell) = table.get_mut(slot as usize) {
                    *cell = DictFastSlot {
                        atom_plus1: atom_p1,
                        entry_idx: idx as u32,
                    };
                    live = live.saturating_add(1);
                }
            }
        }
        self.fast_slots = table;
        self.fast_ptr = self.fast_slots.as_ptr() as usize;
        self.fast_mask = mask;
        self.fast_live = live;
        self.fast_tombstones = 0;
    }

    /// Inserts or updates a single own data string entry in the existing non-full probe table.
    ///
    /// Reuses the first [`FAST_SLOT_TOMBSTONE`] along the probe chain while probing past
    /// tombstones to the first empty slot so duplicate live entries cannot be created.
    #[inline]
    fn insert_fast_slot(&mut self, atom_p1: u32, entry_idx: u32) {
        let len = self.fast_slots.len();
        if len == 0 {
            return;
        }
        let mask = self.fast_mask;
        let mut slot = atom_p1.wrapping_mul(0x9E37_79B1) & mask;
        let mut first_tombstone: Option<usize> = None;
        for _ in 0..len {
            let Some(cell) = self.fast_slots.get_mut(slot as usize) else {
                return;
            };
            if cell.atom_plus1 == atom_p1 {
                cell.entry_idx = entry_idx;
                return;
            }
            if cell.atom_plus1 == 0 {
                let target = first_tombstone.unwrap_or(slot as usize);
                if let Some(dst) = self.fast_slots.get_mut(target) {
                    if dst.atom_plus1 == FAST_SLOT_TOMBSTONE {
                        self.fast_tombstones = self.fast_tombstones.saturating_sub(1);
                    }
                    *dst = DictFastSlot {
                        atom_plus1: atom_p1,
                        entry_idx,
                    };
                    self.fast_live = self.fast_live.saturating_add(1);
                }
                return;
            }
            if cell.atom_plus1 == FAST_SLOT_TOMBSTONE && first_tombstone.is_none() {
                first_tombstone = Some(slot as usize);
            }
            slot = slot.wrapping_add(1) & mask;
        }
        if let Some(target) = first_tombstone
            && let Some(dst) = self.fast_slots.get_mut(target)
        {
            self.fast_tombstones = self.fast_tombstones.saturating_sub(1);
            *dst = DictFastSlot {
                atom_plus1: atom_p1,
                entry_idx,
            };
            self.fast_live = self.fast_live.saturating_add(1);
        }
    }

    /// Marks the slot for `atom_p1` as [`FAST_SLOT_TOMBSTONE`] without breaking probe chains.
    #[inline]
    fn remove_fast_slot(&mut self, atom_p1: u32) {
        let len = self.fast_slots.len();
        if len == 0 {
            return;
        }
        let mask = self.fast_mask;
        let mut slot = atom_p1.wrapping_mul(0x9E37_79B1) & mask;
        for _ in 0..len {
            let Some(cell) = self.fast_slots.get_mut(slot as usize) else {
                return;
            };
            if cell.atom_plus1 == atom_p1 {
                cell.atom_plus1 = FAST_SLOT_TOMBSTONE;
                cell.entry_idx = 0;
                self.fast_live = self.fast_live.saturating_sub(1);
                self.fast_tombstones = self.fast_tombstones.saturating_add(1);
                return;
            }
            if cell.atom_plus1 == 0 {
                return;
            }
            slot = slot.wrapping_add(1) & mask;
        }
    }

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
        let (_, v, d) = self.get_entry(idx)?;
        Some((v, d))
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
        let (_, v, _) = self.get_entry(idx)?;
        Some(v)
    }

    /// Inserts or updates `key`, returning `(entry_index, was_new)`.
    pub fn insert(
        &mut self,
        key: PropertyKey,
        value: JsValue,
        desc: Option<PropertyDescriptor>,
    ) -> (usize, bool) {
        if let Some(&idx) = self.index.get(&key) {
            let mut desc_changed = false;
            let mut old_fast = None;
            let mut new_fast = None;
            if let Some((_, v, d)) = self.get_entry_mut(idx) {
                *v = value;
                if *d != desc {
                    old_fast = Self::fast_atom_plus1(key, *d);
                    new_fast = Self::fast_atom_plus1(key, desc);
                    *d = desc;
                    desc_changed = true;
                }
            }
            if desc_changed && self.fast_ok != 0 && !self.fast_slots.is_empty() {
                match (old_fast, new_fast) {
                    (Some(old_p1), None) => {
                        self.remove_fast_slot(old_p1);
                        if self.fast_slots_need_rebuild() {
                            self.rebuild_fast_slots();
                        }
                    }
                    (None, Some(new_p1)) => {
                        if self.fast_slots_need_rebuild() {
                            self.rebuild_fast_slots();
                        } else {
                            self.insert_fast_slot(new_p1, idx as u32);
                        }
                    }
                    _ => {}
                }
            }
            if desc_changed || self.entries_ptr != self.entries.as_ptr() as usize {
                self.bump_version();
            }
            return (idx, false);
        }
        let idx = self.entries.len();
        self.index.insert(key, idx);
        self.entries.push(DictSlot {
            value,
            entry: Some((key, desc)),
        });
        self.live_count = self.live_count.saturating_add(1);
        self.bump_version();
        if self.fast_ok != 0 {
            if self.fast_slots_need_rebuild() {
                self.rebuild_fast_slots();
            } else if let Some(atom_p1) = Self::fast_atom_plus1(key, desc) {
                self.insert_fast_slot(atom_p1, idx as u32);
            }
        }
        (idx, true)
    }

    /// Compacts tombstones out of `entries` in place, rebuilding `index` and `fast_slots`.
    fn compact(&mut self) {
        let mut write = 0usize;
        for read in 0..self.entries.len() {
            let slot = self.entries[read];
            if let Some((k, _)) = slot.entry {
                if write != read {
                    self.entries[write] = slot;
                }
                if let Some(idx_slot) = self.index.get_mut(&k) {
                    *idx_slot = write;
                }
                write += 1;
            }
        }
        self.entries.truncate(write);
        self.live_count = write;
        self.entries_ptr = self.entries.as_ptr() as usize;
        if self.fast_ok != 0 {
            self.rebuild_fast_slots();
        }
    }

    /// Removes `key` while preserving insertion order of remaining entries.
    ///
    /// Leaves a tombstone in O(1) for non-tail deletions and compacts once at least
    /// half of `entries` are tombstones (with at least 16 raw slots).
    pub fn remove(&mut self, key: PropertyKey) -> Option<(JsValue, Option<PropertyDescriptor>)> {
        let idx = self.index.remove(&key)?;
        let slot = self.entries.get_mut(idx)?;
        let (_, desc) = slot.entry.take()?;
        let val = std::mem::take(&mut slot.value);
        self.live_count = self.live_count.saturating_sub(1);

        let mut compacted = false;
        if self.live_count == 0 {
            self.entries.clear();
        } else if idx + 1 == self.entries.len() {
            while self.entries.last().is_some_and(|s| s.entry.is_none()) {
                self.entries.pop();
            }
        } else if self.entries.len() >= 16
            && self.live_count.saturating_mul(2) <= self.entries.len()
        {
            self.compact();
            compacted = true;
        }

        self.bump_version();
        if self.fast_ok != 0 && !compacted {
            if self.live_count == 0 {
                self.clear_fast_slots();
            } else if let Some(atom_p1) = Self::fast_atom_plus1(key, desc) {
                self.remove_fast_slot(atom_p1);
                if self.fast_slots_need_rebuild() {
                    self.rebuild_fast_slots();
                }
            }
        }
        Some((val, desc))
    }

    /// Returns the number of live entries in this dictionary, private names included.
    #[inline]
    pub fn live_len(&self) -> usize {
        self.live_count
    }

    /// Returns the number of live entries in this dictionary, private names included.
    #[inline]
    pub fn len(&self) -> usize {
        self.live_count
    }

    /// Returns the backing entry-vec length including tombstones (for accounting and bounds).
    #[inline]
    pub fn raw_len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if this dictionary contains no live entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }
}

/// Number of property slots stored inline per heap entry in [`Heap::inline_slots`].
pub(crate) const INLINE_PROP_SLOTS: usize = 8;

const _: () = assert!(INLINE_PROP_SLOTS * std::mem::size_of::<JsValue>() >= INLINE_STR_MAX_BYTES);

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
    /// Total number of initialized property slots (inline `0..8` plus optional overflow `8..`).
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
                .iter()
                .filter(|(k, _, _)| !k.is_private())
                .map(|(k, _, _)| shapes.key_name(k).into_owned())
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
                .iter()
                .filter(|(k, _, _)| !k.is_private())
                .map(|(k, _, d)| (k, d.unwrap_or_else(PropertyDescriptor::data_default)))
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

/// Internal reaction of an async generator or async-from-sync iterator, in place of a
/// pair of native closures.
#[derive(Debug, Clone, Copy)]
pub enum AsyncGenJob {
    /// Settle the promise returned by `next`, `return` or `throw`, then run the next
    /// request. Runs as soon as the step promise settles, with no job of its own.
    Settle {
        /// Request promise.
        out: Handle,
    },
    /// Settle `to` like the step promise that replaced it. Runs with no job of its own.
    Chain {
        /// Step promise waiting for the next step.
        to: Handle,
    },
    /// Continue a `return` whose value was awaited at a `yield`.
    ResumeReturn,
    /// Complete a delegated `return` whose value was awaited a second time.
    FinishReturn,
    /// Complete a `return` on a generator that is not running its body.
    AwaitReturn,
    /// Build the iterator result of an async-from-sync iterator from the awaited value.
    /// The reaction's `generator` is the sync iterator.
    FromSync {
        /// `done` of the sync step.
        done: bool,
        /// Close the sync iterator when the value rejects.
        close: bool,
    },
    /// Continue after the awaited result of a delegated `return`.
    ReturnDelegate,
    /// Continue after the awaited result of a delegated `throw`.
    ThrowDelegate {
        /// Register receiving the delegated iterator result.
        step_reg: u16,
        /// Instruction after the `yield*` loop.
        done_pc: u32,
    },
    /// Throw after closing a delegated iterator that has no `throw` method.
    CloseThenThrow,
}

impl AsyncGenJob {
    /// Returns the promise this job settles directly, for GC tracing.
    #[inline]
    pub(crate) fn target(self) -> Option<Handle> {
        match self {
            Self::Settle { out } => Some(out),
            Self::Chain { to } => Some(to),
            _ => None,
        }
    }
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
        /// Realm captured when the reaction was created.
        realm: crate::vm::RealmId,
    },
    /// Suspended `async` function frame awaiting this promise.
    Await {
        /// Continuation identifier stored in the VM.
        continuation_id: u64,
    },
    /// A pending promise that adopted this native promise.
    Forward {
        /// Promise to settle the same way.
        promise: Handle,
    },
    /// Next step of an async generator.
    AsyncGen {
        /// Derived promise settled by the job's outcome, if anything observes it.
        result: Option<Handle>,
        /// Generator the job continues.
        generator: Handle,
        /// What to do with the settlement.
        job: AsyncGenJob,
    },
    /// Element of a built-in `Promise.all` over a native promise.
    AllElement {
        /// Capability promise of the `Promise.all` call.
        cap_promise: Handle,
        /// Result array.
        results: Handle,
        /// Element index in `results`.
        index: u32,
        /// Count of elements not yet fulfilled.
        remaining: std::rc::Rc<std::cell::Cell<usize>>,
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
    /// Generator function being executed.
    pub callee: JsValue,
    /// Bound `this` value.
    pub this_val: JsValue,
    /// Saved exception handler stack:
    /// `(catch_target, catch_reg, finally_target, context, with_depth)`.
    pub try_stack: Vec<(u32, u16, u32, Option<Handle>, usize)>,
    /// Saved `with` scope stack, outermost object first.
    pub with_stack: Vec<JsValue>,
    /// Saved pending `finally` rethrows across `yield`: `(finally_target, err, pending_exception)`.
    pub pending_throws: Vec<(u32, EcmaError, Option<JsValue>)>,
    /// Destination register that receives the argument passed to `.next(val)`.
    pub yield_dst: u16,
    /// Current lifecycle state.
    pub state: GeneratorState,
    /// Whether this generator is an `async function*`.
    pub is_async: bool,
    /// An async generator request is running.
    pub busy: bool,
    /// Async generator requests waiting to run: `(kind, argument, request promise)`.
    pub requests: std::collections::VecDeque<(u8, JsValue, Handle)>,
    /// Owning realm of the generator function.
    pub realm: crate::vm::RealmId,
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

/// Spreads the entropy of canonical number bits into the low bits.
///
/// Small integers differ only in the high bits of their IEEE-754 form, and `FxHasher`
/// carries no high bit downward, so unmixed keys share one hash bucket. The mix is a
/// bijection, so equality of mixed keys equals equality of the canonical bits.
#[inline]
const fn mix_number_bits(bits: u64) -> u64 {
    let x = (bits ^ (bits >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^ (x >> 33)
}

/// Borrowed canonical `SameValueZero` lookup key (zero heap allocation).
#[derive(Debug, Clone)]
pub(crate) enum CollectionKeyRef<'a> {
    /// Mixed canonical IEEE-754 number bits (`-0.0` -> `+0.0`, all `NaN` -> canonical `NaN`).
    Number(u64),
    /// UTF-8 string content compared by value, never handle identity.
    String(Cow<'a, str>),
    /// `BigInt` value compared by numeric value.
    BigInt(crate::bigint::JsBigInt),
    /// Raw [`JsValue::to_bits`] for booleans, `null`, `undefined`, and heap handle identities.
    Bits(u64),
}

impl<'a> CollectionKeyRef<'a> {
    /// Extracts a canonical `SameValueZero` key from `val` using `heap`.
    #[inline]
    pub(crate) fn from_value(heap: &'a Heap, val: JsValue) -> Self {
        if let Some(n) = val.as_number() {
            Self::Number(mix_number_bits(canonical_number_bits(n)))
        } else if let Some(s) = heap.as_str_key(val) {
            Self::String(s)
        } else if let Some(b) = heap.as_js_bigint(val) {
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
    BigInt(crate::bigint::JsBigInt),
    /// Raw [`JsValue::to_bits`] for booleans, `null`, `undefined`, and heap handle identities.
    Bits(u64),
}

const STR_SLOT_EMPTY: usize = usize::MAX;
const STR_SLOT_TOMBSTONE: usize = usize::MAX - 1;

#[derive(Debug, Clone)]
struct PrehashedStrEntry {
    hash: u32,
    slot: usize,
    key: String,
}

impl PrehashedStrEntry {
    #[inline]
    const fn empty() -> Self {
        Self {
            hash: 0,
            slot: STR_SLOT_EMPTY,
            key: String::new(),
        }
    }
}

/// Power-of-two open-addressed string map keyed by precomputed 32-bit `hash_str_bytes`.
#[derive(Debug, Clone, Default)]
struct PrehashedStringMap {
    entries: Vec<PrehashedStrEntry>,
    len: usize,
    tombstones: usize,
}

impl PrehashedStringMap {
    #[inline]
    fn get(&self, hash: u32, s: &str) -> Option<usize> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let entry = &self.entries[idx];
            if entry.slot == STR_SLOT_EMPTY {
                return None;
            }
            if entry.slot != STR_SLOT_TOMBSTONE && entry.hash == hash && entry.key == s {
                return Some(entry.slot);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn maybe_grow(&mut self) {
        let cap = self.entries.len();
        if cap == 0 {
            self.rehash(16);
            return;
        }
        if (self.len + self.tombstones + 1) * 4 > cap * 3 {
            let new_cap = if self.len * 2 >= cap { cap * 2 } else { cap };
            self.rehash(new_cap);
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let mut new_entries = Vec::with_capacity(new_cap);
        new_entries.resize_with(new_cap, PrehashedStrEntry::empty);
        let mask = new_cap - 1;
        for entry in std::mem::take(&mut self.entries) {
            if entry.slot < STR_SLOT_TOMBSTONE {
                let mut idx = (entry.hash as usize) & mask;
                while new_entries[idx].slot != STR_SLOT_EMPTY {
                    idx = (idx + 1) & mask;
                }
                new_entries[idx] = entry;
            }
        }
        self.entries = new_entries;
        self.tombstones = 0;
    }

    #[inline]
    fn insert(&mut self, hash: u32, key: String, slot: usize) {
        self.maybe_grow();
        let mask = self.entries.len() - 1;
        let mut idx = (hash as usize) & mask;
        let mut first_tomb: Option<usize> = None;
        loop {
            let entry = &self.entries[idx];
            if entry.slot == STR_SLOT_EMPTY {
                let target = first_tomb.unwrap_or(idx);
                if first_tomb.is_some() {
                    self.tombstones = self.tombstones.saturating_sub(1);
                }
                self.entries[target] = PrehashedStrEntry { hash, slot, key };
                self.len += 1;
                return;
            }
            if entry.slot == STR_SLOT_TOMBSTONE {
                if first_tomb.is_none() {
                    first_tomb = Some(idx);
                }
            } else if entry.hash == hash && entry.key == key {
                self.entries[idx].slot = slot;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn remove(&mut self, hash: u32, s: &str) -> Option<usize> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let entry = &mut self.entries[idx];
            if entry.slot == STR_SLOT_EMPTY {
                return None;
            }
            if entry.slot != STR_SLOT_TOMBSTONE && entry.hash == hash && entry.key == s {
                let old = entry.slot;
                entry.slot = STR_SLOT_TOMBSTONE;
                entry.key.clear();
                self.len = self.len.saturating_sub(1);
                self.tombstones += 1;
                return Some(old);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.len = 0;
        self.tombstones = 0;
    }

    fn remap(&mut self, remap: &[usize]) {
        for entry in &mut self.entries {
            if entry.slot < STR_SLOT_TOMBSTONE
                && let Some(&new_idx) = remap.get(entry.slot)
            {
                entry.slot = new_idx;
            }
        }
    }
}

/// Partitioned hash index backing O(1) `SameValueZero` lookups on [`JsMap`] and [`JsSet`].
///
/// Partitioning by primitive category lets string lookups borrow `&str` with zero allocation
/// and reuse the cached 32-bit string cell hash without re-hashing string bytes.
#[derive(Debug, Clone, Default)]
struct CollectionIndex {
    strings: PrehashedStringMap,
    numbers: FxHashMap<u64, usize>,
    bigints: FxHashMap<crate::bigint::JsBigInt, usize>,
    bits: FxHashMap<u64, usize>,
}

impl CollectionIndex {
    #[cfg(feature = "jit")]
    #[inline]
    pub fn get_str_with_hash(&self, hash: u32, s: &str) -> Option<usize> {
        self.strings.get(hash, s)
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub fn insert_str_with_hash(&mut self, hash: u32, s: String, slot: usize) {
        self.strings.insert(hash, s, slot);
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub fn get_number(&self, mixed_bits: u64) -> Option<usize> {
        self.numbers.get(&mixed_bits).copied()
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub fn insert_number(&mut self, mixed_bits: u64, slot: usize) {
        if self.numbers.capacity() == 0 {
            self.numbers.reserve(16);
        }
        self.numbers.insert(mixed_bits, slot);
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub fn get_bits(&self, bits: u64) -> Option<usize> {
        self.bits.get(&bits).copied()
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub fn insert_bits(&mut self, bits: u64, slot: usize) {
        if self.bits.capacity() == 0 {
            self.bits.reserve(16);
        }
        self.bits.insert(bits, slot);
    }

    #[inline]
    fn get(&self, key: &CollectionKeyRef<'_>) -> Option<usize> {
        match key {
            CollectionKeyRef::String(s) => {
                let h = crate::atom::hash_str_bytes(s.as_bytes());
                self.strings.get(h, s.as_ref())
            }
            CollectionKeyRef::Number(bits) => self.numbers.get(bits).copied(),
            CollectionKeyRef::BigInt(b) => self.bigints.get(b).copied(),
            CollectionKeyRef::Bits(bits) => self.bits.get(bits).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, key: OwnedCollectionKey, slot: usize) {
        match key {
            OwnedCollectionKey::String(s) => {
                let h = crate::atom::hash_str_bytes(s.as_bytes());
                self.strings.insert(h, s, slot);
            }
            OwnedCollectionKey::Number(bits) => {
                if self.numbers.capacity() == 0 {
                    self.numbers.reserve(16);
                }
                self.numbers.insert(bits, slot);
            }
            OwnedCollectionKey::BigInt(b) => {
                self.bigints.insert(b, slot);
            }
            OwnedCollectionKey::Bits(bits) => {
                if self.bits.capacity() == 0 {
                    self.bits.reserve(16);
                }
                self.bits.insert(bits, slot);
            }
        }
    }

    #[inline]
    fn remove_ref(&mut self, key: &CollectionKeyRef<'_>) -> Option<usize> {
        match key {
            CollectionKeyRef::String(s) => {
                let h = crate::atom::hash_str_bytes(s.as_bytes());
                self.strings.remove(h, s.as_ref())
            }
            CollectionKeyRef::Number(bits) => self.numbers.remove(bits),
            CollectionKeyRef::BigInt(b) => self.bigints.remove(b),
            CollectionKeyRef::Bits(bits) => self.bits.remove(bits),
        }
    }

    fn clear(&mut self) {
        self.strings.clear();
        self.numbers.clear();
        self.bigints.clear();
        self.bits.clear();
    }

    fn remap(&mut self, remap: &[usize]) {
        self.strings.remap(remap);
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
    /// Insertion sequence number of each slot, ascending. An iterator stores the next
    /// sequence number to visit, so compaction and `clear` never move its position.
    seqs: Vec<usize>,
    /// Sequence number of the next inserted entry. Never reset.
    next_seq: usize,
}

impl<T> Default for CollectionEntries<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            live_len: 0,
            seqs: Vec::new(),
            next_seq: 0,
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

    /// Returns the first live entry at or after the iteration position `from`, with the
    /// position that follows it. A new iteration starts at position `0`.
    #[inline]
    pub fn next_from(&self, from: usize) -> Option<(usize, &T)> {
        let start = self.seqs.partition_point(|&seq| seq < from);
        let tail = self.slots.get(start..)?;
        let (offset, entry) = tail
            .iter()
            .enumerate()
            .find_map(|(i, slot)| slot.as_ref().map(|e| (i, e)))?;
        let seq = *self.seqs.get(start + offset)?;
        Some((seq + 1, entry))
    }

    #[inline]
    fn push(&mut self, entry: T) -> usize {
        let slot = self.slots.len();
        if self.slots.capacity() == 0 {
            self.slots.reserve(16);
            self.seqs.reserve(16);
        }
        self.slots.push(Some(entry));
        self.seqs.push(self.next_seq);
        self.next_seq += 1;
        self.live_len += 1;
        slot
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
        self.seqs.clear();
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
        let mut new_seqs = Vec::with_capacity(self.live_len);
        for (old_idx, (slot, seq)) in self.slots.drain(..).zip(self.seqs.drain(..)).enumerate() {
            if let Some(entry) = slot {
                let new_idx = new_slots.len();
                new_slots.push(Some(entry));
                new_seqs.push(seq);
                if let Some(mapped) = remap.get_mut(old_idx) {
                    *mapped = new_idx;
                }
            }
        }
        self.slots = new_slots;
        self.seqs = new_seqs;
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

    /// Returns the backing slot index for a pre-hashed UTF-8 string key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn get_slot_str_with_hash(&self, hash: u32, s: &str) -> Option<usize> {
        self.index.get_str_with_hash(hash, s)
    }

    /// Returns the backing slot index for a numeric key (`-0.0` == `+0.0`, `NaN` == `NaN`).
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn get_slot_number(&self, n: f64) -> Option<usize> {
        self.index
            .get_number(mix_number_bits(canonical_number_bits(n)))
    }

    /// Returns the backing slot index for a raw non-number, non-string, non-BigInt key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn get_slot_bits(&self, bits: u64) -> Option<usize> {
        self.index.get_bits(bits)
    }

    /// Looks up the value associated with `key` in O(1).
    #[inline]
    pub(crate) fn get_by_key(&self, key: &CollectionKeyRef<'_>) -> Option<JsValue> {
        let slot = self.index.get(key)?;
        self.entries.slots.get(slot)?.as_ref().map(|(_, v)| *v)
    }

    /// Looks up the value for a pre-hashed UTF-8 string key in O(1).
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn get_by_str_with_hash(&self, hash: u32, s: &str) -> Option<JsValue> {
        let slot = self.index.get_str_with_hash(hash, s)?;
        self.entries.slots.get(slot)?.as_ref().map(|(_, v)| *v)
    }

    /// Looks up the value for a numeric key in O(1).
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn get_by_number(&self, n: f64) -> Option<JsValue> {
        let slot = self
            .index
            .get_number(mix_number_bits(canonical_number_bits(n)))?;
        self.entries.slots.get(slot)?.as_ref().map(|(_, v)| *v)
    }

    /// Looks up the value for a raw non-number, non-string, non-BigInt key in O(1).
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn get_by_bits(&self, bits: u64) -> Option<JsValue> {
        let slot = self.index.get_bits(bits)?;
        self.entries.slots.get(slot)?.as_ref().map(|(_, v)| *v)
    }

    /// Returns `true` if `key` is present in the map.
    #[inline]
    pub(crate) fn has_key(&self, key: &CollectionKeyRef<'_>) -> bool {
        self.index.get(key).is_some()
    }

    /// Returns `true` if a pre-hashed UTF-8 string key is present in the map.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn has_str_with_hash(&self, hash: u32, s: &str) -> bool {
        self.index.get_str_with_hash(hash, s).is_some()
    }

    /// Returns `true` if a numeric key is present in the map.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn has_number(&self, n: f64) -> bool {
        self.index
            .get_number(mix_number_bits(canonical_number_bits(n)))
            .is_some()
    }

    /// Returns `true` if a raw non-number, non-string, non-BigInt key is present in the map.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn has_bits(&self, bits: u64) -> bool {
        self.index.get_bits(bits).is_some()
    }

    /// Appends a new `(key, value)` entry for a pre-hashed UTF-8 string key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn insert_new_str_with_hash(
        &mut self,
        hash: u32,
        key_str: String,
        key: JsValue,
        value: JsValue,
    ) {
        let slot = self.entries.push((key, value));
        self.index.insert_str_with_hash(hash, key_str, slot);
    }

    /// Appends a new `(key, value)` entry for a numeric key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn insert_new_number(&mut self, n: f64, key: JsValue, value: JsValue) {
        let slot = self.entries.push((key, value));
        self.index
            .insert_number(mix_number_bits(canonical_number_bits(n)), slot);
    }

    /// Appends a new `(key, value)` entry for a raw non-number, non-string, non-BigInt key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn insert_new_bits(&mut self, bits: u64, key: JsValue, value: JsValue) {
        let slot = self.entries.push((key, value));
        self.index.insert_bits(bits, slot);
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
        let slot = self.entries.push((key, value));
        self.index.insert(owned_key, slot);
    }

    /// Removes the entry identified by `key`, leaving a tombstone and compacting if sparse.
    #[inline]
    pub(crate) fn remove_by_key(&mut self, key: &CollectionKeyRef<'_>) -> bool {
        let Some(slot) = self.index.remove_ref(key) else {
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

    /// Returns `true` if a pre-hashed UTF-8 string key is present in the set.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn has_str_with_hash(&self, hash: u32, s: &str) -> bool {
        self.index.get_str_with_hash(hash, s).is_some()
    }

    /// Returns `true` if a numeric key is present in the set.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn has_number(&self, n: f64) -> bool {
        self.index
            .get_number(mix_number_bits(canonical_number_bits(n)))
            .is_some()
    }

    /// Returns `true` if a raw non-number, non-string, non-BigInt key is present in the set.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn has_bits(&self, bits: u64) -> bool {
        self.index.get_bits(bits).is_some()
    }

    /// Appends a new unique `value` and registers `owned_key` in the hash index.
    #[inline]
    pub(crate) fn insert_new_with_key(&mut self, owned_key: OwnedCollectionKey, value: JsValue) {
        let slot = self.entries.push(value);
        self.index.insert(owned_key, slot);
    }

    /// Appends a new unique value for a pre-hashed UTF-8 string key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn insert_new_str_with_hash(&mut self, hash: u32, key_str: String, value: JsValue) {
        let slot = self.entries.push(value);
        self.index.insert_str_with_hash(hash, key_str, slot);
    }

    /// Appends a new unique value for a numeric key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn insert_new_number(&mut self, n: f64, value: JsValue) {
        let slot = self.entries.push(value);
        self.index
            .insert_number(mix_number_bits(canonical_number_bits(n)), slot);
    }

    /// Appends a new unique value for a raw non-number, non-string, non-BigInt key.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn insert_new_bits(&mut self, bits: u64, value: JsValue) {
        let slot = self.entries.push(value);
        self.index.insert_bits(bits, slot);
    }

    /// Removes the entry identified by `key`, leaving a tombstone and compacting if sparse.
    #[inline]
    pub(crate) fn remove_by_key(&mut self, key: &CollectionKeyRef<'_>) -> bool {
        let Some(slot) = self.index.remove_ref(key) else {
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
    /// Internal bag object storing private elements installed directly on this proxy.
    pub private_bag: Option<Handle>,
}

const WEAK_MAP_TOMBSTONE: u32 = u32::MAX;

/// Single 16-byte open-addressed slot inside [`WeakMapTable`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WeakMapSlot {
    /// Arena cell index of the weak key (`0` = empty, `u32::MAX` = tombstone).
    pub key_cell: u32,
    /// `HeapKind` discriminant of the weak key (zero-extended `u8`).
    pub key_kind: u32,
    /// Raw NaN-boxed `JsValue` bits for the associated value.
    pub value_bits: u64,
}

impl WeakMapSlot {
    /// Empty sentinel slot.
    pub const EMPTY: Self = Self {
        key_cell: 0,
        key_kind: 0,
        value_bits: 0,
    };

    #[inline]
    fn key_handle(self) -> Option<Handle> {
        let kind = arena_store::heap_kind_from_u8(self.key_kind as u8)?;
        Some(Handle::new(kind, self.key_cell))
    }
}

/// Flat open-addressed power-of-2 hash table for `JsWeakMap`.
///
/// Always maintains at least 1 genuinely empty (`key_cell == 0`) slot when non-empty
/// so inline JIT linear-probing loops are guaranteed to terminate.
#[derive(Debug, Clone, Default)]
pub struct WeakMapTable {
    slots: Box<[WeakMapSlot]>,
    live: usize,
    tombstones: usize,
}

impl WeakMapTable {
    #[inline]
    const fn hash_cell(cell: u32) -> u32 {
        cell.wrapping_mul(0x9e37_79b1)
    }

    /// Returns the number of live entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Returns `true` if the table has no live entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Returns `(entries_ptr, mask)` for caching in the `WeakMap` arena cell.
    /// When empty/unallocated, returns `(null, 0)`.
    #[inline]
    pub fn raw_parts(&self) -> (*const WeakMapSlot, u32) {
        if self.slots.is_empty() {
            (std::ptr::null(), 0)
        } else {
            (self.slots.as_ptr(), (self.slots.len() - 1) as u32)
        }
    }

    /// Looks up the value associated with `key`.
    #[inline]
    pub fn get(&self, key: &Handle) -> Option<JsValue> {
        let len = self.slots.len();
        if len == 0 {
            return None;
        }
        let target = key.index();
        if target == 0 || target == WEAK_MAP_TOMBSTONE {
            return None;
        }
        let mask = len - 1;
        let mut idx = (Self::hash_cell(target) as usize) & mask;
        loop {
            // SAFETY: `idx` is masked to `0..len`.
            let slot = self.slots[idx];
            if slot.key_cell == target {
                return Some(JsValue::from_bits(slot.value_bits));
            }
            if slot.key_cell == 0 {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Returns `true` if `key` is present in the table.
    #[inline]
    pub fn contains_key(&self, key: &Handle) -> bool {
        self.get(key).is_some()
    }

    /// Inserts or updates `(key, val)`, returning the previous value if present.
    pub fn insert(&mut self, key: Handle, val: JsValue) -> Option<JsValue> {
        let target = key.index();
        debug_assert!(target != 0 && target != WEAK_MAP_TOMBSTONE);
        if self.slots.is_empty() || (self.live + self.tombstones + 1) * 4 >= self.slots.len() * 3 {
            let new_cap = if self.slots.is_empty() {
                8
            } else if self.live * 2 >= self.slots.len() {
                self.slots.len() * 2
            } else {
                self.slots.len()
            };
            self.rehash(new_cap);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (Self::hash_cell(target) as usize) & mask;
        let mut first_tombstone: Option<usize> = None;
        loop {
            let slot = self.slots[idx];
            if slot.key_cell == target {
                let old = JsValue::from_bits(slot.value_bits);
                self.slots[idx].value_bits = val.to_bits();
                return Some(old);
            }
            if slot.key_cell == 0 {
                let dst = first_tombstone.unwrap_or(idx);
                if first_tombstone.is_some() {
                    self.tombstones -= 1;
                }
                self.slots[dst] = WeakMapSlot {
                    key_cell: target,
                    key_kind: key.kind() as u32,
                    value_bits: val.to_bits(),
                };
                self.live += 1;
                return None;
            }
            if slot.key_cell == WEAK_MAP_TOMBSTONE && first_tombstone.is_none() {
                first_tombstone = Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Removes `key` from the table, returning its value if present.
    /// Converts the slot to a tombstone in-place without reallocating.
    pub fn remove(&mut self, key: &Handle) -> Option<JsValue> {
        if self.live == 0 || self.slots.is_empty() {
            return None;
        }
        let target = key.index();
        if target == 0 || target == WEAK_MAP_TOMBSTONE {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (Self::hash_cell(target) as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot.key_cell == target {
                let old = JsValue::from_bits(slot.value_bits);
                self.slots[idx] = WeakMapSlot {
                    key_cell: WEAK_MAP_TOMBSTONE,
                    key_kind: 0,
                    value_bits: 0,
                };
                self.live -= 1;
                if self.live == 0 {
                    self.slots.fill(WeakMapSlot::EMPTY);
                    self.tombstones = 0;
                } else {
                    self.tombstones += 1;
                }
                return Some(old);
            }
            if slot.key_cell == 0 {
                return None;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Retains only entries satisfying `keep(key, val)`.
    /// Converts dead entries to tombstones in-place without reallocating so cached
    /// `(entries_ptr, mask)` words in the arena cell remain valid across GC sweeps.
    pub fn retain(&mut self, mut keep: impl FnMut(&Handle, &mut JsValue) -> bool) {
        if self.live == 0 {
            return;
        }
        let mut removed = 0usize;
        for slot in &mut self.slots {
            if slot.key_cell != 0 && slot.key_cell != WEAK_MAP_TOMBSTONE {
                let Some(k) = slot.key_handle() else {
                    slot.key_cell = WEAK_MAP_TOMBSTONE;
                    slot.key_kind = 0;
                    slot.value_bits = 0;
                    removed += 1;
                    continue;
                };
                let mut v = JsValue::from_bits(slot.value_bits);
                if !keep(&k, &mut v) {
                    slot.key_cell = WEAK_MAP_TOMBSTONE;
                    slot.key_kind = 0;
                    slot.value_bits = 0;
                    removed += 1;
                } else {
                    slot.value_bits = v.to_bits();
                }
            }
        }
        if removed > 0 {
            self.live -= removed;
            if self.live == 0 {
                self.slots.fill(WeakMapSlot::EMPTY);
                self.tombstones = 0;
            } else {
                self.tombstones += removed;
            }
        }
    }

    /// Iterates over all live `(key, value)` pairs.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (Handle, JsValue)> + '_ {
        self.slots.iter().filter_map(|slot| {
            if slot.key_cell != 0 && slot.key_cell != WEAK_MAP_TOMBSTONE {
                let k = slot.key_handle()?;
                Some((k, JsValue::from_bits(slot.value_bits)))
            } else {
                None
            }
        })
    }

    fn rehash(&mut self, new_cap: usize) {
        debug_assert!(new_cap.is_power_of_two() && new_cap >= 8);
        let mut new_slots = vec![WeakMapSlot::EMPTY; new_cap].into_boxed_slice();
        let mask = new_cap - 1;
        for &slot in &self.slots {
            if slot.key_cell != 0 && slot.key_cell != WEAK_MAP_TOMBSTONE {
                let mut idx = (Self::hash_cell(slot.key_cell) as usize) & mask;
                while new_slots[idx].key_cell != 0 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = slot;
            }
        }
        self.slots = new_slots;
        self.tombstones = 0;
    }
}

/// ECMAScript `WeakMap` holding weak object keys.
#[derive(Debug, Clone, Default)]
pub struct JsWeakMap {
    /// Weak key handle and associated value pairs stored in a flat open-addressed table.
    pub entries: WeakMapTable,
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
    /// Generic iterator record with `next` read once at `GetIterator` time.
    Record {
        /// Underlying iterator object (`[[Iterator]]`).
        iter: JsValue,
        /// Cached `next` method (`[[NextMethod]]`).
        next: JsValue,
    },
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
        /// Byte offset of the next character in `text`.
        index: usize,
    },
    /// Iterates `[key, value]` entries of a `Map`.
    Map {
        /// Backing map handle.
        map: Handle,
        /// Next iteration position (see [`CollectionEntries::next_from`]).
        index: usize,
    },
    /// Iterates values of a `Set`.
    Set {
        /// Backing set handle.
        set: Handle,
        /// Next iteration position (see [`CollectionEntries::next_from`]).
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
    /// `CreateAsyncFromSyncIterator`: awaits the values of a sync iterator.
    AsyncFromSync {
        /// Sync iterator object.
        sync: JsValue,
        /// Captured `next` method, or `undefined` when the engine steps `sync` itself.
        next: JsValue,
    },
}

/// ECMAScript `Iterator` helper object.
#[derive(Debug, Clone)]
pub struct JsIterator {
    /// Underlying source or lazy transform state.
    pub source: IteratorSource,
}

/// Compiled `regexr` state shared across all realms and VMs for a given `(source, flags)`.
#[derive(Debug)]
pub struct SharedCompiledRegex {
    /// Preprocessed effective pattern passed to `regexr`.
    pub effective: String,
    /// Lazily compiled `regexr::Regex` (or cached error string from compilation).
    pub compiled: std::sync::OnceLock<Result<std::sync::Arc<regexr::Regex>, String>>,
    /// Start-anchored matcher for sticky use, built on first use. Holds `None` when the
    /// pattern reads text before the match start and so cannot run on a suffix.
    pub anchored: std::sync::OnceLock<Option<std::sync::Arc<regexr::Regex>>>,
    /// Specialized matcher for anchored char-class patterns (e.g. `/^\s+|\s+$/g`).
    pub(crate) fast: Option<crate::builtins::regexp_fast::FastMatcher>,
}

impl SharedCompiledRegex {
    /// Returns the compiled `regexr::Regex`, compiling it lazily on first use.
    pub fn get_or_compile(&self) -> crate::error::EcmaResult<&std::sync::Arc<regexr::Regex>> {
        self.compiled
            .get_or_init(|| {
                crate::builtins::compile_effective_regex(&self.effective)
                    .map(std::sync::Arc::new)
                    .map_err(|err| err.to_string())
            })
            .as_ref()
            .map_err(|msg| {
                let detail = msg.strip_prefix("SyntaxError: ").unwrap_or(msg.as_str());
                crate::error::EcmaError::SyntaxError(detail.to_owned())
            })
    }
}

/// ECMAScript `RegExp` object backed by a lazily compiled `regexr::Regex`.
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
    /// Cross-realm shared lazy `regexr` state.
    pub shared: std::sync::Arc<SharedCompiledRegex>,
    /// Data derived from the pattern, shared by every object in this VM that compiled it.
    pub info: std::sync::Arc<RegExpInfo>,
}

impl JsRegExp {
    /// Returns the compiled `regexr::Regex`, compiling it lazily on first use.
    #[inline]
    pub fn regex(&self) -> crate::error::EcmaResult<&std::sync::Arc<regexr::Regex>> {
        self.shared.get_or_compile()
    }
}

/// Data derived once per VM from a `RegExp` pattern.
#[derive(Debug, Default)]
pub struct RegExpInfo {
    /// Named capture groups, or `None` when the pattern declares none.
    pub groups: Option<NamedGroups>,
}

/// The named capture groups of a pattern.
#[derive(Debug)]
pub struct NamedGroups {
    /// Each distinct name with its capture indices, in order of first occurrence.
    pub names: Box<[(String, Box<[usize]>)]>,
    /// Shape of the `groups` object, or `None` when it must be built property by property.
    pub shape: Option<ShapeId>,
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
    BigInt(crate::bigint::JsBigInt),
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

    /// Bytes stored outside the arena for this object, matching `SideTables::free_cell`.
    pub fn side_cost(&self) -> usize {
        match self {
            Self::String(s) => match s {
                JsString::Inline(_) | JsString::Cons { .. } => 0,
                JsString::Flat { text, is_ascii, .. } => {
                    let limit = if *is_ascii {
                        MAX_ARENA_ASCII_BYTES
                    } else {
                        MAX_ARENA_UTF8_BYTES
                    };
                    if text.len() > limit { text.len() } else { 0 }
                }
                JsString::Shared { text, is_ascii, .. } => {
                    let limit = if *is_ascii {
                        MAX_ARENA_ASCII_BYTES
                    } else {
                        MAX_ARENA_UTF8_BYTES
                    };
                    if text.len() > limit { text.len() } else { 0 }
                }
                JsString::Sliced {
                    byte_len, is_ascii, ..
                } => {
                    let len = *byte_len as usize;
                    let limit = if *is_ascii {
                        MAX_ARENA_ASCII_BYTES
                    } else {
                        MAX_ARENA_UTF8_BYTES
                    };
                    if len > limit { len } else { 0 }
                }
                JsString::Utf16 { units } => {
                    if units.len() > MAX_ARENA_UTF16_UNITS {
                        units.len().saturating_mul(2)
                    } else {
                        0
                    }
                }
            },
            Self::Object(o) => o.dict.as_ref().map_or(0, |d| {
                arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
            }),
            Self::Array(a) => arena_store::array_side_cost(a.len()),
            Self::Function(f) => f
                .captured_with_stack
                .as_ref()
                .map_or(0, |ws| ws.len().saturating_mul(VALUE_BYTES)),
            Self::NativeFn(_) => arena_store::NATIVE_FN_SIDE_BYTES,
            Self::Promise(p) => arena_store::promise_side_cost(p.reactions.len()),
            Self::Map(m) => arena_store::map_side_cost(m.entries.len()),
            Self::Set(s) => arena_store::set_side_cost(s.entries.len()),
            Self::Symbol(sym) => arena_store::symbol_side_cost(sym),
            Self::ArrayBuffer(buf) => buf.data.len(),
            Self::TypedArray(_) => arena_store::TYPED_ARRAY_SIDE_BYTES,
            Self::RegExp(re) => arena_store::regexp_side_cost(re),
            Self::Generator(g) => arena_store::generator_side_cost(g.regs.len()),
            Self::Proxy(_) => arena_store::PROXY_SIDE_BYTES,
            Self::WeakMap(wm) => arena_store::weak_map_side_cost(wm.entries.len()),
            Self::WeakSet(ws) => arena_store::weak_set_side_cost(ws.entries.len()),
            Self::WeakRef(_) => arena_store::WEAK_REF_SIDE_BYTES,
            Self::FinalizationRegistry(fr) => arena_store::finalization_side_cost(fr.entries.len()),
            Self::BigInt(b) => match b {
                crate::bigint::JsBigInt::Small(_) => 0,
                crate::bigint::JsBigInt::Large(l) => {
                    arena_store::large_bigint_side_cost(l.limbs.len())
                }
            },
            Self::DataView(_) => arena_store::DATA_VIEW_SIDE_BYTES,
            Self::SharedArrayBuffer(buf) => buf.len(),
            Self::Iterator(_) => arena_store::ITERATOR_SIDE_BYTES,
            Self::Context(_) => 0,
        }
    }

    /// Estimates the byte footprint accounted against `max_heap_bytes`.
    pub fn byte_size(&self) -> usize {
        HEADER_BYTES
            + match self {
                // Arena-resident slots count toward budget checking, not `side_bytes`.
                Self::Object(o) => {
                    let dict_len = o.dict.as_ref().map_or(0, |d| d.len());
                    (o.slot_len as usize)
                        .saturating_add(dict_len)
                        .saturating_mul(VALUE_BYTES)
                }
                Self::Context(c) => 8 + c.slots.len().saturating_mul(VALUE_BYTES),
                other => other.side_cost(),
            }
    }
}

/// Sentinel `shape_or_tag` meaning slow-path (dict-mode, descriptors, frozen, or non-fast object).
pub const FAST_META_SLOW: u32 = u32::MAX;

/// Sentinel `shape_or_tag` meaning a mutable, non-frozen array with direct `elements` pointer.
pub const FAST_META_ARRAY: u32 = u32::MAX - 1;

/// Sentinel `shape_or_tag` meaning a mutable, non-frozen array whose elements live inline
/// in words `HEADER_WORDS .. HEADER_WORDS + len` right after the arena cell header.
pub const FAST_META_INLINE_ARRAY: u32 = u32::MAX - 13;

/// Bit set in `FastSlotMeta::shape_or_tag` for plain objects that have no accessors
/// and no dict storage, but are frozen or carry at least one non-writable descriptor.
/// Readers (`GetPropIc` / `ProtoIc`) mask this bit off before comparing `ShapeId`;
/// writers (`SetPropIc`) leave it intact so writes always take the slow path.
pub const FAST_META_READONLY_BIT: u32 = 1 << 30;

/// Sentinel `proto_index` (low 31 bits) meaning `proto == None`.
pub(crate) const FAST_META_NO_PROTO: u32 = 0x7FFF_FFFF;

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
/// Sentinel `shape_or_tag` for an `Int8Array` view with direct backing pointer in `data_ptr`.
pub const FAST_META_TA_I8: u32 = u32::MAX - 12;

/// Number of direct-mapped entries in the VM's fast array-iterator cursor cache.
pub const FAST_ARRAY_ITER_SLOTS: usize = 8;

/// Fixed-layout (`#[repr(C)]`) cursor entry for inline Cranelift `ArrayIterator` stepping.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct FastArrayIter {
    /// Raw NaN-boxed handle bits of the live `JsIterator`, or `0` when empty.
    pub iter_bits: u64,
    /// Raw NaN-boxed handle bits of the iterated dense `Array`.
    pub array_bits: u64,
    /// Next element index to read.
    pub index: u32,
    /// Explicit padding to keep the layout 24 bytes with 8-byte alignment.
    pub _pad: u32,
}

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
#[cfg(feature = "jit")]
pub(crate) const GEN_YOUNG: u8 = 0;
/// Generation tag for slots that survived at least one GC cycle.
#[cfg(feature = "jit")]
pub(crate) const GEN_OLD: u8 = 1;

/// Cached `word1.proto` cell indices for built-in instances allocated in the current realm.
/// Updated from `RealmState` whenever a prototype is created or the active realm switches.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DefaultProtos {
    pub(crate) array: u32,
    pub(crate) promise: u32,
    pub(crate) map: u32,
    pub(crate) set: u32,
    pub(crate) typed_array: u32,
    pub(crate) typed_array_protos: [u32; 12],
    pub(crate) regexp: u32,
    pub(crate) generator: u32,
    pub(crate) async_generator: u32,
    pub(crate) weak_map: u32,
    pub(crate) weak_set: u32,
    pub(crate) weak_ref: u32,
    pub(crate) finalization_registry: u32,
    pub(crate) data_view: u32,
    pub(crate) array_buffer: u32,
    pub(crate) shared_array_buffer: u32,
}

/// Bounded generational mark-sweep heap for ECMAScript objects and captured-variable contexts.
#[derive(Debug)]
pub struct Heap {
    gc: Gc,
    tables: arena_store::SideTables,
    max_heap_bytes: usize,
    /// Non-arena bytes charged via `grow_accounting` / `shrink_accounting` and
    /// large side-table payloads (strings, arrays, buffers, maps, sets).
    side_bytes: usize,
    /// Off-heap function data bytes (bytecode, constants, inline caches) that contribute
    /// only to the full-GC trigger and never to `max_heap_bytes` / OOM checks.
    external_bytes: usize,
    /// Live-byte level at which the next full GC runs.
    next_full_trigger: usize,
    gc_runs: u64,
    full_gc_runs: u64,
    minor_gc_runs: u64,
    /// Tracked `(backing_buffer, cell)` entries for `TypedArray` arena cells so
    /// buffer detach/resize can sync inline headers in O(# live TypedArrays).
    ta_cells: Vec<(Handle, u32)>,
    /// Monotonic epoch bumped on structural changes to any marked global object
    /// (storage move/grow/free, dict conversion, shape/attr/accessor/proto/extensibility/delete).
    pub(crate) global_struct_epoch: u64,
    /// Monotonic epoch bumped on any value write or structural change to a marked global object.
    pub(crate) global_value_epoch: u64,
    /// Arena cell indices of marked realm `globalThis` objects.
    global_cells: Vec<u32>,
    /// Arena cell indices of prototypes watched by the VM's iteration-intact guard.
    /// Not a strong root; dead entries are pruned after full and minor GC.
    iter_watched_protos: Vec<u32>,
    /// Cached `entries.as_ptr()` of realm 0 `globalThis`'s `DictProperties`.
    #[cfg(feature = "jit")]
    pub(crate) root_global_dict_ptr: *mut u8,
    /// Cached `entries.len()` of realm 0 `globalThis`'s `DictProperties`.
    #[cfg(feature = "jit")]
    pub(crate) root_global_dict_len: u32,
    /// Cached `word1.proto` cell indices for built-in instances allocated in the current realm.
    /// Updated from `RealmState` whenever a prototype is created or the active realm switches.
    default_protos: DefaultProtos,
    /// Test-only countdown: when `Some(1)`, the next `check_budget` call returns `OutOfMemory`.
    #[cfg(test)]
    fail_check_budget_after: std::cell::Cell<Option<usize>>,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_HEAP_BYTES)
    }
}

impl Heap {
    /// Creates a heap capped at `max_heap_bytes`.
    pub fn new(max_heap_bytes: usize) -> Self {
        let arena_bytes =
            (max_heap_bytes.saturating_add(max_heap_bytes / 2) as u64).min(2 * 1024 * 1024 * 1024);
        #[allow(clippy::unreachable)]
        let gc = Gc::new(GcConfig::new(arena_bytes)).unwrap_or_else(|_| {
            Gc::new(GcConfig::new(DEFAULT_MAX_HEAP_BYTES as u64)).unwrap_or_else(|_| unreachable!())
        });
        Self {
            gc,
            tables: arena_store::SideTables::new(),
            max_heap_bytes,
            side_bytes: 0,
            external_bytes: 0,
            next_full_trigger: Self::initial_full_trigger(0, max_heap_bytes),
            gc_runs: 0,
            full_gc_runs: 0,
            minor_gc_runs: 0,
            ta_cells: Vec::new(),
            global_struct_epoch: 1,
            global_value_epoch: 1,
            global_cells: Vec::new(),
            iter_watched_protos: Vec::new(),
            #[cfg(feature = "jit")]
            root_global_dict_ptr: std::ptr::null_mut(),
            #[cfg(feature = "jit")]
            root_global_dict_len: 0,
            default_protos: DefaultProtos::default(),
            #[cfg(test)]
            fail_check_budget_after: std::cell::Cell::new(None),
        }
    }

    /// Records `handle`'s arena cell index as a realm global object so mutations
    /// to its property storage or values advance the global epoch counters.
    pub(crate) fn mark_global_object(&mut self, handle: Handle) {
        let cell = handle.index();
        if !self.global_cells.contains(&cell) {
            self.global_cells.push(cell);
        }
        arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::HAS_SPARSE_DATA, true);
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            self.sync_dict_cell_meta(cell);
        }
        #[cfg(feature = "jit")]
        self.refresh_root_global_dict_cache();
    }

    /// Synchronizes `DictProperties::fast_ok`/probe table and caches the boxed
    /// `DictProperties` raw pointer in `OBJ_INLINE_OFFSET` for a `DICT_MODE` cell.
    #[inline]
    pub(crate) fn sync_dict_cell_meta(&mut self, cell: u32) {
        let flags = self.gc.flags(cell);
        let fast_ok = !self.is_global_cell(cell)
            && !flags.contains(CellFlags::HAS_HOST_DATA)
            && !flags.contains(CellFlags::HOST_COLLECTION);
        let Some(dict) = self.tables.dict_props.get_mut(&cell) else {
            self.gc.write_raw(cell, arena_store::OBJ_INLINE_OFFSET, 0);
            return;
        };
        dict.fast_ok = u8::from(fast_ok);
        if fast_ok && dict.fast_ptr == 0 && !dict.is_empty() {
            dict.rebuild_fast_slots();
        } else if !fast_ok && dict.fast_ptr != 0 {
            dict.clear_fast_slots();
        }
        let raw = Box::as_ref(dict) as *const DictProperties as u64;
        self.gc.write_raw(cell, arena_store::OBJ_INLINE_OFFSET, raw);
    }

    /// Fast O(1) cell-flag pre-check for `realm_of_global_this`.
    #[inline]
    pub(crate) fn is_maybe_global_this(&self, handle: Handle) -> bool {
        self.gc
            .flags(handle.index())
            .contains(CellFlags::HAS_SPARSE_DATA)
    }

    /// Refreshes the cached `(ptr, len)` for realm 0 `globalThis`'s `DictProperties::entries`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn refresh_root_global_dict_cache(&mut self) {
        if let Some(cell) = self.global_cells.first().copied()
            && self.gc.is_allocated(cell)
            && self.gc.kind(cell) == HeapKind::Object as u8
            && self.gc.flags(cell).contains(CellFlags::DICT_MODE)
            && let Some(dict) = self.tables.dict_props.get(&cell)
        {
            let (ptr, len) = dict.entries_ptr_len();
            self.root_global_dict_ptr = ptr;
            self.root_global_dict_len = len;
            return;
        }
        self.root_global_dict_ptr = std::ptr::null_mut();
        self.root_global_dict_len = 0;
    }

    /// Returns `true` if `cell` is a marked realm global object.
    #[inline]
    pub(crate) fn is_global_cell(&self, cell: u32) -> bool {
        self.global_cells.first().copied() == Some(cell)
            || (self.global_cells.len() > 1 && self.global_cells[1..].contains(&cell))
    }

    /// Advances `global_value_epoch`, skipping `0` so zeroed IC slots always miss.
    #[inline]
    pub(crate) fn bump_global_value_epoch(&mut self) {
        self.global_value_epoch = self.global_value_epoch.wrapping_add(1).max(1);
    }

    /// Advances `global_struct_epoch` and `global_value_epoch`, skipping `0`.
    #[inline]
    pub(crate) fn bump_global_struct_epoch(&mut self) {
        self.global_struct_epoch = self.global_struct_epoch.wrapping_add(1).max(1);
        self.bump_global_value_epoch();
        #[cfg(feature = "jit")]
        self.refresh_root_global_dict_cache();
    }

    /// Bumps `global_struct_epoch` (and `global_value_epoch`) if `cell` is a global object.
    #[inline]
    pub(crate) fn note_global_struct_change(&mut self, cell: u32) {
        if self.is_global_cell(cell)
            || (self.gc.is_allocated(cell) && self.gc.flags(cell).contains(CellFlags::IS_PROTOTYPE))
        {
            self.bump_global_struct_epoch();
        }
    }

    /// Bumps `global_value_epoch` if `cell` is a global object.
    #[inline]
    pub(crate) fn note_global_value_change(&mut self, cell: u32) {
        if self.is_global_cell(cell) {
            self.bump_global_value_epoch();
        }
    }

    /// Sets the embedder internal slot at heap index `idx`.
    ///
    /// Ignored when `idx` is not an allocated cell, so a stale handle cannot
    /// attach a value to the next object at that offset.
    #[inline]
    pub(crate) fn set_embedder_slot(&mut self, idx: u32, val: u64) {
        if !self.gc.is_allocated(idx) {
            return;
        }
        let words = self.arena_words();
        if let Some(slot) = self.tables.embedder_slots_mut(words).get_mut(idx as usize) {
            *slot = val;
        }
    }

    /// Returns the arena length in words, the number of embedder slots.
    fn arena_words(&self) -> usize {
        self.gc.mask() as usize + 1
    }

    /// Reads the embedder internal slot at heap index `idx`, returning `0` if unset.
    #[inline]
    pub(crate) fn get_embedder_slot(&self, idx: u32) -> u64 {
        self.tables
            .embedder_slots
            .as_ref()
            .and_then(|slots| slots.get(idx as usize))
            .copied()
            .unwrap_or(0)
    }

    /// Returns the base and length of the embedder slots, indexed by
    /// [`Handle::index`], for fast host functions.
    ///
    /// The base stays valid for the life of the heap.
    #[inline]
    pub(crate) fn embedder_slots_raw(&mut self) -> (*mut u64, usize) {
        let words = self.arena_words();
        let slots = self.tables.embedder_slots_mut(words);
        (slots.as_mut_ptr(), slots.len())
    }

    /// Returns the number of usable arena blocks currently backing cells.
    #[inline]
    pub fn arena_blocks_count(&self) -> u32 {
        self.gc.arena_used_blocks()
    }

    /// Returns the total number of block metadata slots in the arena.
    #[inline]
    pub fn arena_total_blocks(&self) -> u32 {
        self.gc.arena_total_blocks()
    }

    /// Returns the virtual capacity of the word arena in bytes.
    #[inline]
    pub fn arena_capacity_bytes(&self) -> u64 {
        self.gc.arena_capacity_bytes()
    }

    /// Returns the bytes covered by currently active arena blocks.
    #[inline]
    pub fn arena_committed_bytes(&self) -> u64 {
        self.gc.arena_used_bytes()
    }

    /// Returns the capacity of the GC block metadata table in bytes.
    #[inline]
    pub fn arena_meta_bytes(&self) -> u64 {
        self.gc.arena_meta_bytes()
    }

    /// Returns exact bytes held by allocated cells inside the arena.
    #[inline]
    pub fn arena_live_bytes(&self) -> u64 {
        self.gc.live_bytes()
    }

    /// Returns non-arena side-table bytes currently accounted by the heap.
    #[inline]
    pub fn side_tables_bytes(&self) -> usize {
        self.side_bytes
    }

    /// Returns the allocated capacity of the embedder slot array in bytes (`0` if unallocated).
    #[inline]
    pub fn embedder_slots_cap_bytes(&self) -> usize {
        self.tables
            .embedder_slots
            .as_ref()
            .map_or(0, |slots| slots.len() * std::mem::size_of::<u64>())
    }

    /// Sets the `[[ArrayBufferMaxByteLength]]` internal slot for a growable `SharedArrayBuffer`.
    #[inline]
    pub(crate) fn set_sab_max_byte_length(&mut self, handle: Handle, max_len: usize) {
        self.tables
            .sab_max_byte_lengths
            .insert(handle.index(), max_len);
    }

    /// Returns the `[[ArrayBufferMaxByteLength]]` internal slot for a growable `SharedArrayBuffer`,
    /// or `None` if fixed-length.
    #[inline]
    pub(crate) fn sab_max_byte_length(&self, handle: Handle) -> Option<usize> {
        self.tables
            .sab_max_byte_lengths
            .get(&handle.index())
            .copied()
    }

    /// Stubbed for Item 8 JIT cutover.
    #[cfg(feature = "jit")]
    pub(crate) fn enable_fast_meta(&mut self) {}

    /// Synchronizes inline arena headers for all live `TypedArray` views backed by `buf_h`,
    /// pruning any entries whose arena cells have been freed.
    pub fn sync_typed_arrays_for_buffer(&mut self, buf_h: Handle) {
        if self.ta_cells.is_empty() {
            return;
        }
        let mut i = 0;
        while i < self.ta_cells.len() {
            let (entry_buf, cell) = self.ta_cells[i];
            if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::TypedArray as u8 {
                self.ta_cells.swap_remove(i);
                continue;
            }
            if entry_buf == buf_h {
                arena_store::sync_typed_array_cell(&mut self.gc, &self.tables, cell);
            }
            i += 1;
        }
    }

    /// Test helper for single-word conservative stack scanning.
    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn find_live_handle_for_stack_word(&self, word: u64, out: &mut impl FnMut(Handle)) {
        let (arena_base, arena_end, max_cell_words) = self.stack_scan_bounds();
        self.find_live_handle_for_stack_word_fast(word, arena_base, arena_end, max_cell_words, out);
    }

    /// Returns `(arena_base, arena_end, max_cell_words)` for conservative native-stack scanning.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn stack_scan_bounds(&self) -> (usize, usize, u32) {
        let (base, end) = self.gc.arena_byte_range();
        (base, end, self.gc.arena_used_words())
    }

    /// Fast path for conservative stack scanning with hoisted arena bounds.
    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(crate) fn find_live_handle_for_stack_word_fast(
        &self,
        word: u64,
        arena_base: usize,
        arena_end: usize,
        max_cell_words: u32,
        out: &mut impl FnMut(Handle),
    ) {
        if word == 0 {
            return;
        }
        // Fast-reject immediate non-handle NaN-boxed constants (BOOL, NULL, UNDEFINED, EMPTY).
        let tag_hi = word >> 48;
        if (0xfffa..=0xfffc).contains(&tag_hi) || tag_hi == 0xfffe {
            return;
        }
        // 1) Boxed JsValue handle.
        if let Some(h) = JsValue::from_bits(word).as_handle() {
            let idx = h.index();
            if idx < max_cell_words && self.gc.is_live(idx) && self.gc.kind(idx) == h.kind() as u8 {
                out(h);
                return;
            }
        }
        // 2) Interior pointer into the GC arena.
        let addr = word as usize;
        if addr >= arena_base
            && addr < arena_end
            && let Some(cell) = self.gc.find_live_cell_for_ptr(addr)
            && let Some(kind) = arena_store::heap_kind_from_u8(self.gc.kind(cell))
        {
            out(Handle::new(kind, cell));
            return;
        }
        // 3) Raw 32-bit cell index in low and/or high half.
        let lo = word as u32;
        if lo != 0
            && lo < max_cell_words
            && self.gc.is_live(lo)
            && let Some(kind) = arena_store::heap_kind_from_u8(self.gc.kind(lo))
        {
            out(Handle::new(kind, lo));
        }
        let hi = (word >> 32) as u32;
        if hi != 0
            && hi < max_cell_words
            && self.gc.is_live(hi)
            && let Some(kind) = arena_store::heap_kind_from_u8(self.gc.kind(hi))
        {
            out(Handle::new(kind, hi));
        }
    }

    /// Synchronizes inline arena hot fields for `Array`, `Function`, and `TypedArray` cells.
    #[inline]
    pub(crate) fn refresh_fast_meta(&mut self, handle: Handle) {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return;
        }
        match arena_store::heap_kind_from_u8(self.gc.kind(cell)) {
            Some(HeapKind::Array) => {
                if !self.gc.flags(cell).contains(arena_store::ARRAY_FLAG_INLINE) {
                    let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
                    if let Some(elems) = self.tables.arrays.get(idx) {
                        arena_store::sync_array_cell(&mut self.gc, cell, elems);
                    }
                }
            }
            Some(HeapKind::Function) => fn_cell::sync_direct_flag(&mut self.gc, cell),
            Some(HeapKind::TypedArray) => {
                arena_store::sync_typed_array_cell(&mut self.gc, &self.tables, cell);
            }
            _ => {}
        }
    }

    /// Stubbed for Item 8 JIT cutover.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn refresh_fast_meta_if_slow(&mut self, _handle: Handle) {}

    /// Reads a plain object slot value from inline or overflow storage.
    #[inline]
    pub(crate) fn get_object_slot(&self, handle: Handle, slot: u32) -> Option<JsValue> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Object as u8 {
            return None;
        }
        arena_store::read_obj_slot(&self.gc, cell, slot)
    }

    /// Demotes an array cell's shape word from `FAST_META_ARRAY` to `FAST_META_SLOW`.
    #[inline]
    pub(crate) fn mark_array_slow(&mut self, handle: Handle) {
        if handle.kind() == HeapKind::Array {
            self.gc.set_shape(handle.index(), FAST_META_SLOW);
        }
    }

    /// Updates the cached default prototype cell indices used when allocating built-in instances.
    #[inline]
    pub(crate) fn set_default_protos(&mut self, protos: DefaultProtos) {
        self.default_protos = protos;
    }

    /// Reads the raw `Header::proto` cell index (`0` when unset or `null`).
    #[inline]
    pub(crate) fn cell_proto_index(&self, handle: Handle) -> u32 {
        self.gc.proto(handle.index())
    }

    /// Reads the raw `Header::shape` / `FAST_META_*` tag for `handle`.
    #[inline]
    #[cfg(feature = "jit")]
    pub(crate) fn fast_meta_of(&self, handle: Handle) -> u32 {
        let cell = handle.index();
        if self.gc.is_allocated(cell) {
            self.gc.shape(cell)
        } else {
            FAST_META_SLOW
        }
    }

    /// Updates a cell's `Header::proto` field with the GC write barrier.
    #[inline]
    pub(crate) fn set_cell_proto(&mut self, handle: Handle, proto: Option<Handle>) {
        let cell = handle.index();
        self.gc.set_proto(cell, proto.map_or(0, Handle::index));
        self.note_global_struct_change(cell);
    }

    /// Restores an array cell's shape word from `FAST_META_SLOW` back to `FAST_META_ARRAY`
    /// (or `FAST_META_INLINE_ARRAY` if inline) after removing its property bag.
    #[inline]
    pub(crate) fn mark_array_fast(&mut self, handle: Handle) {
        if handle.kind() != HeapKind::Array {
            return;
        }
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.shape(cell) != FAST_META_SLOW {
            return;
        }
        let shape = if self.gc.flags(cell).contains(arena_store::ARRAY_FLAG_INLINE) {
            FAST_META_INLINE_ARRAY
        } else {
            FAST_META_ARRAY
        };
        self.gc.set_shape(cell, shape);
    }

    /// Demotes a `Map` or `Set` cell's shape word from `0` to `FAST_META_SLOW`.
    #[inline]
    pub(crate) fn mark_collection_slow(&mut self, handle: Handle) {
        if matches!(handle.kind(), HeapKind::Map | HeapKind::Set) {
            self.gc.set_shape(handle.index(), FAST_META_SLOW);
        }
    }

    /// Restores a `Map` or `Set` cell's shape word from `FAST_META_SLOW` back to `0`.
    #[inline]
    pub(crate) fn mark_collection_fast(&mut self, handle: Handle) {
        if !matches!(handle.kind(), HeapKind::Map | HeapKind::Set) {
            return;
        }
        let cell = handle.index();
        if self.gc.is_allocated(cell) && self.gc.shape(cell) == FAST_META_SLOW {
            self.gc.set_shape(cell, 0);
        }
    }

    /// Demotes a built-in instance cell's shape word to `FAST_META_SLOW` when a custom
    /// prototype is attached via `set_instance_proto`.
    #[inline]
    pub(crate) fn mark_builtin_slow(&mut self, handle: Handle) {
        self.gc.set_shape(handle.index(), FAST_META_SLOW);
    }

    /// Restores a built-in instance cell's shape word from `FAST_META_SLOW` back to `0`.
    #[inline]
    pub(crate) fn mark_builtin_fast(&mut self, handle: Handle) {
        let cell = handle.index();
        if self.gc.is_allocated(cell) && self.gc.shape(cell) == FAST_META_SLOW {
            self.gc.set_shape(cell, 0);
        }
    }

    /// Copies shape, inline slots, and overflow slots from `src` into `dst`.
    #[inline]
    pub(crate) fn clone_object_slots_into(&mut self, src: Handle, dst: Handle, shape: ShapeId) {
        let src_cell = src.index();
        let dst_cell = dst.index();
        if src_cell == dst_cell
            || !self.gc.is_allocated(src_cell)
            || !self.gc.is_allocated(dst_cell)
            || self.gc.kind(src_cell) != HeapKind::Object as u8
            || self.gc.kind(dst_cell) != HeapKind::Object as u8
        {
            return;
        }
        let slot_len = self.gc.read(src_cell, arena_store::OBJ_SLOT_LEN_OFFSET) as u32;
        self.gc.set_shape(dst_cell, shape.0);
        for i in 0..slot_len {
            if let Some(val) = arena_store::read_obj_slot(&self.gc, src_cell, i) {
                let _ =
                    arena_store::write_obj_slot(&mut self.gc, &mut self.tables, dst_cell, i, val);
            }
        }
        self.gc
            .write_raw(dst_cell, arena_store::OBJ_SLOT_LEN_OFFSET, slot_len as u64);
        self.gc.barrier(dst_cell);
        self.note_global_struct_change(dst_cell);
    }

    /// Copies inline slots from `src1`, applies a cached inline `(dst_slot, src_slot)` plan
    /// from `src2`, writes `final_shape` and `final_slot_count`, and emits one write barrier.
    ///
    /// Caller guarantees `dst`, `src1`, and `src2` are distinct plain non-global objects,
    /// `src1_len <= INLINE_PROP_SLOTS`, `final_slot_count <= INLINE_PROP_SLOTS`, and every
    /// `(dst_slot, src_slot)` in `copies` is `< INLINE_PROP_SLOTS`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "jit")]
    pub(crate) fn copy_assign_plan_inline(
        &mut self,
        dst: Handle,
        src1: Handle,
        src1_len: u32,
        src2: Handle,
        final_shape: ShapeId,
        final_slot_count: u32,
        copies: &[(u16, u16)],
    ) {
        let dst_cell = dst.index();
        let src1_cell = src1.index();
        let src2_cell = src2.index();
        self.gc.set_shape(dst_cell, final_shape.0);
        for i in 0..src1_len {
            let bits = self.gc.read(src1_cell, arena_store::OBJ_INLINE_OFFSET + i);
            self.gc
                .write_value(dst_cell, arena_store::OBJ_INLINE_OFFSET + i, bits);
        }
        for &(dst_slot, src_slot) in copies {
            let bits = self.gc.read(
                src2_cell,
                arena_store::OBJ_INLINE_OFFSET + u32::from(src_slot),
            );
            self.gc.write_value(
                dst_cell,
                arena_store::OBJ_INLINE_OFFSET + u32::from(dst_slot),
                bits,
            );
        }
        self.gc.write_raw(
            dst_cell,
            arena_store::OBJ_SLOT_LEN_OFFSET,
            u64::from(final_slot_count),
        );
        self.gc.barrier(dst_cell);
    }

    /// Returns a mutable pointer to the GC arena base for JIT code.
    #[inline]
    pub fn arena_base_mut(&mut self) -> *mut u64 {
        self.gc.base_ptr_mut()
    }

    /// Returns the GC arena index mask (`len_words - 1`) for JIT code.
    #[inline]
    pub fn arena_mask(&self) -> u32 {
        self.gc.mask()
    }

    /// Records `idx` in `gc`'s sticky-mark remembered set if it belongs to the old generation.
    #[inline]
    pub(crate) fn write_barrier(&mut self, idx: usize) {
        self.gc.barrier(idx as u32);
    }

    /// Overwrites an existing plain object slot in place.
    #[inline]
    pub(crate) fn set_object_slot_in_place(
        &mut self,
        handle: Handle,
        slot: u32,
        val: JsValue,
    ) -> bool {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Object as u8 {
            return false;
        }
        let ok = arena_store::write_obj_slot_in_place(&mut self.gc, cell, slot, val);
        if ok {
            self.note_global_value_change(cell);
        }
        ok
    }

    /// Stubbed for Item 8 JIT cutover.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn inline_slots_raw(&mut self) -> *mut u64 {
        std::ptr::null_mut()
    }

    /// Stubbed for Item 8 JIT cutover.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn fast_meta_raw(&self) -> (*const FastSlotMeta, usize) {
        (std::ptr::null(), 0)
    }

    /// Stubbed for Item 8 JIT cutover.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn slot_gen_raw(&mut self) -> *mut u8 {
        std::ptr::null_mut()
    }

    /// Returns the addresses that JIT inline object allocation reads and updates.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_alloc_state(
        &mut self,
        object_proto: Option<Handle>,
        array_proto: Option<Handle>,
    ) -> crate::jit::JitAllocState {
        let nursery_budget = self.gc.policy().nursery_budget();
        let (cursors, live_bytes, allocated_since_gc, gc_stress) = self.gc.inline_alloc_ptrs();
        crate::jit::JitAllocState {
            cursors,
            live_bytes,
            allocated_since_gc,
            gc_stress,
            side_bytes: std::ptr::addr_of!(self.side_bytes),
            next_full_trigger: std::ptr::addr_of!(self.next_full_trigger),
            nursery_budget,
            object_proto: u64::from(object_proto.map_or(0, Handle::index)),
            array_proto: u64::from(array_proto.map_or(0, Handle::index)),
        }
    }

    /// Returns the number of bytes currently considered live on the heap.
    #[inline]
    pub fn live_bytes(&self) -> usize {
        (self.gc.live_bytes() as usize).saturating_add(self.side_bytes)
    }

    /// Returns tracked off-heap function data bytes (counted in the full-GC trigger only).
    #[inline]
    pub const fn external_bytes(&self) -> usize {
        self.external_bytes
    }

    /// Replaces the tracked external-bytes counter.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn set_external_bytes(&mut self, bytes: usize) {
        self.external_bytes = bytes;
    }

    /// Adds `delta` to the tracked external-bytes counter.
    #[inline]
    pub(crate) fn add_external_bytes(&mut self, delta: usize) {
        self.external_bytes = self.external_bytes.saturating_add(delta);
    }

    /// Subtracts `delta` from the tracked external-bytes counter.
    #[inline]
    pub(crate) fn sub_external_bytes(&mut self, delta: usize) {
        debug_assert!(
            delta <= self.external_bytes,
            "external_bytes underflow: delta={delta} > external_bytes={}",
            self.external_bytes
        );
        self.external_bytes = self.external_bytes.saturating_sub(delta);
    }

    /// Returns `live_bytes + external_bytes`, used solely for full-GC triggering.
    #[inline]
    fn full_trigger_bytes(&self) -> usize {
        self.live_bytes().saturating_add(self.external_bytes)
    }

    /// Recomputes `next_full_trigger` after dead prototypes release external bytes.
    pub(crate) fn update_full_trigger_after_external_reclaim(
        &mut self,
        heap_reclaimed: usize,
        ext_reclaimed: usize,
        total_before: usize,
    ) {
        self.next_full_trigger = Self::trigger_after_full_gc(
            self.full_trigger_bytes(),
            heap_reclaimed.saturating_add(ext_reclaimed),
            total_before,
            self.max_heap_bytes,
        );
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
        let live = self.live_bytes();
        self.next_full_trigger =
            Self::initial_full_trigger(live.saturating_add(self.external_bytes), max_heap_bytes);
        self.gc
            .set_heap_budget(max_heap_bytes.saturating_sub(live) as u64);
    }

    /// Returns the hard allocation ceiling (`2 * max_heap_bytes`, saturating).
    #[inline]
    pub const fn hard_limit(&self) -> usize {
        self.max_heap_bytes.saturating_mul(2)
    }

    /// Returns `true` when live bytes exceed the soft heap cap `max_heap_bytes`.
    #[inline]
    pub fn over_limit(&self) -> bool {
        self.live_bytes() > self.max_heap_bytes
    }

    /// Returns the number of completed mark-sweep GC cycles (major and minor combined).
    #[inline]
    pub const fn gc_runs(&self) -> u64 {
        self.gc_runs
    }

    /// Returns the number of completed full (major) GC cycles.
    #[inline]
    pub const fn full_gc_runs(&self) -> u64 {
        self.full_gc_runs
    }

    /// Returns the number of completed minor (young-generation) GC cycles.
    #[inline]
    pub const fn minor_gc_runs(&self) -> u64 {
        self.minor_gc_runs
    }

    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn gc(&self) -> &crate::gc::Gc {
        &self.gc
    }

    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn gc_mut(&mut self) -> &mut crate::gc::Gc {
        &mut self.gc
    }

    /// Returns the number of live `NativeFn` slots with attached GC roots.
    pub fn native_fn_roots_len(&self) -> usize {
        self.tables.native_fn_roots.len()
    }

    /// Allocates a [`HeapObject::NativeFn`] with extra GC roots kept alive as long as the function lives.
    pub(crate) fn alloc_native_fn_rooted(
        &mut self,
        id: NativeFnId,
        roots: Box<[JsValue]>,
    ) -> EcmaResult<Handle> {
        let h = self.alloc(HeapObject::NativeFn(id))?;
        if !roots.is_empty() {
            self.tables.native_fn_roots.insert(h.index(), roots);
        }
        Ok(h)
    }

    /// Computes the full-GC trigger from live bytes without applying the thrash guard.
    ///
    /// Formula: `max(min(max(2 * live, MIN_FULL_GC_TRIGGER), cap), live + min(cap / 16, MAX_FULL_GC_TRIGGER_FLOOR))`.
    const fn initial_full_trigger(live: usize, max_heap_bytes: usize) -> usize {
        let grown = live.saturating_mul(2);
        let target = if grown > MIN_FULL_GC_TRIGGER {
            grown
        } else {
            MIN_FULL_GC_TRIGGER
        };
        let capped = if target < max_heap_bytes {
            target
        } else {
            max_heap_bytes
        };
        let floor_step = max_heap_bytes / 16;
        let floor_inc = if floor_step < MAX_FULL_GC_TRIGGER_FLOOR {
            floor_step
        } else {
            MAX_FULL_GC_TRIGGER_FLOOR
        };
        let floor = live.saturating_add(floor_inc);
        if capped > floor { capped } else { floor }
    }

    /// Computes the next full-GC trigger from the result of a full GC.
    ///
    /// Growth: `max(min(max(2 * live_after, MIN_FULL_GC_TRIGGER), cap), live_after + min(cap / 16, MAX_FULL_GC_TRIGGER_FLOOR))`.
    /// Thrash guard: a GC that frees under 1/16 of `live_before` replaces the `min(..)` term
    /// with `min(live_after * 3, max_heap_bytes)`, still keeping the `live_after + min(cap / 16, 16 MiB)` progress floor.
    const fn trigger_after_full_gc(
        live_after: usize,
        freed: usize,
        live_before: usize,
        max_heap_bytes: usize,
    ) -> usize {
        let base = if freed.saturating_mul(16) < live_before {
            let tripled = live_after.saturating_mul(3);
            if tripled < max_heap_bytes {
                tripled
            } else {
                max_heap_bytes
            }
        } else {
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
        };
        let floor_step = max_heap_bytes / 16;
        let floor_inc = if floor_step < MAX_FULL_GC_TRIGGER_FLOOR {
            floor_step
        } else {
            MAX_FULL_GC_TRIGGER_FLOOR
        };
        let floor = live_after.saturating_add(floor_inc);
        if base > floor { base } else { floor }
    }

    /// Returns the live-byte level at which the next full GC runs.
    #[inline]
    pub const fn next_full_trigger(&self) -> usize {
        self.next_full_trigger
    }

    /// Returns `true` when the young-generation nursery has reached its budget (or stress mode is on).
    #[inline]
    fn nursery_full(&self) -> bool {
        self.gc.should_stress_gc()
            || self.gc.allocated_since_gc() >= self.gc.policy().nursery_budget()
    }

    /// Returns `true` when arena live bytes reach half of the arena capacity
    /// while new young allocations exist (relevant for caps above 256 MiB).
    #[inline]
    fn arena_pressure(&self) -> bool {
        let arena_bytes = (self.arena_words() as u64).saturating_mul(8);
        self.gc.allocated_since_gc() > 0 && self.gc.live_bytes() >= arena_bytes / 2
    }

    /// Returns `true` when minor GC preconditions are satisfied.
    #[inline]
    pub(crate) fn can_minor_collect(&self) -> bool {
        self.max_heap_bytes > 0
            && self.full_trigger_bytes() < self.next_full_trigger
            && !self.arena_pressure()
            && self.nursery_full()
    }

    /// Returns `true` when young allocations, live bytes, or arena pressure
    /// reach their collection threshold.
    ///
    /// `Heap` is the sole owner of collection decisions; `GcPolicy` is left
    /// unchanged because `tests/gc/` tests it directly.
    #[inline]
    pub fn should_collect(&self) -> bool {
        self.max_heap_bytes > 0
            && (self.nursery_full()
                || self.full_trigger_bytes() >= self.next_full_trigger
                || self.arena_pressure())
    }

    /// Returns `true` when GC stress mode is enabled.
    #[inline]
    pub(crate) fn gc_stress(&self) -> bool {
        self.gc.gc_stress()
    }

    /// Turns stress mode on or off: every safepoint collects.
    pub(crate) fn set_gc_stress(&mut self, on: bool) {
        self.gc.set_gc_stress(on);
    }

    /// Sets the number of stress checks between stress GCs (values `< 1` are clamped to `1`).
    pub(crate) fn set_gc_stress_interval(&mut self, interval: u32) {
        self.gc.set_gc_stress_interval(interval);
    }

    /// Returns `true` when GC stress mode should trigger a collection on this check.
    #[inline]
    pub(crate) fn should_stress_gc(&self) -> bool {
        self.gc.should_stress_gc()
    }

    /// Enables or disables post-minor-GC verification of outgoing edges from live `Old` cells.
    #[cfg(any(test, feature = "gc-verify-edges"))]
    pub fn set_verify_minor_gc_edges(&mut self, enabled: bool) {
        self.gc.set_verify_minor_gc_edges(enabled);
    }

    /// Test-only hook: forces the `n`-th (1-indexed) `check_budget` call to return `OutOfMemory`.
    #[cfg(test)]
    pub(crate) fn set_fail_check_budget_after(&self, n: Option<usize>) {
        self.fail_check_budget_after.set(n);
    }

    /// Checks whether adding `extra` bytes would exceed the hard allocation limit (`2 * max_heap_bytes`).
    ///
    /// The soft cap `max_heap_bytes` is enforced at safepoints after collection; allocations
    /// may transiently exceed it up to `hard_limit()` between safepoints.
    pub fn check_budget(&self, extra: usize) -> EcmaResult<()> {
        #[cfg(test)]
        if let Some(rem) = self.fail_check_budget_after.get() {
            if rem <= 1 {
                self.fail_check_budget_after.set(None);
                return Err(EcmaError::OutOfMemory);
            }
            self.fail_check_budget_after.set(Some(rem - 1));
        }
        match self.live_bytes().checked_add(extra) {
            Some(total) if total <= self.hard_limit() => Ok(()),
            _ => Err(EcmaError::OutOfMemory),
        }
    }

    /// Drains side-table payload bytes freed by lazy or eager sweeping.
    #[inline]
    fn drain_freed_side_bytes(&mut self) -> usize {
        let freed = self.tables.take_freed_side_bytes();
        debug_assert!(
            freed <= self.side_bytes,
            "side_bytes underflow in drain_freed_side_bytes: freed={freed} > side_bytes={}",
            self.side_bytes
        );
        self.side_bytes = self.side_bytes.saturating_sub(freed);
        freed
    }

    /// Verifies that `side_bytes` exactly matches the sum of live external payloads.
    ///
    /// Call after a full GC so no swept-pending cells remain in the side tables.
    pub fn audit_side_bytes(&self) -> Result<(), String> {
        let expected = self.tables.total_side_bytes();
        let actual = self.side_bytes;
        if actual != expected {
            Err(format!(
                "side_bytes mismatch after full GC: tracked={actual}, live_sum={expected}, diff={}",
                actual as i128 - expected as i128
            ))
        } else {
            Ok(())
        }
    }

    /// Allocates an arena cell without triggering GC, returning `OutOfMemory` on exhaustion.
    #[inline(always)]
    fn alloc_arena_cell(&mut self, words: u32, init: CellInit) -> EcmaResult<u32> {
        if let Some(cell) = self.gc.try_bump_small(words, init) {
            return Ok(cell);
        }
        self.alloc_arena_cell_slow(words, init)
    }

    #[cold]
    #[inline(never)]
    fn alloc_arena_cell_slow(&mut self, words: u32, init: CellInit) -> EcmaResult<u32> {
        let mut host = arena_store::SweepHost(&mut self.tables);
        let res = self
            .gc
            .alloc_without_gc(&mut host, words, init)
            .map_err(|_| EcmaError::OutOfMemory);
        self.drain_freed_side_bytes();
        res
    }

    /// Refreshes the cached flat table `(entries_ptr, mask)` words in a `WeakMap` arena cell.
    #[inline]
    pub fn sync_weak_map_cell(&mut self, h: Handle) {
        let cell = h.index();
        let payload_idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        let (ptr, mask) = self
            .tables
            .weak_maps
            .get(payload_idx)
            .map_or((std::ptr::null(), 0u32), |wm| wm.entries.raw_parts());
        self.gc
            .write_raw(cell, arena_store::WEAKMAP_ENTRIES_PTR_OFFSET, ptr as u64);
        self.gc
            .write_raw(cell, arena_store::WEAKMAP_MASK_OFFSET, u64::from(mask));
    }

    /// Helper for allocating any side-table-backed cell.
    #[inline]
    fn alloc_payload_cell(
        &mut self,
        kind: HeapKind,
        payload_idx: u32,
        proto: u32,
        side_cost: usize,
    ) -> EcmaResult<Handle> {
        let init = CellInit::new(kind as u8).with_proto(proto);
        let cell = self.alloc_arena_cell(arena_store::PAYLOAD_CELL_WORDS, init)?;
        self.gc
            .write_raw(cell, arena_store::PAYLOAD_INDEX_OFFSET, payload_idx as u64);
        self.side_bytes = self.side_bytes.saturating_add(side_cost);
        Ok(Handle::new(kind, cell))
    }

    /// Allocates a flat ASCII string cell directly in the arena (or `LARGE_FLAT` above [`MAX_ARENA_ASCII_BYTES`]).
    #[inline]
    fn alloc_flat_ascii_cell(
        &mut self,
        bytes: &[u8],
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        if bytes.len() > MAX_ARENA_ASCII_BYTES {
            let utf16_len = bytes.len().min(u32::MAX as usize) as u32;
            return self.alloc_large_utf8_cell(
                bytes.to_vec().into_boxed_slice(),
                true,
                utf16_len,
                hash,
                atom_raw,
            );
        }
        self.check_budget(HEADER_BYTES)?;
        let flags = CellFlags::from_bits(STR_KIND_FLAT_ASCII | STR_FLAG_ASCII.bits());
        let init = CellInit::new(HeapKind::String as u8)
            .with_shape(hash)
            .with_flags(flags);
        let cell = self.alloc_arena_cell(arena_store::flat_ascii_cell_words(bytes.len()), init)?;
        let utf16_len = bytes.len() as u32;
        self.gc.write_raw(
            cell,
            1,
            crate::gc::header::encode_word1(atom_raw, utf16_len),
        );
        arena_store::write_arena_bytes(&mut self.gc, cell, STR_WORD2_OFFSET, bytes);
        Ok(Handle::new(HeapKind::String, cell))
    }

    /// Allocates a flat ASCII string cell or a flat UTF-16 cell for non-ASCII strings.
    #[inline]
    fn alloc_flat_utf8_cell(
        &mut self,
        s: &str,
        is_ascii: bool,
        _utf16_len: u32,
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        if is_ascii {
            return self.alloc_flat_ascii_cell(s.as_bytes(), hash, atom_raw);
        }
        let units: Vec<u16> = s.encode_utf16().collect();
        self.alloc_flat_utf16_units_owned(units, false, hash, atom_raw)
    }

    /// Allocates a flat ASCII string cell or a flat UTF-16 cell from owned UTF-8 bytes.
    #[inline]
    fn alloc_flat_bytes_owned(
        &mut self,
        bytes: Vec<u8>,
        is_ascii: bool,
        utf16_len: u32,
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        if is_ascii {
            if bytes.len() > MAX_ARENA_ASCII_BYTES {
                return self.alloc_large_utf8_cell(
                    bytes.into_boxed_slice(),
                    true,
                    utf16_len,
                    hash,
                    atom_raw,
                );
            }
            return self.alloc_flat_ascii_cell(&bytes, hash, atom_raw);
        }
        let s = std::str::from_utf8(&bytes)
            .map_err(|_| EcmaError::TypeError("Invalid UTF-8 string bytes".into()))?;
        let units: Vec<u16> = s.encode_utf16().collect();
        self.alloc_flat_utf16_units_owned(units, false, hash, atom_raw)
    }

    /// Allocates a flat UTF-16 string cell (`STR_KIND_FLAT_UTF16` or `LargeString::Utf16`).
    ///
    /// Sets `STR_FLAG_LONE_SURROGATE` only when `has_lone` is `true`.
    #[inline]
    fn alloc_flat_utf16_cell(
        &mut self,
        units: &[u16],
        has_lone: bool,
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        if units.len() > MAX_ARENA_UTF16_UNITS {
            return self.alloc_large_utf16_cell(
                units.to_vec().into_boxed_slice(),
                has_lone,
                hash,
                atom_raw,
            );
        }
        self.check_budget(HEADER_BYTES)?;
        let mut flag_bits = STR_KIND_FLAT_UTF16;
        if has_lone {
            flag_bits |= STR_FLAG_LONE_SURROGATE.bits();
        }
        let flags = CellFlags::from_bits(flag_bits);
        let init = CellInit::new(HeapKind::String as u8)
            .with_shape(hash)
            .with_flags(flags);
        let cell = self.alloc_arena_cell(arena_store::flat_utf16_cell_words(units.len()), init)?;
        let utf16_len = units.len() as u32;
        self.gc.write_raw(
            cell,
            1,
            crate::gc::header::encode_word1(atom_raw, utf16_len),
        );
        arena_store::write_arena_u16(&mut self.gc, cell, STR_WORD2_OFFSET, units);
        Ok(Handle::new(HeapKind::String, cell))
    }

    /// Allocates a flat UTF-16 string cell from an owned `Vec<u16>`, avoiding a copy for large strings.
    #[inline]
    fn alloc_flat_utf16_units_owned(
        &mut self,
        units: Vec<u16>,
        has_lone: bool,
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        if units.len() > MAX_ARENA_UTF16_UNITS {
            return self.alloc_large_utf16_cell(units.into_boxed_slice(), has_lone, hash, atom_raw);
        }
        self.alloc_flat_utf16_cell(&units, has_lone, hash, atom_raw)
    }

    /// Allocates a 4-word `STR_KIND_LARGE_FLAT` cell backed by [`SideTables::large_strings`].
    #[inline]
    fn alloc_large_utf8_cell(
        &mut self,
        bytes: Box<[u8]>,
        is_ascii: bool,
        utf16_len: u32,
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        let byte_len = bytes.len();
        self.check_budget(HEADER_BYTES.saturating_add(byte_len))?;
        let ls = LargeString::Utf8 { bytes, is_ascii };
        let data_ptr = ls.data_ptr();
        let enc = ls.enc();
        let mut flag_bits = STR_KIND_LARGE_FLAT | STR_FLAG_LARGE.bits();
        if is_ascii {
            flag_bits |= STR_FLAG_ASCII.bits();
        }
        let init = CellInit::new(HeapKind::String as u8)
            .with_shape(hash)
            .with_flags(CellFlags::from_bits(flag_bits));
        let cell = self.alloc_arena_cell(STR_LARGE_CELL_WORDS, init)?;
        self.gc.write_raw(
            cell,
            1,
            crate::gc::header::encode_word1(atom_raw, utf16_len),
        );
        self.gc.write_raw(cell, STR_WORD2_OFFSET, data_ptr);
        self.gc.write_raw(
            cell,
            STR_WORD3_OFFSET,
            arena_store::pack_u32_pair(byte_len.min(u32::MAX as usize) as u32, enc),
        );
        self.tables.large_strings.insert(cell, ls);
        self.side_bytes = self.side_bytes.saturating_add(byte_len);
        Ok(Handle::new(HeapKind::String, cell))
    }

    /// Allocates a 4-word `STR_KIND_LARGE_FLAT` UTF-16 cell backed by [`SideTables::large_strings`].
    #[inline]
    fn alloc_large_utf16_cell(
        &mut self,
        units: Box<[u16]>,
        has_lone: bool,
        hash: u32,
        atom_raw: u32,
    ) -> EcmaResult<Handle> {
        let unit_len = units.len();
        let byte_len = unit_len.saturating_mul(2);
        self.check_budget(HEADER_BYTES.saturating_add(byte_len))?;
        let ls = LargeString::Utf16 { units };
        let data_ptr = ls.data_ptr();
        let enc = ls.enc();
        let mut flag_bits = STR_KIND_LARGE_FLAT | STR_FLAG_LARGE.bits();
        if has_lone {
            flag_bits |= STR_FLAG_LONE_SURROGATE.bits();
        }
        let init = CellInit::new(HeapKind::String as u8)
            .with_shape(hash)
            .with_flags(CellFlags::from_bits(flag_bits));
        let cell = self.alloc_arena_cell(STR_LARGE_CELL_WORDS, init)?;
        self.gc.write_raw(
            cell,
            1,
            crate::gc::header::encode_word1(atom_raw, unit_len.min(u32::MAX as usize) as u32),
        );
        self.gc.write_raw(cell, STR_WORD2_OFFSET, data_ptr);
        self.gc.write_raw(
            cell,
            STR_WORD3_OFFSET,
            arena_store::pack_u32_pair(byte_len.min(u32::MAX as usize) as u32, enc),
        );
        self.tables.large_strings.insert(cell, ls);
        self.side_bytes = self.side_bytes.saturating_add(byte_len);
        Ok(Handle::new(HeapKind::String, cell))
    }

    /// Allocates a 4-word `STR_KIND_ROPE` cell referencing `left` and `right`.
    #[inline]
    fn alloc_rope_cell(
        &mut self,
        left: Handle,
        right: Handle,
        byte_len: u32,
        utf16_len: u32,
        is_ascii: bool,
        has_lone: bool,
    ) -> EcmaResult<Handle> {
        self.check_budget(HEADER_BYTES)?;
        let mut flag_bits = STR_KIND_ROPE;
        if is_ascii {
            flag_bits |= STR_FLAG_ASCII.bits();
        }
        if has_lone {
            flag_bits |= STR_FLAG_LONE_SURROGATE.bits();
        }
        let init =
            CellInit::new(HeapKind::String as u8).with_flags(CellFlags::from_bits(flag_bits));
        let cell = self.alloc_arena_cell(STR_ROPE_CELL_WORDS, init)?;
        self.gc
            .write_raw(cell, 1, crate::gc::header::encode_word1(0, utf16_len));
        self.gc.write_raw(
            cell,
            STR_WORD2_OFFSET,
            arena_store::pack_u32_pair(left.index(), right.index()),
        );
        self.gc.write_raw(
            cell,
            STR_WORD3_OFFSET,
            if has_lone { 0 } else { byte_len as u64 },
        );
        Ok(Handle::new(HeapKind::String, cell))
    }

    /// Allocates a 4-word depth-1 `STR_KIND_PART` cell referencing a flat/large-flat `parent`.
    #[inline]
    fn alloc_part_cell(
        &mut self,
        parent: Handle,
        start: u32,
        byte_len: u32,
        utf16_len: u32,
        is_ascii: bool,
        has_lone: bool,
    ) -> EcmaResult<Handle> {
        self.check_budget(HEADER_BYTES)?;
        let mut flag_bits = STR_KIND_PART;
        if is_ascii {
            flag_bits |= STR_FLAG_ASCII.bits();
        }
        if has_lone {
            flag_bits |= STR_FLAG_LONE_SURROGATE.bits();
        }
        let init =
            CellInit::new(HeapKind::String as u8).with_flags(CellFlags::from_bits(flag_bits));
        let cell = self.alloc_arena_cell(STR_PART_CELL_WORDS, init)?;
        self.gc
            .write_raw(cell, 1, crate::gc::header::encode_word1(0, utf16_len));
        self.gc.write_raw(
            cell,
            STR_WORD2_OFFSET,
            arena_store::pack_u32_pair(parent.index(), start),
        );
        self.gc.write_raw(cell, STR_WORD3_OFFSET, byte_len as u64);
        Ok(Handle::new(HeapKind::String, cell))
    }

    /// Allocates a `JsString` directly into the GC arena without going through [`HeapObject`] dispatch.
    #[inline]
    fn alloc_js_string(&mut self, s: JsString) -> EcmaResult<Handle> {
        match s {
            JsString::Inline(inline) => self.alloc_flat_utf8_cell(
                inline.as_str(),
                inline.is_ascii(),
                inline.utf16_len() as u32,
                0,
                0,
            ),
            JsString::Flat {
                text,
                utf16_len,
                is_ascii,
            } => self.alloc_flat_bytes_owned(text.into_bytes(), is_ascii, utf16_len, 0, 0),
            JsString::Shared {
                text,
                utf16_len,
                is_ascii,
            } => self.alloc_flat_utf8_cell(&text, is_ascii, utf16_len, 0, 0),
            JsString::Sliced {
                parent,
                byte_start,
                byte_len,
                utf16_len,
                is_ascii,
            } => {
                let start = byte_start as usize;
                let end = start.saturating_add(byte_len as usize);
                let sub = parent
                    .get(start..end)
                    .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
                self.alloc_flat_utf8_cell(sub, is_ascii, utf16_len, 0, 0)
            }
            JsString::Cons {
                left,
                right,
                byte_len,
                utf16_len,
                is_ascii,
            } => {
                let has_lone = !is_ascii
                    && (self.string_has_lone_surrogate(left)
                        || self.string_has_lone_surrogate(right));
                self.alloc_rope_cell(left, right, byte_len, utf16_len, is_ascii, has_lone)
            }
            JsString::Utf16 { units } => {
                let has_lone = has_lone_surrogate_u16(&units);
                self.alloc_flat_utf16_units_owned(units.into_vec(), has_lone, 0, 0)
            }
        }
    }

    /// Allocates an inline `BigInt` (`i128`) directly in arena words `2..4`.
    #[inline]
    fn alloc_bigint_cell(&mut self, n: i128) -> EcmaResult<Handle> {
        self.check_budget(HEADER_BYTES)?;
        let init = CellInit::new(HeapKind::BigInt as u8);
        let cell = self.alloc_arena_cell(arena_store::BIGINT_CELL_WORDS, init)?;
        let bits = n as u128;
        self.gc
            .write_raw(cell, arena_store::BIGINT_LO_OFFSET, bits as u64);
        self.gc
            .write_raw(cell, arena_store::BIGINT_HI_OFFSET, (bits >> 64) as u64);
        Ok(Handle::new(HeapKind::BigInt, cell))
    }

    /// Allocates a large `BigInt` stored in [`arena_store::SideTables::large_bigint_cells`].
    fn alloc_large_bigint_cell(&mut self, b: crate::bigint::LargeBigInt) -> EcmaResult<Handle> {
        let side_cost = arena_store::large_bigint_side_cost(b.limbs.len());
        self.check_budget(HEADER_BYTES.saturating_add(side_cost))?;
        let init = CellInit::new(HeapKind::BigInt as u8).with_flags(arena_store::BIGINT_FLAG_LARGE);
        let cell = self.alloc_arena_cell(arena_store::BIGINT_CELL_WORDS, init)?;
        self.tables.large_bigint_cells.insert(cell, b);
        self.side_bytes = self.side_bytes.saturating_add(side_cost);
        Ok(Handle::new(HeapKind::BigInt, cell))
    }

    /// Allocates a [`crate::bigint::JsBigInt`] cell (inline `Small` or side-table `Large`).
    #[inline]
    fn alloc_js_bigint_cell(&mut self, n: crate::bigint::JsBigInt) -> EcmaResult<Handle> {
        match n {
            crate::bigint::JsBigInt::Small(i) => self.alloc_bigint_cell(i),
            crate::bigint::JsBigInt::Large(b) => self.alloc_large_bigint_cell(*b),
        }
    }

    /// Allocates a heap object, failing closed with [`EcmaError::OutOfMemory`] if capped.
    pub fn alloc(&mut self, obj: HeapObject) -> EcmaResult<Handle> {
        let side_cost = obj.side_cost();
        self.check_budget(obj.byte_size())?;
        match obj {
            HeapObject::Object(o) => {
                let mut flags = CellFlags::NONE;
                if o.extensible {
                    flags = flags.with(CellFlags::EXTENSIBLE);
                }
                if o.frozen {
                    flags = flags.with(CellFlags::FROZEN);
                }
                if o.is_prototype {
                    flags = flags.with(CellFlags::IS_PROTOTYPE);
                }
                if o.dict.is_some() {
                    flags = flags.with(CellFlags::DICT_MODE);
                }
                if o.host_data.is_some() {
                    flags = flags.with(CellFlags::HAS_HOST_DATA);
                }
                if o.accessors.is_some() {
                    flags = flags.with(CellFlags::HAS_SPARSE_DATA);
                }
                let init = CellInit::new(HeapKind::Object as u8)
                    .with_shape(o.shape.0)
                    .with_flags(flags)
                    .with_proto(o.proto.map_or(0, Handle::index));
                let cell = self.alloc_arena_cell(arena_store::OBJ_CELL_WORDS, init)?;
                self.gc
                    .write_raw(cell, arena_store::OBJ_SLOT_LEN_OFFSET, o.slot_len as u64);
                if let Some(ov) = o.overflow
                    && !ov.is_empty()
                {
                    let ov_cell = arena_store::alloc_slots_cell(
                        &mut self.gc,
                        &mut self.tables,
                        ov.len() as u32,
                        &ov,
                    )
                    .map_err(|_| EcmaError::OutOfMemory)?;
                    self.gc.set_storage(cell, ov_cell);
                }
                if let Some(dict) = o.dict {
                    self.tables.dict_props.insert(cell, dict);
                    self.sync_dict_cell_meta(cell);
                }
                if let Some(acc) = o.accessors {
                    self.tables.accessors.insert(cell, acc);
                }
                if let Some(hd) = o.host_data {
                    self.tables.host_data.insert(cell, hd);
                }
                self.side_bytes = self.side_bytes.saturating_add(side_cost);
                Ok(Handle::new(HeapKind::Object, cell))
            }
            HeapObject::Context(c) => {
                let len = u32::try_from(c.slots.len()).map_err(|_| EcmaError::OutOfMemory)?;
                let parent = c.parent.map_or(0, Handle::index);
                let init = CellInit::new(HeapKind::Context as u8).with_proto(parent);
                let cell = self.alloc_arena_cell(arena_store::ctx_cell_words(len), init)?;
                self.gc
                    .write_raw(cell, 1, crate::gc::header::encode_word1(parent, len));
                for (i, &v) in c.slots.iter().enumerate() {
                    self.gc.write_value(
                        cell,
                        arena_store::CTX_SLOTS_OFFSET + i as u32,
                        v.to_bits(),
                    );
                }
                Ok(Handle::new(HeapKind::Context, cell))
            }
            HeapObject::Array(a) => {
                let arr_proto = self.default_protos.array;
                if a.len() <= arena_store::INLINE_ARRAY_CAP {
                    let len = a.len() as u32;
                    let init = CellInit::new(HeapKind::Array as u8)
                        .with_shape(FAST_META_INLINE_ARRAY)
                        .with_flags(CellFlags::EXTENSIBLE.with(arena_store::ARRAY_FLAG_INLINE))
                        .with_proto(arr_proto);
                    let cell =
                        self.alloc_arena_cell(arena_store::inline_array_cell_words(len), init)?;
                    self.gc
                        .write_raw(cell, 1, crate::gc::header::encode_word1(arr_proto, len));
                    for (i, &v) in a.iter().enumerate() {
                        self.gc.write_value(
                            cell,
                            crate::gc::header::HEADER_WORDS + i as u32,
                            v.to_bits(),
                        );
                    }
                    Ok(Handle::new(HeapKind::Array, cell))
                } else {
                    let init = CellInit::new(HeapKind::Array as u8)
                        .with_shape(FAST_META_ARRAY)
                        .with_flags(CellFlags::EXTENSIBLE)
                        .with_proto(arr_proto);
                    let cell = self.alloc_arena_cell(arena_store::ARRAY_CELL_WORDS, init)?;
                    let idx = self.tables.arrays.alloc(a);
                    self.gc
                        .write_raw(cell, arena_store::PAYLOAD_INDEX_OFFSET, idx as u64);
                    if let Some(elems) = self.tables.arrays.get(idx) {
                        arena_store::sync_array_cell(&mut self.gc, cell, elems);
                    }
                    self.side_bytes = self.side_bytes.saturating_add(side_cost);
                    Ok(Handle::new(HeapKind::Array, cell))
                }
            }
            HeapObject::Function(f) => {
                let init = CellInit::new(HeapKind::Function as u8)
                    .with_shape(f.proto_id)
                    .with_proto(f.proto.map_or(0, Handle::index));
                let cell = self.alloc_arena_cell(arena_store::FN_CELL_WORDS, init)?;
                fn_cell::init(&mut self.gc, &mut self.tables, cell, f);
                self.side_bytes = self.side_bytes.saturating_add(side_cost);
                Ok(Handle::new(HeapKind::Function, cell))
            }
            HeapObject::String(s) => self.alloc_js_string(s),
            HeapObject::Symbol(s) => {
                let idx = self.tables.symbols.alloc(s);
                self.alloc_payload_cell(HeapKind::Symbol, idx, 0, side_cost)
                    .inspect_err(|_| {
                        self.tables.symbols.free(idx);
                    })
            }
            HeapObject::BigInt(n) => self.alloc_js_bigint_cell(n),
            HeapObject::NativeFn(id) => {
                let idx = self.tables.native_fns.alloc(id);
                self.alloc_payload_cell(HeapKind::NativeFn, idx, 0, side_cost)
                    .inspect_err(|_| {
                        self.tables.native_fns.free(idx);
                    })
            }
            HeapObject::Promise(p) => {
                let proto = self.default_protos.promise;
                let idx = self.tables.promises.alloc(*p);
                self.alloc_payload_cell(HeapKind::Promise, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.promises.free(idx);
                    })
            }
            HeapObject::Map(m) => {
                let proto = self.default_protos.map;
                let idx = self.tables.maps.alloc(*m);
                self.alloc_payload_cell(HeapKind::Map, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.maps.free(idx);
                    })
            }
            HeapObject::Set(s) => {
                let proto = self.default_protos.set;
                let idx = self.tables.sets.alloc(*s);
                self.alloc_payload_cell(HeapKind::Set, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.sets.free(idx);
                    })
            }
            HeapObject::WeakMap(w) => {
                let proto = self.default_protos.weak_map;
                let (ptr, mask) = w.entries.raw_parts();
                let idx = self.tables.weak_maps.alloc(w);
                let init = CellInit::new(HeapKind::WeakMap as u8).with_proto(proto);
                match self.alloc_arena_cell(arena_store::WEAKMAP_CELL_WORDS, init) {
                    Ok(cell) => {
                        self.gc
                            .write_raw(cell, arena_store::PAYLOAD_INDEX_OFFSET, idx as u64);
                        self.gc.write_raw(
                            cell,
                            arena_store::WEAKMAP_ENTRIES_PTR_OFFSET,
                            ptr as u64,
                        );
                        self.gc
                            .write_raw(cell, arena_store::WEAKMAP_MASK_OFFSET, u64::from(mask));
                        self.side_bytes = self.side_bytes.saturating_add(side_cost);
                        Ok(Handle::new(HeapKind::WeakMap, cell))
                    }
                    Err(e) => {
                        self.tables.weak_maps.free(idx);
                        Err(e)
                    }
                }
            }
            HeapObject::WeakSet(w) => {
                let proto = self.default_protos.weak_set;
                let idx = self.tables.weak_sets.alloc(w);
                self.alloc_payload_cell(HeapKind::WeakSet, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.weak_sets.free(idx);
                    })
            }
            HeapObject::WeakRef(w) => {
                let proto = self.default_protos.weak_ref;
                let idx = self.tables.weak_refs.alloc(w);
                self.alloc_payload_cell(HeapKind::WeakRef, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.weak_refs.free(idx);
                    })
            }
            HeapObject::FinalizationRegistry(f) => {
                let proto = self.default_protos.finalization_registry;
                let idx = self.tables.finalization_registries.alloc(*f);
                self.alloc_payload_cell(HeapKind::FinalizationRegistry, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.finalization_registries.free(idx);
                    })
            }
            HeapObject::RegExp(r) => {
                let proto = self.default_protos.regexp;
                let idx = self.tables.regexps.alloc(*r);
                self.alloc_payload_cell(HeapKind::RegExp, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.regexps.free(idx);
                    })
            }
            HeapObject::ArrayBuffer(b) => {
                let proto = self.default_protos.array_buffer;
                let idx = self.tables.array_buffers.alloc(*b);
                self.alloc_payload_cell(HeapKind::ArrayBuffer, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.array_buffers.free(idx);
                    })
            }
            HeapObject::SharedArrayBuffer(b) => {
                let proto = self.default_protos.shared_array_buffer;
                let idx = self.tables.shared_array_buffers.alloc(b);
                self.alloc_payload_cell(HeapKind::SharedArrayBuffer, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.shared_array_buffers.free(idx);
                    })
            }
            HeapObject::TypedArray(t) => {
                let tag = arena_store::ta_fast_tag(t.kind);
                let buf_h = t.buffer;
                let ta_proto = self
                    .default_protos
                    .typed_array_protos
                    .get(t.kind as usize)
                    .copied()
                    .filter(|&p| p != 0)
                    .unwrap_or(self.default_protos.typed_array);
                let idx = self.tables.typed_arrays.alloc(t);
                let init = CellInit::new(HeapKind::TypedArray as u8)
                    .with_shape(tag)
                    .with_proto(ta_proto);
                let cell = self
                    .alloc_arena_cell(arena_store::TA_CELL_WORDS, init)
                    .inspect_err(|_| {
                        self.tables.typed_arrays.free(idx);
                    })?;
                self.gc
                    .write_raw(cell, arena_store::PAYLOAD_INDEX_OFFSET, idx as u64);
                self.side_bytes = self.side_bytes.saturating_add(side_cost);
                arena_store::sync_typed_array_cell(&mut self.gc, &self.tables, cell);
                self.ta_cells.push((buf_h, cell));
                Ok(Handle::new(HeapKind::TypedArray, cell))
            }
            HeapObject::DataView(d) => {
                let proto = self.default_protos.data_view;
                let idx = self.tables.data_views.alloc(d);
                self.alloc_payload_cell(HeapKind::DataView, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.data_views.free(idx);
                    })
            }
            HeapObject::Generator(g) => {
                let proto = if g.is_async {
                    self.default_protos.async_generator
                } else {
                    self.default_protos.generator
                };
                let idx = self.tables.generators.alloc(*g);
                self.alloc_payload_cell(HeapKind::Generator, idx, proto, side_cost)
                    .inspect_err(|_| {
                        self.tables.generators.free(idx);
                    })
            }
            HeapObject::Proxy(p) => {
                let idx = self.tables.proxies.alloc(p);
                let init = CellInit::new(HeapKind::Proxy as u8);
                let cell = self
                    .alloc_arena_cell(arena_store::PROXY_CELL_WORDS, init)
                    .inspect_err(|_| {
                        self.tables.proxies.free(idx);
                    })?;
                self.gc
                    .write_raw(cell, arena_store::PAYLOAD_INDEX_OFFSET, idx as u64);
                self.side_bytes = self.side_bytes.saturating_add(side_cost);
                arena_store::sync_proxy_cell(&mut self.gc, cell, p.target, p.handler, p.revoked);
                Ok(Handle::new(HeapKind::Proxy, cell))
            }
            HeapObject::Iterator(i) => {
                let idx = self.tables.iterators.alloc(i);
                self.alloc_payload_cell(HeapKind::Iterator, idx, 0, side_cost)
                    .inspect_err(|_| {
                        self.tables.iterators.free(idx);
                    })
            }
        }
    }

    /// Allocates a context with `slots` uninitialized slots under `parent`.
    pub fn alloc_context(&mut self, parent: Option<Handle>, slots: usize) -> EcmaResult<Handle> {
        let len = u32::try_from(slots).map_err(|_| EcmaError::OutOfMemory)?;
        let size = HEADER_BYTES + slots.saturating_mul(VALUE_BYTES);
        self.check_budget(size)?;
        let parent_cell = parent.map_or(0, Handle::index);
        let init = CellInit::new(HeapKind::Context as u8).with_proto(parent_cell);
        let cell = self.alloc_arena_cell(arena_store::ctx_cell_words(len), init)?;
        self.gc
            .write_raw(cell, 1, crate::gc::header::encode_word1(parent_cell, len));
        let empty_bits = JsValue::empty().to_bits();
        for i in 0..len {
            self.gc
                .write_raw(cell, arena_store::CTX_SLOTS_OFFSET + i, empty_bits);
        }
        Ok(Handle::new(HeapKind::Context, cell))
    }

    /// Allocates a shallow copy of context `ctx` with the same parent and slot values.
    pub fn copy_context(&mut self, ctx: Handle) -> EcmaResult<Handle> {
        let src = ctx.index();
        if !self.gc.is_allocated(src) || self.gc.kind(src) != HeapKind::Context as u8 {
            return Err(EcmaError::TypeError("Invalid context".into()));
        }
        let parent_cell = self.gc.proto(src);
        let len = self.gc.storage(src);
        let size = HEADER_BYTES + (len as usize).saturating_mul(VALUE_BYTES);
        self.check_budget(size)?;
        let init = CellInit::new(HeapKind::Context as u8).with_proto(parent_cell);
        let dst = self.alloc_arena_cell(arena_store::ctx_cell_words(len), init)?;
        self.gc
            .write_raw(dst, 1, crate::gc::header::encode_word1(parent_cell, len));
        for i in 0..len {
            let bits = self.gc.read(src, arena_store::CTX_SLOTS_OFFSET + i);
            self.gc
                .write_value(dst, arena_store::CTX_SLOTS_OFFSET + i, bits);
        }
        Ok(Handle::new(HeapKind::Context, dst))
    }

    /// Returns the parent of context `ctx`.
    #[inline]
    pub fn context_parent(&self, ctx: Handle) -> Option<Handle> {
        let cell = ctx.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Context as u8 {
            return None;
        }
        arena_store::handle_from_cell(&self.gc, self.gc.proto(cell))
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
        let cell = ctx.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Context as u8 {
            return None;
        }
        let len = self.gc.storage(cell);
        if (slot as u32) >= len {
            return None;
        }
        Some(JsValue::from_bits(
            self.gc
                .read(cell, arena_store::CTX_SLOTS_OFFSET + slot as u32),
        ))
    }

    /// Writes slot `slot` of context `ctx` and runs the write barrier.
    #[inline]
    pub fn set_context_slot(&mut self, ctx: Handle, slot: u16, val: JsValue) -> bool {
        let cell = ctx.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Context as u8 {
            return false;
        }
        let len = self.gc.storage(cell);
        if (slot as u32) >= len {
            return false;
        }
        self.gc.write_value(
            cell,
            arena_store::CTX_SLOTS_OFFSET + slot as u32,
            val.to_bits(),
        );
        true
    }

    /// Allocates a string cell directly in the GC arena (or `LARGE_FLAT` above the arena limit).
    #[inline]
    pub fn alloc_str(&mut self, s: &str) -> EcmaResult<Handle> {
        let is_ascii = s.is_ascii();
        let utf16_len = if is_ascii {
            s.len()
        } else {
            s.encode_utf16().count()
        }
        .min(u32::MAX as usize) as u32;
        self.alloc_flat_utf8_cell(s, is_ascii, utf16_len, 0, 0)
    }

    /// Formats `n` as decimal ASCII on the stack and allocates it inline (zero Rust heap alloc).
    #[inline]
    pub fn alloc_i32_string(&mut self, n: i32) -> EcmaResult<Handle> {
        let mut buf = [0u8; 16];
        let mut pos = buf.len();
        let neg = n < 0;
        let mut mag = n.unsigned_abs();
        if mag == 0 {
            pos -= 1;
            buf[pos] = b'0';
        } else {
            while mag > 0 {
                pos -= 1;
                buf[pos] = b'0' + (mag % 10) as u8;
                mag /= 10;
            }
            if neg {
                pos -= 1;
                buf[pos] = b'-';
            }
        }
        self.alloc_inline_ascii(&buf[pos..])
    }

    /// Concatenates `a` and `b` directly into a flat arena string cell.
    #[inline]
    pub fn alloc_concat_str(&mut self, a: &str, b: &str) -> EcmaResult<Handle> {
        let total = a.len().saturating_add(b.len());
        let is_ascii = a.is_ascii() && b.is_ascii();
        if is_ascii && total <= MAX_ARENA_ASCII_BYTES {
            self.check_budget(HEADER_BYTES)?;
            let flags = CellFlags::from_bits(STR_KIND_FLAT_ASCII | STR_FLAG_ASCII.bits());
            let init = CellInit::new(HeapKind::String as u8).with_flags(flags);
            let cell = self.alloc_arena_cell(arena_store::flat_ascii_cell_words(total), init)?;
            self.gc
                .write_raw(cell, 1, crate::gc::header::encode_word1(0, total as u32));
            let mut stack = [0u8; 64];
            if total <= stack.len() {
                stack[..a.len()].copy_from_slice(a.as_bytes());
                stack[a.len()..total].copy_from_slice(b.as_bytes());
                arena_store::write_arena_bytes(
                    &mut self.gc,
                    cell,
                    STR_WORD2_OFFSET,
                    &stack[..total],
                );
            } else {
                let mut buf = Vec::with_capacity(total);
                buf.extend_from_slice(a.as_bytes());
                buf.extend_from_slice(b.as_bytes());
                arena_store::write_arena_bytes(&mut self.gc, cell, STR_WORD2_OFFSET, &buf);
            }
            return Ok(Handle::new(HeapKind::String, cell));
        }
        let mut buf = String::with_capacity(total);
        buf.push_str(a);
        buf.push_str(b);
        let utf16_len = if is_ascii {
            total
        } else {
            buf.encode_utf16().count()
        }
        .min(u32::MAX as usize) as u32;
        self.alloc_flat_bytes_owned(buf.into_bytes(), is_ascii, utf16_len, 0, 0)
    }

    /// Allocates an ASCII string directly in the arena without re-validating UTF-8.
    #[inline]
    pub(crate) fn alloc_inline_ascii(&mut self, bytes: &[u8]) -> EcmaResult<Handle> {
        if bytes.is_ascii() {
            return self.alloc_flat_ascii_cell(bytes, 0, 0);
        }
        let s = std::str::from_utf8(bytes)
            .map_err(|_| EcmaError::TypeError("Invalid UTF-8 string bytes".into()))?;
        self.alloc_str(s)
    }

    /// Allocates a flat string object.
    #[inline]
    pub fn alloc_string(&mut self, s: impl Into<String>) -> EcmaResult<JsValue> {
        let s = s.into();
        let is_ascii = s.is_ascii();
        let utf16_len = if is_ascii {
            s.len()
        } else {
            s.encode_utf16().count()
        }
        .min(u32::MAX as usize) as u32;
        let handle = self.alloc_flat_bytes_owned(s.into_bytes(), is_ascii, utf16_len, 0, 0)?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates a string from UTF-16 code units, preserving lone surrogates.
    #[inline]
    pub fn alloc_utf16_string(&mut self, units: &[u16]) -> EcmaResult<Handle> {
        if units.iter().all(|&u| u < 0x80) {
            let bytes: Vec<u8> = units.iter().map(|&u| u as u8).collect();
            return self.alloc_flat_bytes_owned(
                bytes,
                true,
                units.len().min(u32::MAX as usize) as u32,
                0,
                0,
            );
        }
        let has_lone = has_lone_surrogate_u16(units);
        self.alloc_flat_utf16_cell(units, has_lone, 0, 0)
    }

    /// Allocates a string from an owned `Vec<u16>`, preserving lone surrogates.
    #[inline]
    pub fn alloc_utf16_string_vec(&mut self, units: Vec<u16>) -> EcmaResult<Handle> {
        if units.iter().all(|&u| u < 0x80) {
            let utf16_len = units.len().min(u32::MAX as usize) as u32;
            let bytes: Vec<u8> = units.into_iter().map(|u| u as u8).collect();
            return self.alloc_flat_bytes_owned(bytes, true, utf16_len, 0, 0);
        }
        let has_lone = has_lone_surrogate_u16(&units);
        self.alloc_flat_utf16_units_owned(units, has_lone, 0, 0)
    }

    /// Allocates a string from an atom-table property key, decoding `UTF16_KEY_PREFIX` if present.
    #[inline]
    pub fn alloc_str_from_key(&mut self, key: &str) -> EcmaResult<Handle> {
        if let Some(units) = decode_utf16_key(key) {
            self.alloc_utf16_string_vec(units)
        } else {
            self.alloc_str(key)
        }
    }

    /// Allocates a string `JsValue` from an atom-table property key, decoding `UTF16_KEY_PREFIX` if present.
    #[inline]
    pub fn alloc_string_from_key(&mut self, key: &str) -> EcmaResult<JsValue> {
        Ok(JsValue::from_handle(self.alloc_str_from_key(key)?))
    }

    /// Formats `n` as decimal ASCII on the stack and allocates it inline (zero Rust heap alloc).
    #[inline]
    pub(crate) fn alloc_u32_str(&mut self, mut n: u32) -> EcmaResult<Handle> {
        let mut buf = [0u8; 10];
        let mut pos = buf.len();
        if n == 0 {
            pos -= 1;
            buf[pos] = b'0';
        } else {
            while n > 0 {
                pos -= 1;
                buf[pos] = b'0' + (n % 10) as u8;
                n /= 10;
            }
        }
        self.alloc_inline_ascii(&buf[pos..])
    }

    /// Returns the cached property-key [`crate::atom::Atom`] stored in a
    /// `HeapKind::String` cell's `word1.proto` slot, if present.
    #[inline]
    pub(crate) fn string_cached_atom(&self, handle: Handle) -> Option<crate::atom::Atom> {
        debug_assert_eq!(handle.kind(), HeapKind::String);
        let raw = self.gc.proto(handle.index());
        (raw != 0).then(|| crate::atom::Atom(raw - 1))
    }

    /// Caches a property-key [`crate::atom::Atom`] in a `HeapKind::String` cell's
    /// `word1.proto` slot.
    ///
    /// Only `PropertyKey::String(atom)` values may be cached, and `atom.0 == u32::MAX`
    /// is skipped so `0` remains reserved for uncached cells.
    #[inline]
    pub(crate) fn set_string_cached_atom(&mut self, handle: Handle, atom: crate::atom::Atom) {
        debug_assert_eq!(handle.kind(), HeapKind::String);
        if atom.0 < u32::MAX {
            let cell = handle.index();
            let len = self.gc.storage(cell);
            self.gc
                .write_raw(cell, 1, crate::gc::header::encode_word1(atom.0 + 1, len));
        }
    }

    /// Allocates a JS string from a [`crate::atom::PropertyKey`], pre-filling cached
    /// hash and atom metadata on the arena string cell.
    #[inline]
    pub fn alloc_str_from_property_key(
        &mut self,
        key: crate::atom::PropertyKey,
        atoms: &crate::atom::AtomTable,
    ) -> EcmaResult<Handle> {
        match key {
            crate::atom::PropertyKey::Index(i) => self.alloc_u32_str(i),
            crate::atom::PropertyKey::String(atom) => {
                let s = atoms.str(atom);
                if s.starts_with(UTF16_KEY_PREFIX) {
                    return self.alloc_str_from_key(s);
                }
                let is_ascii = s.is_ascii();
                let utf16_len = if is_ascii {
                    s.len()
                } else {
                    s.encode_utf16().count()
                }
                .min(u32::MAX as usize) as u32;
                let cache_atom = !s.starts_with(crate::vm::SYMBOL_KEY_PREFIX) && atom.0 < u32::MAX;
                let hash = if cache_atom { atoms.hash(atom) } else { 0 };
                let atom_raw = if cache_atom { atom.0 + 1 } else { 0 };
                self.alloc_flat_utf8_cell(s, is_ascii, utf16_len, hash, atom_raw)
            }
            crate::atom::PropertyKey::Symbol(atom) | crate::atom::PropertyKey::Private(atom) => {
                self.alloc_str_from_key(atoms.str(atom))
            }
        }
    }

    #[inline]
    fn is_live_string_cell(&self, cell: u32) -> bool {
        self.gc.is_allocated(cell) && self.gc.kind(cell) == HeapKind::String as u8
    }

    #[inline]
    fn flat_utf8_bytes_of_cell(&self, cell: u32) -> Option<&[u8]> {
        let flags = self.gc.flags(cell);
        if flags.contains(STR_FLAG_LONE_SURROGATE) {
            return None;
        }
        match str_kind(flags) {
            STR_KIND_FLAT_ASCII => {
                let len = self.gc.storage(cell) as usize;
                Some(arena_store::arena_bytes_at(
                    &self.gc,
                    cell,
                    STR_WORD2_OFFSET,
                    len,
                ))
            }
            STR_KIND_FLAT_UTF8 => {
                let len = self.gc.read(cell, STR_WORD2_OFFSET) as usize;
                Some(arena_store::arena_bytes_at(
                    &self.gc,
                    cell,
                    STR_WORD3_OFFSET,
                    len,
                ))
            }
            STR_KIND_LARGE_FLAT => match self.tables.large_strings.get(&cell)? {
                LargeString::Utf8 { bytes, .. } => Some(bytes.as_ref()),
                LargeString::Utf16 { .. } => None,
            },
            STR_KIND_PART => {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let parent = w2 as u32;
                let start = (w2 >> 32) as usize;
                let byte_len = self.gc.read(cell, STR_WORD3_OFFSET) as usize;
                let parent_bytes = self.flat_utf8_bytes_of_cell_no_part(parent)?;
                parent_bytes.get(start..start.saturating_add(byte_len))
            }
            _ => None,
        }
    }

    #[inline]
    fn flat_utf8_bytes_of_cell_no_part(&self, cell: u32) -> Option<&[u8]> {
        let flags = self.gc.flags(cell);
        match str_kind(flags) {
            STR_KIND_FLAT_ASCII => {
                let len = self.gc.storage(cell) as usize;
                Some(arena_store::arena_bytes_at(
                    &self.gc,
                    cell,
                    STR_WORD2_OFFSET,
                    len,
                ))
            }
            STR_KIND_FLAT_UTF8 => {
                let len = self.gc.read(cell, STR_WORD2_OFFSET) as usize;
                Some(arena_store::arena_bytes_at(
                    &self.gc,
                    cell,
                    STR_WORD3_OFFSET,
                    len,
                ))
            }
            STR_KIND_LARGE_FLAT => match self.tables.large_strings.get(&cell)? {
                LargeString::Utf8 { bytes, .. } => Some(bytes.as_ref()),
                LargeString::Utf16 { .. } => None,
            },
            _ => None,
        }
    }

    #[inline]
    fn flat_utf16_units_of_cell(&self, cell: u32) -> Option<&[u16]> {
        let flags = self.gc.flags(cell);
        match str_kind(flags) {
            STR_KIND_FLAT_UTF16 => {
                let len = self.gc.storage(cell) as usize;
                Some(arena_store::arena_u16_at(
                    &self.gc,
                    cell,
                    STR_WORD2_OFFSET,
                    len,
                ))
            }
            STR_KIND_LARGE_FLAT => match self.tables.large_strings.get(&cell)? {
                LargeString::Utf16 { units } => Some(units.as_ref()),
                LargeString::Utf8 { .. } => None,
            },
            STR_KIND_PART if !flags.contains(STR_FLAG_ASCII) => {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let parent = w2 as u32;
                let start = (w2 >> 32) as usize;
                let unit_len = (self.gc.read(cell, STR_WORD3_OFFSET) as usize) / 2;
                let parent_units = self.flat_utf16_units_of_cell_no_part(parent)?;
                parent_units.get(start..start.saturating_add(unit_len))
            }
            _ => None,
        }
    }

    #[inline]
    fn flat_utf16_units_of_cell_no_part(&self, cell: u32) -> Option<&[u16]> {
        let flags = self.gc.flags(cell);
        match str_kind(flags) {
            STR_KIND_FLAT_UTF16 => {
                let len = self.gc.storage(cell) as usize;
                Some(arena_store::arena_u16_at(
                    &self.gc,
                    cell,
                    STR_WORD2_OFFSET,
                    len,
                ))
            }
            STR_KIND_LARGE_FLAT => match self.tables.large_strings.get(&cell)? {
                LargeString::Utf16 { units } => Some(units.as_ref()),
                LargeString::Utf8 { .. } => None,
            },
            _ => None,
        }
    }

    /// Returns the cached UTF-16 code unit length of a string handle in O(1).
    #[inline]
    pub fn string_utf16_len(&self, handle: Handle) -> Option<usize> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        Some(self.gc.storage(cell) as usize)
    }

    /// Returns the cached UTF-16 code unit length of a string handle in O(1).
    #[inline]
    pub fn str_utf16_len(&self, handle: Handle) -> Option<usize> {
        self.string_utf16_len(handle)
    }

    /// Returns the byte length of a string handle in O(1).
    ///
    /// For `STR_KIND_ROPE` containing a lone surrogate, `word3` is `0`.
    #[inline]
    pub fn string_byte_len(&self, handle: Handle) -> Option<usize> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        let flags = self.gc.flags(cell);
        Some(match str_kind(flags) {
            STR_KIND_FLAT_ASCII => self.gc.storage(cell) as usize,
            STR_KIND_FLAT_UTF8 => self.gc.read(cell, STR_WORD2_OFFSET) as usize,
            STR_KIND_FLAT_UTF16 => (self.gc.storage(cell) as usize).saturating_mul(2),
            STR_KIND_ROPE | STR_KIND_PART => self.gc.read(cell, STR_WORD3_OFFSET) as usize,
            STR_KIND_LARGE_FLAT => self.gc.read(cell, STR_WORD3_OFFSET) as u32 as usize,
            _ => return None,
        })
    }

    /// Returns `true` when `handle` is a string whose characters are all ASCII (`< 0x80`).
    #[inline]
    pub fn string_is_ascii(&self, handle: Handle) -> bool {
        let cell = handle.index();
        handle.kind() == HeapKind::String
            && self.is_live_string_cell(cell)
            && self.gc.flags(cell).contains(STR_FLAG_ASCII)
    }

    /// Returns `true` when `handle` is a string containing at least one lone surrogate.
    #[inline]
    pub fn string_is_utf16(&self, handle: Handle) -> bool {
        self.string_has_lone_surrogate(handle)
    }

    /// Returns `true` when `handle` is a `STR_KIND_ROPE` cell.
    #[inline]
    pub fn string_is_rope(&self, handle: Handle) -> bool {
        let cell = handle.index();
        handle.kind() == HeapKind::String
            && self.is_live_string_cell(cell)
            && str_kind(self.gc.flags(cell)) == STR_KIND_ROPE
    }

    /// Returns `true` when `handle` is a `STR_KIND_PART` slice cell.
    #[inline]
    pub fn string_is_part(&self, handle: Handle) -> bool {
        let cell = handle.index();
        handle.kind() == HeapKind::String
            && self.is_live_string_cell(cell)
            && str_kind(self.gc.flags(cell)) == STR_KIND_PART
    }

    /// Returns `true` when `handle` is a `STR_KIND_LARGE_FLAT` cell.
    #[inline]
    pub fn string_is_large_flat(&self, handle: Handle) -> bool {
        let cell = handle.index();
        handle.kind() == HeapKind::String
            && self.is_live_string_cell(cell)
            && str_kind(self.gc.flags(cell)) == STR_KIND_LARGE_FLAT
    }

    /// Returns `true` if `handle` is a string containing at least one lone surrogate (O(1)).
    #[inline]
    pub fn string_has_lone_surrogate(&self, handle: Handle) -> bool {
        let cell = handle.index();
        handle.kind() == HeapKind::String
            && self.is_live_string_cell(cell)
            && self.gc.flags(cell).contains(STR_FLAG_LONE_SURROGATE)
    }

    /// Borrows a flat/part/large-flat well-formed string as `&str` with zero copy and zero allocation.
    ///
    /// Returns `None` for ropes, UTF-16 (lone-surrogate) strings, or non-string handles.
    #[inline]
    #[allow(unsafe_code)]
    pub fn string_as_flat_str(&self, handle: Handle) -> Option<&str> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        let bytes = self.flat_utf8_bytes_of_cell(cell)?;
        // SAFETY: All `FLAT_ASCII`, `FLAT_UTF8`, `LargeString::Utf8`, and UTF-8 `PART`
        // cells store valid UTF-8 byte ranges validated at construction.
        Some(unsafe { std::str::from_utf8_unchecked(bytes) })
    }

    /// Borrows a flat/part/large-flat UTF-16 string's code units with zero copy and zero allocation.
    ///
    /// Returns `None` for ASCII strings, UTF-8 strings, ropes, or non-string handles.
    #[inline]
    pub fn flat_utf16_units(&self, handle: Handle) -> Option<&[u16]> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        self.flat_utf16_units_of_cell(cell)
    }

    /// Returns the non-zero hash of a string handle, computing it on the fly if uncached.
    #[inline]
    pub fn string_hash(&self, handle: Handle) -> u32 {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return 0;
        }
        let cached = self.gc.shape(cell);
        if cached != 0 {
            return cached;
        }
        self.compute_string_hash(cell)
    }

    /// Returns the non-zero hash of a string handle, caching it in `word0` if it was uncached.
    #[inline]
    pub fn string_hash_mut(&mut self, handle: Handle) -> u32 {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return 0;
        }
        let cached = self.gc.shape(cell);
        if cached != 0 {
            return cached;
        }
        let h = self.compute_string_hash(cell);
        self.gc.set_shape(cell, h);
        h
    }

    #[inline]
    fn hash_utf16_as_utf8_step(mut h: u32, units: &[u16]) -> u32 {
        let mut buf = [0u8; 4];
        for r in std::char::decode_utf16(units.iter().copied()) {
            let ch = r.unwrap_or(char::REPLACEMENT_CHARACTER);
            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                h ^= u32::from(b);
                h = h.wrapping_mul(0x0100_0193);
            }
        }
        h
    }

    fn compute_string_hash(&self, cell: u32) -> u32 {
        let flags = self.gc.flags(cell);
        if flags.contains(STR_FLAG_LONE_SURROGATE) {
            let mut h: u32 = 0x811c_9dc5;
            let mut stack = vec![cell];
            while let Some(cur) = stack.pop() {
                let cf = self.gc.flags(cur);
                if str_kind(cf) == STR_KIND_ROPE {
                    let w2 = self.gc.read(cur, STR_WORD2_OFFSET);
                    stack.push((w2 >> 32) as u32);
                    stack.push(w2 as u32);
                } else if let Some(units) = self.flat_utf16_units_of_cell(cur) {
                    for &u in units {
                        h ^= u32::from(u);
                        h = h.wrapping_mul(0x0100_0193);
                    }
                } else if let Some(bytes) = self.flat_utf8_bytes_of_cell(cur) {
                    if cf.contains(STR_FLAG_ASCII) {
                        for &b in bytes {
                            h ^= u32::from(b);
                            h = h.wrapping_mul(0x0100_0193);
                        }
                    } else if let Ok(s) = std::str::from_utf8(bytes) {
                        for u in s.encode_utf16() {
                            h ^= u32::from(u);
                            h = h.wrapping_mul(0x0100_0193);
                        }
                    }
                }
            }
            return if h == 0 { 1 } else { h };
        }
        if let Some(bytes) = self.flat_utf8_bytes_of_cell(cell) {
            return crate::atom::hash_str_bytes(bytes);
        }
        if let Some(units) = self.flat_utf16_units_of_cell(cell) {
            let h = Self::hash_utf16_as_utf8_step(0x811c_9dc5, units);
            return if h == 0 { 1 } else { h };
        }
        let mut h: u32 = 0x811c_9dc5;
        let mut stack = vec![cell];
        while let Some(cur) = stack.pop() {
            if str_kind(self.gc.flags(cur)) == STR_KIND_ROPE {
                let w2 = self.gc.read(cur, STR_WORD2_OFFSET);
                stack.push((w2 >> 32) as u32);
                stack.push(w2 as u32);
            } else if let Some(units) = self.flat_utf16_units_of_cell(cur) {
                h = Self::hash_utf16_as_utf8_step(h, units);
            } else if let Some(bytes) = self.flat_utf8_bytes_of_cell(cur) {
                for &b in bytes {
                    h ^= u32::from(b);
                    h = h.wrapping_mul(0x0100_0193);
                }
            }
        }
        if h == 0 { 1 } else { h }
    }

    /// Concatenates two heap string handles, allocating a 4-word `STR_KIND_ROPE` cell
    /// (or a 4-word `STR_KIND_FLAT_ASCII` cell for short flat ASCII joins).
    pub fn alloc_cons_string(&mut self, left: Handle, right: Handle) -> EcmaResult<Handle> {
        let (Some(l_u16), Some(r_u16)) =
            (self.string_utf16_len(left), self.string_utf16_len(right))
        else {
            return Err(EcmaError::TypeError("Expected string operand".into()));
        };
        if l_u16 == 0 {
            return Ok(right);
        }
        if r_u16 == 0 {
            return Ok(left);
        }
        let l_ascii = self.string_is_ascii(left);
        let r_ascii = self.string_is_ascii(right);
        let l_lone = !l_ascii && self.string_has_lone_surrogate(left);
        let r_lone = !r_ascii && self.string_has_lone_surrogate(right);
        let forms_surrogate_pair = l_lone
            && r_lone
            && self.last_code_unit(left).is_some_and(is_high_surrogate)
            && self.first_code_unit(right).is_some_and(is_low_surrogate);
        if forms_surrogate_pair {
            let mut units = Vec::with_capacity(l_u16.saturating_add(r_u16));
            self.append_utf16_to(left, &mut units);
            self.append_utf16_to(right, &mut units);
            return self.alloc_utf16_string_vec(units);
        }
        let is_ascii = l_ascii && r_ascii;
        let has_lone = l_lone || r_lone;
        let l_bytes = self.string_byte_len(left).unwrap_or(0);
        let r_bytes = self.string_byte_len(right).unwrap_or(0);
        let total_bytes = l_bytes.saturating_add(r_bytes);
        let total_u16 = l_u16.saturating_add(r_u16);
        let (Ok(byte_len), Ok(utf16_len)) = (u32::try_from(total_bytes), u32::try_from(total_u16))
        else {
            if has_lone {
                let mut units = Vec::with_capacity(total_u16);
                self.append_utf16_to(left, &mut units);
                self.append_utf16_to(right, &mut units);
                return self.alloc_utf16_string_vec(units);
            }
            let mut buf = String::with_capacity(total_bytes);
            self.append_string_to(left, &mut buf);
            self.append_string_to(right, &mut buf);
            return self.alloc_flat_bytes_owned(
                buf.into_bytes(),
                is_ascii,
                total_u16.min(u32::MAX as usize) as u32,
                0,
                0,
            );
        };
        if !has_lone
            && is_ascii
            && total_bytes <= SHORT_JOIN_LIMIT
            && let (Some(ls), Some(rs)) = (
                self.string_as_flat_str(left),
                self.string_as_flat_str(right),
            )
        {
            let mut buf = [0u8; SHORT_JOIN_LIMIT];
            buf[..ls.len()].copy_from_slice(ls.as_bytes());
            buf[ls.len()..total_bytes].copy_from_slice(rs.as_bytes());
            return self.alloc_flat_ascii_cell(&buf[..total_bytes], 0, 0);
        }
        if total_bytes < CONS_MIN_BYTES && has_lone {
            let mut units = Vec::with_capacity(total_u16);
            self.append_utf16_to(left, &mut units);
            self.append_utf16_to(right, &mut units);
            return self.alloc_utf16_string_vec(units);
        }
        self.alloc_rope_cell(left, right, byte_len, utf16_len, is_ascii, has_lone)
    }

    /// Concatenates a string handle `a` with the decimal representation of `n`,
    /// writing directly into a 4-word `FLAT_ASCII` cell when the result fits in
    /// `SHORT_JOIN_LIMIT` bytes.
    pub fn alloc_str_plus_i32(&mut self, a: Handle, n: i32) -> EcmaResult<Handle> {
        let mut int_buf = [0u8; 12];
        let mut pos = int_buf.len();
        let neg = n < 0;
        let mut mag = n.unsigned_abs();
        if mag == 0 {
            pos -= 1;
            int_buf[pos] = b'0';
        } else {
            while mag > 0 {
                pos -= 1;
                int_buf[pos] = b'0' + (mag % 10) as u8;
                mag /= 10;
            }
            if neg {
                pos -= 1;
                int_buf[pos] = b'-';
            }
        }
        let int_bytes = &int_buf[pos..];
        let Some(a_u16) = self.string_utf16_len(a) else {
            return Err(EcmaError::TypeError("Expected string operand".into()));
        };
        if a_u16 == 0 {
            return self.alloc_flat_ascii_cell(int_bytes, 0, 0);
        }
        if self.string_is_ascii(a)
            && a_u16.saturating_add(int_bytes.len()) <= SHORT_JOIN_LIMIT
            && let Some(a_str) = self.string_as_flat_str(a)
        {
            let total = a_str.len() + int_bytes.len();
            let mut buf = [0u8; SHORT_JOIN_LIMIT];
            buf[..a_str.len()].copy_from_slice(a_str.as_bytes());
            buf[a_str.len()..total].copy_from_slice(int_bytes);
            return self.alloc_flat_ascii_cell(&buf[..total], 0, 0);
        }
        let int_h = self.alloc_flat_ascii_cell(int_bytes, 0, 0)?;
        self.alloc_cons_string(a, int_h)
    }

    /// Allocates a substring of `handle` over byte range `[byte_start..byte_end]`.
    ///
    /// Flattens ropes non-recursively, collapses parts-of-parts to depth 1, and copies
    /// short slices or small slices of huge parents to avoid retaining large backing cells.
    pub fn alloc_sliced_string(
        &mut self,
        handle: Handle,
        byte_start: usize,
        byte_end: usize,
    ) -> EcmaResult<Handle> {
        if byte_end <= byte_start {
            return self.alloc_flat_ascii_cell(&[], 0, 0);
        }
        let slice_len = byte_end - byte_start;
        self.flatten_rope_in_place(handle)?;
        let cell = handle.index();
        let flags = self.gc.flags(cell);
        if flags.contains(STR_FLAG_LONE_SURROGATE) {
            return Err(EcmaError::TypeError("Expected string receiver".into()));
        }
        let (parent_handle, abs_start, parent_len, is_ascii) = match str_kind(flags) {
            STR_KIND_PART => {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let parent_cell = w2 as u32;
                let base = (w2 >> 32) as usize;
                let part_byte_len = self.gc.read(cell, STR_WORD3_OFFSET) as usize;
                if byte_end > part_byte_len {
                    return Err(EcmaError::RangeError("slice end out of bounds".into()));
                }
                let parent_h = Handle::new(HeapKind::String, parent_cell);
                let p_len = self.string_byte_len(parent_h).unwrap_or(part_byte_len);
                (
                    parent_h,
                    base.saturating_add(byte_start),
                    p_len,
                    flags.contains(STR_FLAG_ASCII),
                )
            }
            STR_KIND_FLAT_ASCII | STR_KIND_FLAT_UTF8 | STR_KIND_LARGE_FLAT => {
                let p_len = self.string_byte_len(handle).unwrap_or(0);
                if byte_end > p_len {
                    return Err(EcmaError::RangeError("Invalid string slice bounds".into()));
                }
                (handle, byte_start, p_len, flags.contains(STR_FLAG_ASCII))
            }
            _ => return Err(EcmaError::TypeError("Expected string receiver".into())),
        };
        let abs_end = abs_start.saturating_add(slice_len);
        let should_copy = slice_len <= SHORT_JOIN_LIMIT
            || (slice_len < 64
                && parent_len > SLICE_RETENTION_PARENT_MIN_BYTES
                && slice_len.saturating_mul(SLICE_RETENTION_MAX_RATIO) < parent_len);
        if should_copy {
            let copied = {
                let parent_str = self
                    .string_as_flat_str(parent_handle)
                    .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
                let sub = parent_str
                    .get(abs_start..abs_end)
                    .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
                let utf16_len = if is_ascii {
                    slice_len
                } else {
                    sub.encode_utf16().count()
                }
                .min(u32::MAX as usize) as u32;
                (sub.as_bytes().to_vec(), utf16_len)
            };
            return self.alloc_flat_bytes_owned(copied.0, is_ascii, copied.1, 0, 0);
        }
        let utf16_len = {
            let parent_str = self
                .string_as_flat_str(parent_handle)
                .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
            let sub = parent_str
                .get(abs_start..abs_end)
                .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
            if is_ascii {
                slice_len
            } else {
                sub.encode_utf16().count()
            }
        };
        let (Ok(abs_start_u32), Ok(slice_len_u32), Ok(utf16_len_u32)) = (
            u32::try_from(abs_start),
            u32::try_from(slice_len),
            u32::try_from(utf16_len),
        ) else {
            let copied = self
                .string_as_flat_str(parent_handle)
                .and_then(|s| s.get(abs_start..abs_end))
                .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?
                .to_owned();
            return self.alloc_flat_bytes_owned(
                copied.into_bytes(),
                is_ascii,
                utf16_len.min(u32::MAX as usize) as u32,
                0,
                0,
            );
        };
        self.alloc_part_cell(
            parent_handle,
            abs_start_u32,
            slice_len_u32,
            utf16_len_u32,
            is_ascii,
            false,
        )
    }

    /// Allocates a substring of `handle` over UTF-16 code-unit range `[start..end]`.
    ///
    /// For ASCII strings, delegates directly to [`Self::alloc_sliced_string`].
    /// For UTF-16 strings (`STR_KIND_FLAT_UTF16`, `LargeString::Utf16`, UTF-16 `STR_KIND_PART`),
    /// slices in O(1) via a depth-1 `STR_KIND_PART` cell (or copies short slices, promoting
    /// all-ASCII slices to `STR_KIND_FLAT_ASCII`).
    pub fn alloc_sliced_utf16_string(
        &mut self,
        handle: Handle,
        start: usize,
        end: usize,
    ) -> EcmaResult<Handle> {
        if end <= start {
            return self.alloc_flat_ascii_cell(&[], 0, 0);
        }
        self.flatten_rope_in_place(handle)?;
        let cell = handle.index();
        let flags = self.gc.flags(cell);
        if flags.contains(STR_FLAG_ASCII) {
            return self.alloc_sliced_string(handle, start, end);
        }
        let slice_len = end - start;
        let (parent_handle, abs_start, parent_units_len, parent_has_lone) = match str_kind(flags) {
            STR_KIND_PART => {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let parent_cell = w2 as u32;
                let base = (w2 >> 32) as usize;
                let part_units = (self.gc.read(cell, STR_WORD3_OFFSET) as usize) / 2;
                if end > part_units {
                    return Err(EcmaError::RangeError("slice end out of bounds".into()));
                }
                let parent_h = Handle::new(HeapKind::String, parent_cell);
                let p_len = self.string_utf16_len(parent_h).unwrap_or(part_units);
                (
                    parent_h,
                    base.saturating_add(start),
                    p_len,
                    flags.contains(STR_FLAG_LONE_SURROGATE),
                )
            }
            STR_KIND_FLAT_UTF16 | STR_KIND_LARGE_FLAT => {
                let p_len = self.string_utf16_len(handle).unwrap_or(0);
                if end > p_len {
                    return Err(EcmaError::RangeError("Invalid string slice bounds".into()));
                }
                (
                    handle,
                    start,
                    p_len,
                    flags.contains(STR_FLAG_LONE_SURROGATE),
                )
            }
            _ => {
                let units = self.collect_utf16_units(handle);
                let end = end.min(units.len());
                let start = start.min(end);
                return self.alloc_utf16_string(&units[start..end]);
            }
        };
        let abs_end = abs_start.saturating_add(slice_len);
        let should_copy = slice_len <= SHORT_JOIN_LIMIT
            || (slice_len < 64
                && parent_units_len.saturating_mul(2) > SLICE_RETENTION_PARENT_MIN_BYTES
                && slice_len.saturating_mul(SLICE_RETENTION_MAX_RATIO) < parent_units_len);
        if should_copy {
            let (is_all_ascii, copied_u16, has_lone) = {
                let Some(parent_units) =
                    self.flat_utf16_units_of_cell_no_part(parent_handle.index())
                else {
                    return Err(EcmaError::TypeError("Expected string receiver".into()));
                };
                let sub = parent_units
                    .get(abs_start..abs_end)
                    .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
                if sub.iter().all(|&u| u < 0x80) {
                    (true, Vec::new(), false)
                } else {
                    let has_lone = if parent_has_lone {
                        has_lone_surrogate_u16(sub)
                    } else {
                        is_low_surrogate(sub[0]) || is_high_surrogate(sub[sub.len() - 1])
                    };
                    (false, sub.to_vec(), has_lone)
                }
            };
            if is_all_ascii {
                let bytes: Vec<u8> = {
                    let Some(parent_units) =
                        self.flat_utf16_units_of_cell_no_part(parent_handle.index())
                    else {
                        return Err(EcmaError::TypeError("Expected string receiver".into()));
                    };
                    parent_units[abs_start..abs_end]
                        .iter()
                        .map(|&u| u as u8)
                        .collect()
                };
                return self.alloc_flat_bytes_owned(
                    bytes,
                    true,
                    slice_len.min(u32::MAX as usize) as u32,
                    0,
                    0,
                );
            }
            return self.alloc_flat_utf16_units_owned(copied_u16, has_lone, 0, 0);
        }
        let has_lone = {
            let Some(parent_units) = self.flat_utf16_units_of_cell_no_part(parent_handle.index())
            else {
                return Err(EcmaError::TypeError("Expected string receiver".into()));
            };
            let sub = parent_units
                .get(abs_start..abs_end)
                .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
            if parent_has_lone {
                has_lone_surrogate_u16(sub)
            } else {
                is_low_surrogate(sub[0]) || is_high_surrogate(sub[sub.len() - 1])
            }
        };
        let byte_len = slice_len.saturating_mul(2);
        let (Ok(abs_start_u32), Ok(byte_len_u32), Ok(slice_len_u32)) = (
            u32::try_from(abs_start),
            u32::try_from(byte_len),
            u32::try_from(slice_len),
        ) else {
            let copied = self
                .flat_utf16_units_of_cell_no_part(parent_handle.index())
                .and_then(|u| u.get(abs_start..abs_end))
                .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?
                .to_vec();
            return self.alloc_flat_utf16_units_owned(copied, has_lone, 0, 0);
        };
        self.alloc_part_cell(
            parent_handle,
            abs_start_u32,
            byte_len_u32,
            slice_len_u32,
            false,
            has_lone,
        )
    }

    /// Returns the first UTF-16 code unit of a string handle, or `None` if empty or not a string.
    pub fn first_code_unit(&self, handle: Handle) -> Option<u16> {
        let mut cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        loop {
            let flags = self.gc.flags(cell);
            if str_kind(flags) == STR_KIND_ROPE {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let left = w2 as u32;
                let right = (w2 >> 32) as u32;
                if self.gc.storage(left) > 0 {
                    cell = left;
                } else {
                    cell = right;
                }
                continue;
            }
            if let Some(units) = self.flat_utf16_units_of_cell(cell) {
                return units.first().copied();
            }
            let bytes = self.flat_utf8_bytes_of_cell(cell)?;
            if flags.contains(STR_FLAG_ASCII) {
                return bytes.first().copied().map(u16::from);
            }
            return std::str::from_utf8(bytes).ok()?.encode_utf16().next();
        }
    }

    /// Returns the last UTF-16 code unit of a string handle, or `None` if empty or not a string.
    pub fn last_code_unit(&self, handle: Handle) -> Option<u16> {
        let mut cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        loop {
            let flags = self.gc.flags(cell);
            if str_kind(flags) == STR_KIND_ROPE {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let left = w2 as u32;
                let right = (w2 >> 32) as u32;
                if self.gc.storage(right) > 0 {
                    cell = right;
                } else {
                    cell = left;
                }
                continue;
            }
            if let Some(units) = self.flat_utf16_units_of_cell(cell) {
                return units.last().copied();
            }
            let bytes = self.flat_utf8_bytes_of_cell(cell)?;
            if flags.contains(STR_FLAG_ASCII) {
                return bytes.last().copied().map(u16::from);
            }
            return std::str::from_utf8(bytes)
                .ok()?
                .chars()
                .next_back()
                .map(|ch| {
                    let mut buf = [0u16; 2];
                    let enc = ch.encode_utf16(&mut buf);
                    enc[enc.len() - 1]
                });
        }
    }

    /// Appends the UTF-16 code units of `handle` (walking any rope iteratively) to `out`.
    pub fn append_utf16_to(&self, handle: Handle, out: &mut Vec<u16>) {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return;
        }
        self.append_cell_utf16_to(cell, out);
    }

    fn append_cell_utf16_to(&self, root: u32, out: &mut Vec<u16>) {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            let flags = self.gc.flags(cur);
            if str_kind(flags) == STR_KIND_ROPE {
                let w2 = self.gc.read(cur, STR_WORD2_OFFSET);
                stack.push((w2 >> 32) as u32);
                stack.push(w2 as u32);
            } else if let Some(units) = self.flat_utf16_units_of_cell(cur) {
                out.extend_from_slice(units);
            } else if let Some(bytes) = self.flat_utf8_bytes_of_cell(cur) {
                if flags.contains(STR_FLAG_ASCII) {
                    out.extend(bytes.iter().copied().map(u16::from));
                } else if let Ok(s) = std::str::from_utf8(bytes) {
                    out.extend(s.encode_utf16());
                }
            }
        }
    }

    /// Collects the UTF-16 code units of a string handle (walking any rope iteratively).
    pub fn collect_utf16_units(&self, handle: Handle) -> Vec<u16> {
        let Some(cap) = self.string_utf16_len(handle) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(cap);
        self.append_cell_utf16_to(handle.index(), &mut out);
        out
    }

    /// Returns the UTF-16 code unit at `index` in a string handle, or `None` if out of bounds.
    pub fn string_code_unit_at(&self, handle: Handle, mut index: usize) -> Option<u16> {
        let mut cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        loop {
            let flags = self.gc.flags(cell);
            let len = self.gc.storage(cell) as usize;
            if index >= len {
                return None;
            }
            if str_kind(flags) == STR_KIND_ROPE {
                let w2 = self.gc.read(cell, STR_WORD2_OFFSET);
                let left = w2 as u32;
                let right = (w2 >> 32) as u32;
                let l_len = self.gc.storage(left) as usize;
                if index < l_len {
                    cell = left;
                } else {
                    index -= l_len;
                    cell = right;
                }
                continue;
            }
            if let Some(units) = self.flat_utf16_units_of_cell(cell) {
                return units.get(index).copied();
            }
            let bytes = self.flat_utf8_bytes_of_cell(cell)?;
            if flags.contains(STR_FLAG_ASCII) {
                return bytes.get(index).copied().map(u16::from);
            }
            return std::str::from_utf8(bytes).ok()?.encode_utf16().nth(index);
        }
    }

    /// Returns the UTF-16 code units of a string `JsValue`, or `None` if not a string.
    #[inline]
    pub fn string_to_utf16_units(&self, value: JsValue) -> Option<Vec<u16>> {
        let handle = value.as_handle()?;
        if handle.kind() != HeapKind::String {
            return None;
        }
        Some(self.collect_utf16_units(handle))
    }

    fn append_cell_bytes_to(&self, root: u32, out: &mut Vec<u8>) {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            let flags = self.gc.flags(cur);
            if str_kind(flags) == STR_KIND_ROPE {
                let w2 = self.gc.read(cur, STR_WORD2_OFFSET);
                stack.push((w2 >> 32) as u32);
                stack.push(w2 as u32);
            } else if let Some(units) = self.flat_utf16_units_of_cell(cur) {
                out.extend_from_slice(String::from_utf16_lossy(units).as_bytes());
            } else if let Some(bytes) = self.flat_utf8_bytes_of_cell(cur) {
                out.extend_from_slice(bytes);
            }
        }
    }

    fn append_string_to(&self, handle: Handle, out: &mut String) {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return;
        }
        let mut stack = vec![cell];
        while let Some(cur) = stack.pop() {
            let flags = self.gc.flags(cur);
            if str_kind(flags) == STR_KIND_ROPE {
                let w2 = self.gc.read(cur, STR_WORD2_OFFSET);
                stack.push((w2 >> 32) as u32);
                stack.push(w2 as u32);
            } else if let Some(units) = self.flat_utf16_units_of_cell(cur) {
                out.push_str(&String::from_utf16_lossy(units));
            } else if let Some(bytes) = self.flat_utf8_bytes_of_cell(cur)
                && let Ok(s) = std::str::from_utf8(bytes)
            {
                out.push_str(s);
            }
        }
    }

    /// Iteratively materializes a rope (or flat/part/large-flat string) without recursion.
    /// Lone surrogates are replaced with U+FFFD (lossy).
    pub fn collect_cons_string(&self, handle: Handle) -> String {
        let cap = self.string_byte_len(handle).unwrap_or(0);
        let mut out = String::with_capacity(cap);
        self.append_string_to(handle, &mut out);
        out
    }

    /// Flattens a `STR_KIND_ROPE` cell in place using an explicit stack (no recursion).
    ///
    /// - Short ASCII ropes (`<= SHORT_JOIN_LIMIT` bytes) are written directly into the
    ///   rope cell itself as `STR_KIND_FLAT_ASCII` (zero allocation, zero hops).
    /// - Longer ropes allocate a single flat/large-flat cell and rewrite the rope cell
    ///   in place to a depth-1 `STR_KIND_PART` pointing at it, preserving cached hash
    ///   and atom metadata and firing the write barrier.
    pub fn flatten_rope_in_place(&mut self, handle: Handle) -> EcmaResult<()> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return Err(EcmaError::TypeError("Expected string receiver".into()));
        }
        let flags = self.gc.flags(cell);
        if str_kind(flags) != STR_KIND_ROPE {
            return Ok(());
        }
        let utf16_len = self.gc.storage(cell);
        let is_ascii = flags.contains(STR_FLAG_ASCII);
        let has_lone = flags.contains(STR_FLAG_LONE_SURROGATE);

        if is_ascii && !has_lone && (utf16_len as usize) <= SHORT_JOIN_LIMIT {
            let mut buf = [0u8; SHORT_JOIN_LIMIT];
            let mut pos = 0usize;
            let mut stack = vec![cell];
            while let Some(cur) = stack.pop() {
                let cf = self.gc.flags(cur);
                if str_kind(cf) == STR_KIND_ROPE {
                    let w2 = self.gc.read(cur, STR_WORD2_OFFSET);
                    stack.push((w2 >> 32) as u32);
                    stack.push(w2 as u32);
                } else if let Some(bytes) = self.flat_utf8_bytes_of_cell(cur) {
                    let end = pos.saturating_add(bytes.len()).min(SHORT_JOIN_LIMIT);
                    buf[pos..end].copy_from_slice(&bytes[..(end - pos)]);
                    pos = end;
                }
            }
            arena_store::write_arena_bytes(&mut self.gc, cell, STR_WORD2_OFFSET, &buf[..pos]);
            self.gc.set_flags(
                cell,
                CellFlags::from_bits(STR_KIND_FLAT_ASCII | STR_FLAG_ASCII.bits()),
            );
            return Ok(());
        }

        if has_lone || !is_ascii {
            let mut units = Vec::with_capacity(utf16_len as usize);
            self.append_cell_utf16_to(cell, &mut units);
            let byte_len = units.len().saturating_mul(2);
            let flat_h = self.alloc_flat_utf16_units_owned(units, has_lone, 0, 0)?;
            let mut part_flags = STR_KIND_PART;
            if has_lone {
                part_flags |= STR_FLAG_LONE_SURROGATE.bits();
            }
            self.gc.set_flags(cell, CellFlags::from_bits(part_flags));
            self.gc.write_raw(
                cell,
                STR_WORD2_OFFSET,
                arena_store::pack_u32_pair(flat_h.index(), 0),
            );
            self.gc.write_raw(cell, STR_WORD3_OFFSET, byte_len as u64);
            self.gc.barrier(cell);
            return Ok(());
        }

        let est_bytes = self.gc.read(cell, STR_WORD3_OFFSET) as usize;
        let mut bytes = Vec::with_capacity(est_bytes);
        self.append_cell_bytes_to(cell, &mut bytes);
        let byte_len = bytes.len();
        let flat_h = self.alloc_flat_bytes_owned(bytes, true, utf16_len, 0, 0)?;
        self.gc.set_flags(
            cell,
            CellFlags::from_bits(STR_KIND_PART | STR_FLAG_ASCII.bits()),
        );
        self.gc.write_raw(
            cell,
            STR_WORD2_OFFSET,
            arena_store::pack_u32_pair(flat_h.index(), 0),
        );
        self.gc.write_raw(cell, STR_WORD3_OFFSET, byte_len as u64);
        self.gc.barrier(cell);
        Ok(())
    }

    /// Flattens a `STR_KIND_ROPE` in place and returns its contiguous `&str`,
    /// or `None` if the string contains a lone surrogate.
    pub fn flatten_string(&mut self, handle: Handle) -> Option<&str> {
        self.flatten_string_info(handle).map(|(s, _)| s)
    }

    /// Flattens a `STR_KIND_ROPE` in place if needed and returns `(text, is_ascii)`.
    /// Returns `None` if the string contains a lone surrogate or allocation fails.
    pub fn flatten_string_info(&mut self, handle: Handle) -> Option<(&str, bool)> {
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(handle.index()) {
            return None;
        }
        self.flatten_rope_in_place(handle).ok()?;
        let is_ascii = self.string_is_ascii(handle);
        let s = self.string_as_flat_str(handle)?;
        Some((s, is_ascii))
    }

    /// Allocates a `BigInt` object holding an inline `i128`.
    #[inline]
    pub fn alloc_bigint(&mut self, n: i128) -> EcmaResult<JsValue> {
        let handle = self.alloc_bigint_cell(n)?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates a `BigInt` object holding an arbitrary-precision [`crate::bigint::JsBigInt`].
    #[inline]
    pub fn alloc_js_bigint(&mut self, n: crate::bigint::JsBigInt) -> EcmaResult<JsValue> {
        let handle = self.alloc_js_bigint_cell(n)?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates an empty ordinary object with root shape.
    pub fn alloc_object(&mut self, proto: Option<Handle>) -> EcmaResult<Handle> {
        self.check_budget(HEADER_BYTES)?;
        let init = CellInit::new(HeapKind::Object as u8)
            .with_shape(ShapeId::ROOT.0)
            .with_flags(CellFlags::EXTENSIBLE)
            .with_proto(proto.map_or(0, Handle::index));
        let cell = self.alloc_arena_cell(arena_store::OBJ_CELL_WORDS, init)?;
        Ok(Handle::new(HeapKind::Object, cell))
    }

    /// Allocates an empty ordinary object with root shape and pre-sized overflow
    /// slot storage when `overflow_cap > 0`.
    pub(crate) fn alloc_object_with_overflow_cap(
        &mut self,
        proto: Option<Handle>,
        overflow_cap: u32,
    ) -> EcmaResult<Handle> {
        let handle = self.alloc_object(proto)?;
        if overflow_cap > 0
            && let Ok(storage) =
                arena_store::alloc_slots_cell(&mut self.gc, &mut self.tables, overflow_cap, &[])
        {
            self.gc.set_storage(handle.index(), storage);
        }
        Ok(handle)
    }

    /// Allocates an ordinary object with `shape` and up to `INLINE_PROP_SLOTS` initialized inline slots.
    pub(crate) fn alloc_object_with_inline(
        &mut self,
        proto: Option<Handle>,
        shape: ShapeId,
        slots: &[JsValue],
    ) -> EcmaResult<Handle> {
        let count = slots.len().min(INLINE_PROP_SLOTS);
        let size = HEADER_BYTES + count.saturating_mul(VALUE_BYTES);
        self.check_budget(size)?;
        let init = CellInit::new(HeapKind::Object as u8)
            .with_shape(shape.0)
            .with_flags(CellFlags::EXTENSIBLE)
            .with_proto(proto.map_or(0, Handle::index));
        let cell = self.alloc_arena_cell(arena_store::OBJ_CELL_WORDS, init)?;
        for (i, &val) in slots[..count].iter().enumerate() {
            self.gc.write_value(
                cell,
                arena_store::OBJ_INLINE_OFFSET + i as u32,
                val.to_bits(),
            );
        }
        self.gc
            .write_raw(cell, arena_store::OBJ_SLOT_LEN_OFFSET, count as u64);
        Ok(Handle::new(HeapKind::Object, cell))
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

    /// Allocates an ordinary object with `shape` and every slot of that shape.
    pub(crate) fn alloc_object_with_slots(
        &mut self,
        proto: Option<Handle>,
        shape: ShapeId,
        slots: &[JsValue],
    ) -> EcmaResult<Handle> {
        let handle = self.alloc_object_with_inline(proto, shape, slots)?;
        for (slot, &val) in slots.iter().enumerate().skip(INLINE_PROP_SLOTS) {
            arena_store::write_obj_slot(
                &mut self.gc,
                &mut self.tables,
                handle.index(),
                slot as u32,
                val,
            )
            .map_err(|_| EcmaError::OutOfMemory)?;
        }
        Ok(handle)
    }

    /// Copies property slots from `src` into `dst`, sets `dst`'s shape to `shape`,
    /// and runs a single write barrier on `dst`.
    ///
    /// When `copies` is `None`, every slot `0..src_slot_len` is copied verbatim
    /// (fast path for spreading into an empty root-shaped `dst`).
    /// When `copies` is `Some(plan)`, each `(dst_slot, src_slot)` pair is copied.
    pub(crate) fn copy_object_slots_with_shape(
        &mut self,
        dst: Handle,
        src: Handle,
        shape: ShapeId,
        copies: Option<&[(u16, u16)]>,
    ) -> EcmaResult<()> {
        let dst_cell = dst.index();
        let src_cell = src.index();
        match copies {
            None => {
                let src_len = self.gc.read(src_cell, arena_store::OBJ_SLOT_LEN_OFFSET) as u32;
                let inline_n = (src_len as usize).min(INLINE_PROP_SLOTS) as u32;
                for i in 0..inline_n {
                    let bits = self.gc.read(src_cell, arena_store::OBJ_INLINE_OFFSET + i);
                    self.gc
                        .write_value(dst_cell, arena_store::OBJ_INLINE_OFFSET + i, bits);
                }
                if src_len > INLINE_PROP_SLOTS as u32 {
                    let ov_len = src_len - INLINE_PROP_SLOTS as u32;
                    let src_storage = self.gc.storage(src_cell);
                    let mut ov_vals: Vec<JsValue> = Vec::with_capacity(ov_len as usize);
                    for i in 0..ov_len {
                        let v = if src_storage != 0 {
                            JsValue::from_bits(
                                self.gc
                                    .read(src_storage, arena_store::SLOTS_DATA_OFFSET + i),
                            )
                        } else {
                            JsValue::undefined()
                        };
                        ov_vals.push(v);
                    }
                    let new_storage = arena_store::alloc_slots_cell(
                        &mut self.gc,
                        &mut self.tables,
                        ov_len,
                        &ov_vals,
                    )
                    .map_err(|_| EcmaError::OutOfMemory)?;
                    self.gc.set_storage(dst_cell, new_storage);
                }
                self.gc
                    .write_raw(dst_cell, arena_store::OBJ_SLOT_LEN_OFFSET, src_len as u64);
            }
            Some(plan) => {
                for &(dst_slot, src_slot) in plan {
                    let val = arena_store::read_obj_slot(&self.gc, src_cell, src_slot as u32)
                        .unwrap_or_else(JsValue::undefined);
                    arena_store::write_obj_slot(
                        &mut self.gc,
                        &mut self.tables,
                        dst_cell,
                        dst_slot as u32,
                        val,
                    )
                    .map_err(|_| EcmaError::OutOfMemory)?;
                }
            }
        }
        self.gc.set_shape(dst_cell, shape.0);
        self.write_barrier(dst_cell as usize);
        Ok(())
    }

    /// Marks any allocated cell as having been installed on a prototype chain.
    #[inline]
    pub(crate) fn mark_as_prototype(&mut self, handle: Handle) {
        let cell = handle.index();
        if self.gc.is_allocated(cell) {
            arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::IS_PROTOTYPE, true);
        }
    }

    /// Returns `true` when `handle` is marked as being on a prototype chain.
    #[inline]
    pub(crate) fn is_prototype_cell(&self, handle: Handle) -> bool {
        let cell = handle.index();
        self.gc.is_allocated(cell) && self.gc.flags(cell).contains(CellFlags::IS_PROTOTYPE)
    }

    /// Marks a prototype object as watched by the VM's iteration-intact guard.
    #[inline]
    pub(crate) fn mark_iter_watched(&mut self, handle: Handle) {
        let cell = handle.index();
        if self.gc.is_allocated(cell) {
            arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::IS_PROTOTYPE, true);
            if !self.iter_watched_protos.contains(&cell) {
                self.iter_watched_protos.push(cell);
            }
        }
    }

    /// Adds or removes `handle` from the VM's iteration-intact watched prototype table.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn set_iter_watched(&mut self, handle: Handle, watched: bool) {
        if watched {
            self.mark_iter_watched(handle);
        } else {
            let cell = handle.index();
            self.iter_watched_protos.retain(|&c| c != cell);
        }
    }

    /// Returns `true` when `handle` is watched by the VM's iteration-intact guard.
    /// Fast-paths to `false` whenever `IS_PROTOTYPE` is unset on the cell header.
    #[inline]
    pub(crate) fn is_iter_watched(&self, handle: Handle) -> bool {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return false;
        }
        if !self.gc.flags(cell).contains(CellFlags::IS_PROTOTYPE) {
            return false;
        }
        self.iter_watched_protos.contains(&cell)
    }

    /// Returns a reusable small array backing vector with capacity at least `min_cap`.
    #[inline]
    pub(crate) fn take_reusable_array_vec(&mut self, min_cap: usize) -> Vec<JsValue> {
        if min_cap <= 16
            && let Some(mut v) = self.tables.free_array_vecs.pop()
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

    /// Allocates a holey array of length `len`, storing small arrays
    /// directly inline without a backing `Vec`.
    #[inline]
    pub fn alloc_holey_array(&mut self, len: usize) -> EcmaResult<Handle> {
        if len <= arena_store::INLINE_ARRAY_CAP {
            let empty = [JsValue::empty().to_bits(); arena_store::INLINE_ARRAY_CAP];
            return self.alloc_inline_array_bits(&empty[..len]);
        }
        self.alloc_array(vec![JsValue::empty(); len])
    }

    /// Allocates an empty `Map` object, reusing a recycled `JsMap` from the pool when available.
    #[inline]
    pub fn alloc_empty_map(&mut self) -> EcmaResult<Handle> {
        let side_cost = arena_store::map_side_cost(0);
        self.check_budget(HEADER_BYTES + side_cost)?;
        let proto = self.default_protos.map;
        let map = self.tables.free_maps.pop().unwrap_or_default();
        let idx = self.tables.maps.alloc(map);
        self.alloc_payload_cell(HeapKind::Map, idx, proto, side_cost)
            .inspect_err(|_| {
                if let Some(mut m) = self.tables.maps.free(idx)
                    && self.tables.free_maps.len() < arena_store::MAX_FREE_MAPS
                {
                    m.clear();
                    self.tables.free_maps.push(m);
                }
            })
    }

    /// Allocates a small inline-stored dense array (`bits.len() <= INLINE_ARRAY_CAP`)
    /// directly in the arena without allocating a backing `Vec`.
    pub(crate) fn alloc_inline_array_bits(&mut self, bits: &[u64]) -> EcmaResult<Handle> {
        debug_assert!(bits.len() <= arena_store::INLINE_ARRAY_CAP);
        let len = bits.len() as u32;
        let arr_proto = self.default_protos.array;
        let init = CellInit::new(HeapKind::Array as u8)
            .with_shape(FAST_META_INLINE_ARRAY)
            .with_flags(CellFlags::EXTENSIBLE.with(arena_store::ARRAY_FLAG_INLINE))
            .with_proto(arr_proto);
        let cell = self.alloc_arena_cell(arena_store::inline_array_cell_words(len), init)?;
        self.gc
            .write_raw(cell, 1, crate::gc::header::encode_word1(arr_proto, len));
        for (i, &b) in bits.iter().enumerate() {
            self.gc
                .write_value(cell, crate::gc::header::HEADER_WORDS + i as u32, b);
        }
        Ok(Handle::new(HeapKind::Array, cell))
    }

    /// Allocates a pending promise object.
    pub fn alloc_promise(&mut self) -> EcmaResult<Handle> {
        let side_cost = arena_store::promise_side_cost(0);
        self.check_budget(HEADER_BYTES + side_cost)?;
        let proto = self.default_protos.promise;
        let idx = self.tables.promises.alloc(JsPromise {
            state: PromiseState::Pending,
            reactions: Vec::new(),
        });
        self.alloc_payload_cell(HeapKind::Promise, idx, proto, side_cost)
            .inspect_err(|_| {
                self.tables.promises.free(idx);
            })
    }

    /// Returns the UTF-8 string contents if `handle` references a well-formed string object,
    /// or `None` if it is not a string or contains a lone surrogate.
    #[inline]
    pub fn get_string(&self, handle: Handle) -> Option<Cow<'_, str>> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        if let Some(flat) = self.string_as_flat_str(handle) {
            return Some(Cow::Borrowed(flat));
        }
        if self.gc.flags(cell).contains(STR_FLAG_LONE_SURROGATE) {
            return None;
        }
        Some(Cow::Owned(self.collect_cons_string(handle)))
    }

    /// Returns `(text, is_ascii)` if `handle` references a well-formed string object,
    /// or `None` if it is not a string or contains a lone surrogate.
    #[inline]
    pub fn get_string_info(&self, handle: Handle) -> Option<(Cow<'_, str>, bool)> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        let is_ascii = self.gc.flags(cell).contains(STR_FLAG_ASCII);
        if let Some(flat) = self.string_as_flat_str(handle) {
            return Some((Cow::Borrowed(flat), is_ascii));
        }
        if self.gc.flags(cell).contains(STR_FLAG_LONE_SURROGATE) {
            return None;
        }
        Some((Cow::Owned(self.collect_cons_string(handle)), is_ascii))
    }

    /// Returns the string contents of `handle`, replacing any lone surrogates with U+FFFD.
    /// Use only for output leaving the engine or number parsing.
    #[inline]
    pub fn get_string_lossy(&self, handle: Handle) -> Option<Cow<'_, str>> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        if let Some(flat) = self.string_as_flat_str(handle) {
            return Some(Cow::Borrowed(flat));
        }
        Some(Cow::Owned(self.collect_cons_string(handle)))
    }

    /// Returns the property-key encoding of `handle`: normal UTF-8 for well-formed strings,
    /// or `UTF16_KEY_PREFIX` + hex UTF-16 units for strings containing lone surrogates.
    #[inline]
    pub fn get_string_key(&self, handle: Handle) -> Option<Cow<'_, str>> {
        let cell = handle.index();
        if handle.kind() != HeapKind::String || !self.is_live_string_cell(cell) {
            return None;
        }
        if let Some(flat) = self.string_as_flat_str(handle) {
            return Some(Cow::Borrowed(flat));
        }
        if self.gc.flags(cell).contains(STR_FLAG_LONE_SURROGATE) {
            let units = self.collect_utf16_units(handle);
            Some(Cow::Owned(encode_utf16_key(&units)))
        } else {
            Some(Cow::Owned(self.collect_cons_string(handle)))
        }
    }

    /// Returns the UTF-8 string contents if `value` is a well-formed string handle,
    /// or `None` if it is not a string or contains a lone surrogate.
    #[inline]
    pub fn as_str(&self, value: JsValue) -> Option<Cow<'_, str>> {
        self.get_string(value.as_handle()?)
    }

    /// Returns `(text, is_ascii)` if `value` is a well-formed string handle,
    /// or `None` if it is not a string or contains a lone surrogate.
    #[inline]
    pub fn as_str_info(&self, value: JsValue) -> Option<(Cow<'_, str>, bool)> {
        self.get_string_info(value.as_handle()?)
    }

    /// Returns the string contents of `value`, replacing any lone surrogates with U+FFFD.
    /// Use only for output leaving the engine or number parsing.
    #[inline]
    pub fn as_str_lossy(&self, value: JsValue) -> Option<Cow<'_, str>> {
        self.get_string_lossy(value.as_handle()?)
    }

    /// Returns the property-key encoding of `value`.
    #[inline]
    pub fn as_str_key(&self, value: JsValue) -> Option<Cow<'_, str>> {
        self.get_string_key(value.as_handle()?)
    }

    /// Exact ECMAScript equality for two string handles, using cached length and hash fast paths.
    pub fn string_eq(&self, a: Handle, b: Handle) -> bool {
        if a == b {
            return true;
        }
        let (Some(la), Some(lb)) = (self.string_utf16_len(a), self.string_utf16_len(b)) else {
            return false;
        };
        if la != lb {
            return false;
        }
        let ha = self.gc.shape(a.index());
        let hb = self.gc.shape(b.index());
        if ha != 0 && hb != 0 && ha != hb {
            return false;
        }
        if let (Some(fa), Some(fb)) = (self.string_as_flat_str(a), self.string_as_flat_str(b)) {
            return fa == fb;
        }
        if let (Some(ua), Some(ub)) = (
            self.flat_utf16_units_of_cell(a.index()),
            self.flat_utf16_units_of_cell(b.index()),
        ) {
            return ua == ub;
        }
        let a_lone = self.string_has_lone_surrogate(a);
        let b_lone = self.string_has_lone_surrogate(b);
        if a_lone != b_lone {
            return false;
        }
        if !a_lone {
            return self.collect_cons_string(a) == self.collect_cons_string(b);
        }
        self.collect_utf16_units(a) == self.collect_utf16_units(b)
    }

    /// Checks ECMAScript `SameValue(x, y)` equality.
    ///
    /// Differs from `===` in that `NaN` equals `NaN` and `+0` does not equal `-0`.
    /// Strings (including UTF-16 and cons strings) and BigInts are compared by value.
    pub(crate) fn same_value(&self, a: JsValue, b: JsValue) -> bool {
        if a.to_bits() == b.to_bits() {
            return true;
        }
        if let (Some(na), Some(nb)) = (a.as_number(), b.as_number()) {
            return (na.is_nan() && nb.is_nan()) || na.to_bits() == nb.to_bits();
        }
        if let (Some(ha), Some(hb)) = (a.as_handle(), b.as_handle()) {
            if ha.kind() == HeapKind::String && hb.kind() == HeapKind::String {
                return self.string_eq(ha, hb);
            }
            if ha.kind() == HeapKind::BigInt && hb.kind() == HeapKind::BigInt {
                return matches!(
                    (self.js_bigint(ha), self.js_bigint(hb)),
                    (Some(ba), Some(bb)) if ba == bb
                );
            }
            if ha.kind() == HeapKind::Symbol && hb.kind() == HeapKind::Symbol {
                return matches!(
                    (self.symbol(ha), self.symbol(hb)),
                    (Some(sa), Some(sb)) if sa.id == sb.id
                );
            }
        }
        false
    }

    /// Exact ECMAScript lexicographical comparison by UTF-16 code units.
    pub fn string_cmp(&self, a: Handle, b: Handle) -> std::cmp::Ordering {
        if a == b {
            return std::cmp::Ordering::Equal;
        }
        if a.kind() != HeapKind::String
            || b.kind() != HeapKind::String
            || !self.is_live_string_cell(a.index())
            || !self.is_live_string_cell(b.index())
        {
            return std::cmp::Ordering::Equal;
        }
        if self.string_is_ascii(a) && self.string_is_ascii(b) {
            return match (self.string_as_flat_str(a), self.string_as_flat_str(b)) {
                (Some(fa), Some(fb)) => fa.cmp(fb),
                _ => self
                    .collect_cons_string(a)
                    .cmp(&self.collect_cons_string(b)),
            };
        }
        if let (Some(ua), Some(ub)) = (
            self.flat_utf16_units_of_cell(a.index()),
            self.flat_utf16_units_of_cell(b.index()),
        ) {
            return ua.cmp(ub);
        }
        let ua = self.collect_utf16_units(a);
        let ub = self.collect_utf16_units(b);
        ua.cmp(&ub)
    }

    /// Charges delta bytes when a mutable container grows (arrays, maps, sets, object slots).
    pub fn grow_accounting(&mut self, delta: usize) -> EcmaResult<()> {
        self.check_budget(delta)?;
        self.side_bytes = self.side_bytes.saturating_add(delta);
        Ok(())
    }

    /// Releases delta bytes when a mutable container shrinks.
    pub fn shrink_accounting(&mut self, delta: usize) {
        debug_assert!(
            delta <= self.side_bytes,
            "side_bytes underflow in shrink_accounting: delta={delta} > side_bytes={}",
            self.side_bytes
        );
        self.side_bytes = self.side_bytes.saturating_sub(delta);
    }

    /// Mutates array `handle`'s element vector and updates `side_bytes` by the
    /// exact delta between old and new `array_side_cost`.
    #[inline]
    pub(crate) fn update_array_elems<R>(
        &mut self,
        handle: Handle,
        f: impl FnOnce(&mut view::ArrayViewMut<'_>) -> R,
    ) -> Option<R> {
        // `ArrayViewMut::drop` synchronizes the cell and updates `side_bytes`
        // for both inline and `Vec`-backed arrays (including promotion).
        let mut a = self.array_mut(handle)?;
        Some(f(&mut a))
    }

    /// Adjusts `side_bytes` after a generator's `regs` vector changes length from
    /// `old_len` to `new_len`, using the same `generator_side_cost` as `free_cell`.
    #[inline]
    pub(crate) fn account_generator_regs_delta(&mut self, old_len: usize, new_len: usize) {
        let old_cost = arena_store::generator_side_cost(old_len);
        let new_cost = arena_store::generator_side_cost(new_len);
        if new_cost > old_cost {
            self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
        } else if old_cost > new_cost {
            self.shrink_accounting(old_cost - new_cost);
        }
    }

    /// Mutates generator `handle` and updates `side_bytes` by the exact delta
    /// between old and new `generator_side_cost(regs.len())`.
    #[inline]
    pub(crate) fn update_generator<R>(
        &mut self,
        handle: Handle,
        f: impl FnOnce(&mut JsGenerator) -> R,
    ) -> Option<R> {
        let (old_len, new_len, ret) = {
            let g = self.generator_mut(handle)?;
            let old_len = g.regs.len();
            let ret = f(g);
            let new_len = g.regs.len();
            (old_len, new_len, ret)
        };
        self.account_generator_regs_delta(old_len, new_len);
        Some(ret)
    }

    /// Fast single-element push onto a plain mutable array without double slot lookup.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn array_push_fast(&mut self, handle: Handle, val: JsValue) -> Option<i32> {
        if self.max_heap_bytes > 0
            && self.full_trigger_bytes().saturating_add(8) >= self.next_full_trigger
        {
            return None;
        }
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Array as u8 {
            return None;
        }
        if self.gc.flags(cell).contains(arena_store::ARRAY_FLAG_INLINE) {
            let len = self.gc.storage(cell) as usize;
            let cap = arena_store::inline_array_cap(&self.gc, cell);
            if len >= cap || len >= i32::MAX as usize {
                return None;
            }
            self.gc.write_value(
                cell,
                crate::gc::header::HEADER_WORDS + len as u32,
                val.to_bits(),
            );
            self.gc.set_storage_raw(cell, (len + 1) as u32);
            return Some((len + 1) as i32);
        }
        let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        let elems = self.tables.arrays.get_mut(idx)?;
        if elems.len() >= i32::MAX as usize {
            return None;
        }
        elems.push(val);
        let new_len = elems.len();
        // JIT code reads the length and element pointer cached in the cell.
        arena_store::sync_array_cell(&mut self.gc, cell, elems);
        self.side_bytes = self
            .side_bytes
            .saturating_add(arena_store::array_side_cost(1));
        if val.as_handle().is_some() {
            self.gc.barrier(cell);
        }
        Some(new_len as i32)
    }

    /// Promotes an inline array if needed and pushes `val`, returning the new length.
    /// Returns `None` if `handle` is not an extensible, non-frozen, non-dict `Array`.
    #[cfg(feature = "jit")]
    pub(crate) fn array_push_grow(&mut self, handle: Handle, val: JsValue) -> Option<usize> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Array as u8 {
            return None;
        }
        let flags = self.gc.flags(cell);
        if !flags.contains(CellFlags::EXTENSIBLE)
            || flags.contains(CellFlags::FROZEN)
            || flags.contains(CellFlags::DICT_MODE)
        {
            return None;
        }
        let mut a = self.array_mut(handle)?;
        a.push(val);
        let new_len = a.len();
        drop(a);
        if val.as_handle().is_some() {
            self.gc.barrier(cell);
        }
        Some(new_len)
    }

    /// Fast pop from a plain mutable array without double slot lookup.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn array_pop_fast(&mut self, handle: Handle) -> Option<JsValue> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Array as u8 {
            return None;
        }
        if self.gc.flags(cell).contains(arena_store::ARRAY_FLAG_INLINE) {
            let len = self.gc.storage(cell) as usize;
            if len == 0 {
                return Some(JsValue::undefined());
            }
            let last_off = crate::gc::header::HEADER_WORDS + (len - 1) as u32;
            let last = JsValue::from_bits(self.gc.read(cell, last_off));
            if last.is_empty() {
                return None;
            }
            self.gc.write_raw(cell, last_off, 0);
            self.gc.set_storage_raw(cell, (len - 1) as u32);
            return Some(last);
        }
        let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        let elems = self.tables.arrays.get_mut(idx)?;
        let Some(last) = elems.last().copied() else {
            return Some(JsValue::undefined());
        };
        if last.is_empty() {
            return None;
        }
        let popped = elems.pop()?;
        arena_store::sync_array_cell(&mut self.gc, cell, elems);
        self.shrink_accounting(arena_store::array_side_cost(1));
        Some(popped)
    }

    /// Returns the inline `i128` `BigInt` value if `value` is a small `BigInt` handle.
    #[inline]
    pub fn as_bigint(&self, value: JsValue) -> Option<i128> {
        self.bigint(value.as_handle()?)
    }

    /// Returns the arbitrary-precision [`crate::bigint::JsBigInt`] if `value` is a `BigInt` handle.
    #[inline]
    pub fn as_js_bigint(&self, value: JsValue) -> Option<crate::bigint::JsBigInt> {
        self.js_bigint(value.as_handle()?)
    }

    /// Borrows the raw byte slice of an `ArrayBuffer` or `SharedArrayBuffer`.
    #[inline]
    pub fn buffer_bytes(&self, handle: Handle) -> Option<&[u8]> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        match arena_store::heap_kind_from_u8(self.gc.kind(cell))? {
            HeapKind::ArrayBuffer => Some(self.tables.array_buffers.get(idx)?.data.as_slice()),
            HeapKind::SharedArrayBuffer => {
                Some(self.tables.shared_array_buffers.get(idx)?.as_slice())
            }
            _ => None,
        }
    }

    /// Borrows the raw byte slice of an `ArrayBuffer` or `SharedArrayBuffer`,
    /// running any registered `on_before_read` hook first.
    #[inline]
    pub fn buffer_bytes_synced(&mut self, handle: Handle) -> Option<&[u8]> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        match arena_store::heap_kind_from_u8(self.gc.kind(cell))? {
            HeapKind::ArrayBuffer => {
                let b = self.tables.array_buffers.get_mut(idx)?;
                if let Some(hook) = b.on_before_read.clone() {
                    hook(&mut b.data);
                }
                Some(b.data.as_slice())
            }
            HeapKind::SharedArrayBuffer => {
                Some(self.tables.shared_array_buffers.get(idx)?.as_slice())
            }
            _ => None,
        }
    }

    /// Mutably borrows the raw byte slice of an `ArrayBuffer` or `SharedArrayBuffer`.
    #[inline]
    pub fn buffer_bytes_mut(&mut self, handle: Handle) -> Option<&mut [u8]> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        match arena_store::heap_kind_from_u8(self.gc.kind(cell))? {
            HeapKind::ArrayBuffer => {
                let b = self.tables.array_buffers.get_mut(idx)?;
                if let Some(hook) = b.on_before_read.clone() {
                    hook(&mut b.data);
                }
                b.dirty = true;
                Some(b.data.as_mut_slice())
            }
            HeapKind::SharedArrayBuffer => Some(
                self.tables
                    .shared_array_buffers
                    .get_mut(idx)?
                    .as_mut_slice(),
            ),
            _ => None,
        }
    }

    /// Returns `true` if an `ArrayBuffer` was mutated by JS since the last clear,
    /// `true` for `SharedArrayBuffer`, or `false` otherwise.
    #[inline]
    pub fn is_buffer_dirty(&self, handle: Handle) -> bool {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return false;
        }
        let idx = self.gc.read(cell, arena_store::PAYLOAD_INDEX_OFFSET) as u32;
        match arena_store::heap_kind_from_u8(self.gc.kind(cell)) {
            Some(HeapKind::ArrayBuffer) => {
                self.tables.array_buffers.get(idx).is_some_and(|b| b.dirty)
            }
            Some(HeapKind::SharedArrayBuffer) => true,
            _ => false,
        }
    }

    /// Clears the dirty flag on an `ArrayBuffer`.
    #[inline]
    pub fn clear_buffer_dirty(&mut self, handle: Handle) {
        if let Some(b) = self.array_buffer_mut(handle) {
            b.dirty = false;
        }
    }

    /// Installs or clears the lazy read-sync hook on an `ArrayBuffer`.
    #[inline]
    pub fn set_buffer_read_hook(&mut self, handle: Handle, hook: Option<BufferReadHook>) {
        if let Some(b) = self.array_buffer_mut(handle) {
            b.on_before_read = hook;
        }
        // A hook can reallocate the store, so views drop their cached pointer.
        self.sync_typed_arrays_for_buffer(handle);
    }

    /// Returns `true` if `cell` is an allocated `HeapKind::Object`.
    #[inline]
    fn is_object_cell(&self, cell: u32) -> bool {
        self.gc.is_allocated(cell) && self.gc.kind(cell) == HeapKind::Object as u8
    }

    /// Returns `true` if `cell` is an allocated cell that may carry [`HostData`].
    #[inline]
    fn supports_host_data(&self, cell: u32) -> bool {
        if !self.gc.is_allocated(cell) {
            return false;
        }
        let kind = self.gc.kind(cell);
        kind == HeapKind::Object as u8
            || kind == HeapKind::Function as u8
            || kind == HeapKind::NativeFn as u8
    }

    /// Sets a named property on an ordinary object, transitioning its hidden class if needed.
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
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Err(EcmaError::TypeError(
                "Cannot set property on non-object".into(),
            ));
        }
        let flags = self.gc.flags(cell);
        let shape = ShapeId(self.gc.shape(cell));
        let frozen = flags.contains(CellFlags::FROZEN);
        let extensible = flags.contains(CellFlags::EXTENSIBLE);
        let is_dict = flags.contains(CellFlags::DICT_MODE);
        let (slot_count, existing_slot, writable) = if is_dict {
            let dict = self.tables.dict_props.get(&cell);
            let slot_count = dict.map_or(0, |d| d.len());
            let existing = dict.and_then(|d| d.get_index(key).map(|i| i as u32));
            let writable = existing
                .and_then(|i| dict.and_then(|d| d.get_entry(i as usize)))
                .and_then(|(_, _, desc)| desc)
                .is_none_or(|d| matches!(d.kind, PropertyKind::Data) && d.attrs.writable);
            (slot_count, existing, writable)
        } else {
            let slot_count = self.gc.read(cell, arena_store::OBJ_SLOT_LEN_OFFSET) as usize;
            let found = shapes.find(shape, key);
            let writable = found.is_none_or(|(_, attrs)| attrs.is_writable_data());
            (slot_count, found.map(|(slot, _)| slot), writable)
        };
        if let Some(slot) = existing_slot {
            if !writable {
                return Ok(slot);
            }
            if is_dict {
                if let Some(dict) = self.tables.dict_props.get_mut(&cell)
                    && let Some((_, v, _)) = dict.get_entry_mut(slot as usize)
                {
                    *v = value;
                }
                self.gc.barrier(cell);
                self.note_global_value_change(cell);
            } else {
                let old_storage = self.gc.storage(cell);
                arena_store::write_obj_slot(&mut self.gc, &mut self.tables, cell, slot, value)
                    .map_err(|_| EcmaError::OutOfMemory)?;
                if self.gc.storage(cell) != old_storage {
                    self.note_global_struct_change(cell);
                } else {
                    self.note_global_value_change(cell);
                }
            }
            return Ok(slot);
        }
        if frozen || !extensible {
            return Ok(0);
        }
        if is_dict {
            let old_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
                arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
            });
            self.check_budget(VALUE_BYTES)?;
            let dict = self.tables.dict_props.entry(cell).or_default();
            let (idx, _) = dict.insert(key, value, None);
            if self.gc.read(cell, arena_store::OBJ_INLINE_OFFSET) == 0 {
                self.sync_dict_cell_meta(cell);
            }
            let new_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
                arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
            });
            if new_cost >= old_cost {
                self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
            } else {
                self.shrink_accounting(old_cost - new_cost);
            }
            self.gc.barrier(cell);
            self.note_global_struct_change(cell);
            return Ok(idx as u32);
        }
        if slot_count >= self.dict_threshold(handle) {
            self.check_budget(VALUE_BYTES)?;
            return Ok(self.insert_into_dict(handle, key, value, None, shapes));
        }
        let (new_shape, slot, _added) =
            match shapes.try_transition_key(shape, key, SlotAttrs::DEFAULT) {
                Ok(res) => res,
                Err(EcmaError::OutOfMemory) => {
                    self.grow_accounting(VALUE_BYTES)?;
                    return Ok(self.insert_into_dict(handle, key, value, None, shapes));
                }
                Err(e) => return Err(e),
            };
        arena_store::write_obj_slot(&mut self.gc, &mut self.tables, cell, slot, value)
            .map_err(|_| EcmaError::OutOfMemory)?;
        self.gc.set_shape(cell, new_shape.0);
        self.note_global_struct_change(cell);
        Ok(slot)
    }

    /// Returns the own-property count at which `handle` leaves shape mode.
    #[inline]
    fn dict_threshold(&self, handle: Handle) -> usize {
        let cell = handle.index();
        if self.gc.is_allocated(cell) && self.gc.flags(cell).contains(CellFlags::IS_PROTOTYPE) {
            PROTO_DICT_MODE_THRESHOLD
        } else {
            DICT_MODE_THRESHOLD
        }
    }

    /// Converts a shape-mode object cell to dictionary mode inside `tables.dict_props`.
    fn convert_cell_to_dict(&mut self, cell: u32, shapes: &ShapeTable) {
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            return;
        }
        let shape = ShapeId(self.gc.shape(cell));
        let keys = shapes.keys(shape);
        let attrs = shapes.attrs(shape);
        let mut dict = Box::new(DictProperties::with_capacity(keys.len()));
        for (i, (&k, &a)) in keys.iter().zip(attrs.iter()).enumerate() {
            let slot = i as u32;
            let val =
                arena_store::read_obj_slot(&self.gc, cell, slot).unwrap_or_else(JsValue::undefined);
            let desc = if k.is_private() {
                let pair = self.tables.get_accessor(cell, slot).unwrap_or_default();
                Some(private_dict_desc(a, pair))
            } else if a.is_accessor() {
                let pair = self.tables.get_accessor(cell, slot).unwrap_or_default();
                Some(PropertyDescriptor {
                    kind: PropertyKind::Accessor {
                        getter: pair.getter,
                        setter: pair.setter,
                    },
                    attrs: a.to_attributes(),
                })
            } else {
                let pa = a.to_attributes();
                let d = PropertyDescriptor {
                    kind: PropertyKind::Data,
                    attrs: pa,
                };
                d.is_non_default().then_some(d)
            };
            dict.insert(k, val, desc);
        }
        self.tables.dict_props.insert(cell, dict);
        self.tables.accessors.remove(&cell);
        self.gc.set_storage(cell, 0);
        self.gc.write_raw(cell, arena_store::OBJ_SLOT_LEN_OFFSET, 0);
        arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::DICT_MODE, true);
        self.sync_dict_cell_meta(cell);
        let dict_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
            arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
        });
        self.side_bytes = self.side_bytes.saturating_add(dict_cost);
        self.gc.barrier(cell);
        self.note_global_struct_change(cell);
    }

    /// Converts `handle` to dictionary mode and inserts `key`.
    fn insert_into_dict(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        desc: Option<PropertyDescriptor>,
        shapes: &ShapeTable,
    ) -> u32 {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return 0;
        }
        self.convert_cell_to_dict(cell, shapes);
        let old_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
            arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
        });
        let dict = self.tables.dict_props.entry(cell).or_default();
        let (entry, _) = dict.insert(key, value, desc);
        if self.gc.read(cell, arena_store::OBJ_INLINE_OFFSET) == 0 {
            self.sync_dict_cell_meta(cell);
        }
        let new_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
            arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
        });
        if new_cost >= old_cost {
            self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
        } else {
            self.shrink_accounting(old_cost - new_cost);
        }
        self.gc.barrier(cell);
        self.note_global_struct_change(cell);
        entry as u32
    }

    /// Converts `handle` to dictionary mode without adding a property.
    fn convert_to_dict(&mut self, handle: Handle, shapes: &ShapeTable) {
        let cell = handle.index();
        if self.is_object_cell(cell) {
            self.convert_cell_to_dict(cell, shapes);
        }
    }

    /// Transitions a plain ordinary object from `old_shape` to `new_shape` by writing
    /// `val` into inline slot `slot` without allocating, running GC, or throwing.
    #[inline]
    pub(crate) fn transition_object_inline_slot(
        &mut self,
        handle: Handle,
        old_shape: ShapeId,
        new_shape: ShapeId,
        slot: u32,
        val: JsValue,
        expected_proto: Option<Handle>,
    ) -> bool {
        if (slot as usize) >= INLINE_PROP_SLOTS {
            return false;
        }
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return false;
        }
        let flags = self.gc.flags(cell);
        let slot_len = self.gc.read(cell, arena_store::OBJ_SLOT_LEN_OFFSET) as u32;
        let expected_proto_idx = expected_proto.map_or(0, |h| h.index());
        if ShapeId(self.gc.shape(cell)) != old_shape
            || slot_len != slot
            || !flags.contains(CellFlags::EXTENSIBLE)
            || flags.contains(CellFlags::FROZEN)
            || flags.contains(CellFlags::IS_PROTOTYPE)
            || flags.contains(CellFlags::DICT_MODE)
            || !old_shape.is_plain()
            || !new_shape.is_plain()
            || self.gc.proto(cell) != expected_proto_idx
        {
            return false;
        }
        self.gc.set_shape(cell, new_shape.0);
        self.gc
            .write_value(cell, arena_store::OBJ_INLINE_OFFSET + slot, val.to_bits());
        self.gc
            .write_raw(cell, arena_store::OBJ_SLOT_LEN_OFFSET, (slot + 1) as u64);
        self.note_global_struct_change(cell);
        true
    }

    /// Transitions a plain ordinary object from `old_shape` to `new_shape` by writing
    /// `val` into inline or overflow slot `slot` with no name lookup.
    #[inline]
    pub(crate) fn transition_object_slot(
        &mut self,
        handle: Handle,
        old_shape: ShapeId,
        new_shape: ShapeId,
        slot: u32,
        val: JsValue,
        expected_proto: Option<Handle>,
    ) -> bool {
        if (slot as usize) < INLINE_PROP_SLOTS {
            return self.transition_object_inline_slot(
                handle,
                old_shape,
                new_shape,
                slot,
                val,
                expected_proto,
            );
        }
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return false;
        }
        let flags = self.gc.flags(cell);
        let slot_len = self.gc.read(cell, arena_store::OBJ_SLOT_LEN_OFFSET) as u32;
        let expected_proto_idx = expected_proto.map_or(0, |h| h.index());
        if ShapeId(self.gc.shape(cell)) != old_shape
            || slot_len != slot
            || !flags.contains(CellFlags::EXTENSIBLE)
            || flags.contains(CellFlags::FROZEN)
            || flags.contains(CellFlags::IS_PROTOTYPE)
            || flags.contains(CellFlags::DICT_MODE)
            || !old_shape.is_plain()
            || !new_shape.is_plain()
            || self.gc.proto(cell) != expected_proto_idx
        {
            return false;
        }
        if arena_store::write_obj_slot(&mut self.gc, &mut self.tables, cell, slot, val).is_err() {
            return false;
        }
        self.gc.set_shape(cell, new_shape.0);
        self.note_global_struct_change(cell);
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
    pub fn define_property_key(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        desc: PropertyDescriptor,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        self.define_property_key_inner(handle, key, value, desc, shapes, false)
    }

    /// Defines or replaces an own property ignoring extensibility, frozen, and
    /// configurability guards. Used only by snapshot restoration.
    pub(crate) fn force_define_property_key(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        desc: PropertyDescriptor,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<u32> {
        self.define_property_key_inner(handle, key, value, desc, shapes, true)
    }

    fn define_property_key_inner(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        desc: PropertyDescriptor,
        shapes: &mut ShapeTable,
        force: bool,
    ) -> EcmaResult<u32> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Err(EcmaError::TypeError(
                "Cannot define property on non-object".into(),
            ));
        }
        let flags = self.gc.flags(cell);
        let shape = ShapeId(self.gc.shape(cell));
        let frozen = flags.contains(CellFlags::FROZEN);
        let is_dict = flags.contains(CellFlags::DICT_MODE);
        let (slot_count, existing_slot, existing_desc, existing_val) = if is_dict {
            let dict = self.tables.dict_props.get(&cell);
            let existing = dict.and_then(|d| d.get_index(key).map(|i| i as u32));
            let (ev, ed) = existing
                .and_then(|i| dict.and_then(|d| d.get_entry(i as usize)))
                .map_or((JsValue::undefined(), None), |(_, v, d)| (v, d));
            (dict.map_or(0, |d| d.len()), existing, ed, ev)
        } else {
            let slot_count = self.gc.read(cell, arena_store::OBJ_SLOT_LEN_OFFSET) as usize;
            let existing = shapes.lookup_key(shape, key);
            let existing_desc = existing.map(|s| {
                let a = shapes.slot_attrs(shape, s);
                if a.is_accessor() {
                    let pair = self.tables.get_accessor(cell, s).unwrap_or_default();
                    PropertyDescriptor {
                        kind: PropertyKind::Accessor {
                            getter: pair.getter,
                            setter: pair.setter,
                        },
                        attrs: a.to_attributes(),
                    }
                } else {
                    PropertyDescriptor {
                        kind: PropertyKind::Data,
                        attrs: a.to_attributes(),
                    }
                }
            });
            let existing_val = existing
                .and_then(|s| arena_store::read_obj_slot(&self.gc, cell, s))
                .unwrap_or_else(JsValue::undefined);
            (slot_count, existing, existing_desc, existing_val)
        };
        if !force && existing_slot.is_none() && (frozen || !self.is_extensible(handle)) {
            return Err(EcmaError::TypeError(format!(
                "Cannot define property {}, object is not extensible",
                shapes.key_name(key)
            )));
        }
        if !force
            && let Some(prev) = existing_desc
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
                if !self.same_value(value, existing_val) {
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
            let old_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
                arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
            });
            if existing_slot.is_none() {
                self.check_budget(VALUE_BYTES)?;
            }
            let dict = self.tables.dict_props.entry(cell).or_default();
            let (idx, _) = dict.insert(key, stored_val, stored_desc);
            if self.gc.read(cell, arena_store::OBJ_INLINE_OFFSET) == 0 {
                self.sync_dict_cell_meta(cell);
            }
            let new_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
                arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
            });
            if new_cost >= old_cost {
                self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
            } else {
                self.shrink_accounting(old_cost - new_cost);
            }
            self.gc.barrier(cell);
            self.note_global_struct_change(cell);
            return Ok(idx as u32);
        }
        if existing_slot.is_none() && slot_count >= self.dict_threshold(handle) {
            self.check_budget(VALUE_BYTES)?;
            return Ok(self.insert_into_dict(handle, key, stored_val, stored_desc, shapes));
        }
        let attrs = SlotAttrs::from_descriptor(&desc);
        let step = match existing_slot {
            Some(slot) => shapes
                .try_reconfigure(shape, slot, attrs)
                .map(|s| (s, slot, false)),
            None => shapes.try_transition_key(shape, key, attrs),
        };
        let (new_shape, slot, _added) = match step {
            Ok(res) => res,
            Err(EcmaError::OutOfMemory) => {
                if existing_slot.is_none() {
                    self.grow_accounting(VALUE_BYTES)?;
                }
                return Ok(self.insert_into_dict(handle, key, stored_val, stored_desc, shapes));
            }
            Err(e) => return Err(e),
        };
        arena_store::write_obj_slot(&mut self.gc, &mut self.tables, cell, slot, stored_val)
            .map_err(|_| EcmaError::OutOfMemory)?;
        self.tables
            .put_accessor(&mut self.gc, cell, slot, desc_accessor_pair(&desc));
        self.gc.set_shape(cell, new_shape.0);
        self.gc.barrier(cell);
        self.note_global_struct_change(cell);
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
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return None;
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            let dict = self.tables.dict_props.get(&cell)?;
            let (val, desc) = dict.get(key)?;
            return Some((val, desc.unwrap_or_else(PropertyDescriptor::data_default)));
        }
        let shape = ShapeId(self.gc.shape(cell));
        let slot = shapes.lookup_key(shape, key)?;
        let val =
            arena_store::read_obj_slot(&self.gc, cell, slot).unwrap_or_else(JsValue::undefined);
        let a = shapes.slot_attrs(shape, slot);
        let desc = if a.is_accessor() {
            let pair = self.tables.get_accessor(cell, slot).unwrap_or_default();
            PropertyDescriptor {
                kind: PropertyKind::Accessor {
                    getter: pair.getter,
                    setter: pair.setter,
                },
                attrs: a.to_attributes(),
            }
        } else {
            PropertyDescriptor {
                kind: PropertyKind::Data,
                attrs: a.to_attributes(),
            }
        };
        Some((val, desc))
    }

    /// Returns `true` if `slot` on `handle` is enumerable (defaults to `true`).
    #[inline]
    pub fn is_enumerable_slot(&self, handle: Handle, slot: u32, shapes: &ShapeTable) -> bool {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return true;
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            self.tables
                .dict_props
                .get(&cell)
                .and_then(|d| d.get_entry(slot as usize))
                .and_then(|(_, _, desc)| desc)
                .is_none_or(|desc| desc.attrs.enumerable)
        } else {
            shapes
                .slot_attrs(ShapeId(self.gc.shape(cell)), slot)
                .enumerable()
        }
    }

    /// Returns the accessor pair of `key` on `handle`, if `key` is an own accessor.
    pub fn accessor_pair(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<AccessorPair> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return None;
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            let (_, desc) = self.tables.dict_props.get(&cell)?.get(key)?;
            return desc.as_ref().and_then(desc_accessor_pair);
        }
        let (slot, attrs) = shapes.find(ShapeId(self.gc.shape(cell)), key)?;
        attrs
            .is_accessor()
            .then(|| self.tables.get_accessor(cell, slot).unwrap_or_default())
    }

    /// Replaces the getter/setter pair of an existing own accessor `key`.
    pub fn set_accessor_pair(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        pair: AccessorPair,
        shapes: &ShapeTable,
    ) -> bool {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return false;
        }
        let done = if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            match self.tables.dict_props.get_mut(&cell).and_then(|dict| {
                let i = dict.get_index(key)?;
                let d = dict.get_entry_mut(i)?.2.as_mut()?;
                if matches!(d.kind, PropertyKind::Accessor { .. }) {
                    d.kind = PropertyKind::Accessor {
                        getter: pair.getter,
                        setter: pair.setter,
                    };
                    dict.bump_version();
                    Some(())
                } else {
                    None
                }
            }) {
                Some(()) => true,
                None => false,
            }
        } else {
            match shapes.find(ShapeId(self.gc.shape(cell)), key) {
                Some((slot, attrs)) if attrs.is_accessor() => {
                    self.tables
                        .put_accessor(&mut self.gc, cell, slot, Some(pair));
                    true
                }
                _ => false,
            }
        };
        if done {
            self.gc.barrier(cell);
            self.note_global_struct_change(cell);
        }
        done
    }

    /// Returns `true` if new properties can be added to `handle`.
    pub fn is_extensible(&self, handle: Handle) -> bool {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return false;
        }
        let flags = self.gc.flags(cell);
        !flags.contains(CellFlags::FROZEN) && flags.contains(CellFlags::EXTENSIBLE)
    }

    /// Prevents new properties from being added to `handle`.
    pub fn prevent_extensions(&mut self, handle: Handle) {
        let cell = handle.index();
        if self.is_object_cell(cell) {
            arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::EXTENSIBLE, false);
            self.note_global_struct_change(cell);
        }
    }

    /// Removes an own configurable property `key` from an ordinary object.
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
        self.remove_property_key_inner(handle, key, shapes, false)
    }

    /// Removes an own property ignoring the `configurable` attribute.
    /// Used only by snapshot restoration.
    pub(crate) fn force_remove_property_key(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<bool> {
        self.remove_property_key_inner(handle, key, shapes, true)
    }

    /// Collects all own properties (string, index, symbol, private) of an ordinary object cell.
    pub(crate) fn collect_own_properties(
        &self,
        handle: Handle,
        shapes: &ShapeTable,
    ) -> Vec<(PropertyKey, JsValue, PropertyDescriptor)> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Vec::new();
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            let Some(dict) = self.tables.dict_props.get(&cell) else {
                return Vec::new();
            };
            return dict
                .iter()
                .map(|(k, v, desc_opt)| {
                    (
                        k,
                        v,
                        desc_opt.unwrap_or_else(PropertyDescriptor::data_default),
                    )
                })
                .collect();
        }
        let shape = ShapeId(self.gc.shape(cell));
        shapes
            .keys(shape)
            .iter()
            .zip(shapes.attrs(shape))
            .enumerate()
            .map(|(idx, (k, a))| {
                let desc = if a.is_accessor() {
                    let pair = self
                        .tables
                        .get_accessor(cell, idx as u32)
                        .unwrap_or_default();
                    PropertyDescriptor {
                        kind: PropertyKind::Accessor {
                            getter: pair.getter,
                            setter: pair.setter,
                        },
                        attrs: a.to_attributes(),
                    }
                } else {
                    PropertyDescriptor {
                        kind: PropertyKind::Data,
                        attrs: a.to_attributes(),
                    }
                };
                let val = match desc.kind {
                    PropertyKind::Data => arena_store::read_obj_slot(&self.gc, cell, idx as u32)
                        .unwrap_or_else(JsValue::undefined),
                    PropertyKind::Accessor { .. } => JsValue::undefined(),
                };
                (*k, val, desc)
            })
            .collect()
    }

    fn remove_property_key_inner(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        shapes: &mut ShapeTable,
        force: bool,
    ) -> EcmaResult<bool> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Ok(true);
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            let Some(dict) = self.tables.dict_props.get(&cell) else {
                return Ok(true);
            };
            let Some((_, desc_opt)) = dict.get(key) else {
                return Ok(true);
            };
            if !force
                && let Some(desc) = desc_opt
                && !desc.attrs.configurable
            {
                return Ok(false);
            }
            let old_cost = self.tables.dict_props.get(&cell).map_or(0, |d| {
                arena_store::dict_side_cost(d.raw_len(), d.fast_slots.capacity())
            });
            if let Some(dict) = self.tables.dict_props.get_mut(&cell)
                && dict.remove(key).is_some()
            {
                let new_cost =
                    arena_store::dict_side_cost(dict.raw_len(), dict.fast_slots.capacity());
                if new_cost >= old_cost {
                    self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
                } else {
                    self.shrink_accounting(old_cost - new_cost);
                }
                self.note_global_struct_change(cell);
            }
            return Ok(true);
        }
        let shape = ShapeId(self.gc.shape(cell));
        let Some((target_slot, target_attrs)) = shapes.find(shape, key) else {
            return Ok(true);
        };
        if !force && !target_attrs.configurable() {
            return Ok(false);
        }
        let entries: Vec<(PropertyKey, SlotAttrs, JsValue, Option<AccessorPair>)> = shapes
            .keys(shape)
            .iter()
            .zip(shapes.attrs(shape))
            .enumerate()
            .filter(|(idx, _)| *idx as u32 != target_slot)
            .map(|(idx, (k, a))| {
                let val = arena_store::read_obj_slot(&self.gc, cell, idx as u32)
                    .unwrap_or_else(JsValue::undefined);
                let pair = a.is_accessor().then(|| {
                    self.tables
                        .get_accessor(cell, idx as u32)
                        .unwrap_or_default()
                });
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
        self.gc.set_shape(cell, new_shape.0);
        let inline_count = new_slots.len().min(INLINE_PROP_SLOTS);
        for (i, slot_val) in new_slots.iter().enumerate().take(inline_count) {
            self.gc.write_value(
                cell,
                arena_store::OBJ_INLINE_OFFSET + i as u32,
                slot_val.to_bits(),
            );
        }
        for i in inline_count..INLINE_PROP_SLOTS {
            self.gc.write_raw(
                cell,
                arena_store::OBJ_INLINE_OFFSET + i as u32,
                JsValue::undefined().to_bits(),
            );
        }
        if new_slots.len() > INLINE_PROP_SLOTS {
            let ov = &new_slots[INLINE_PROP_SLOTS..];
            let ov_cell =
                arena_store::alloc_slots_cell(&mut self.gc, &mut self.tables, ov.len() as u32, ov)
                    .map_err(|_| EcmaError::OutOfMemory)?;
            self.gc.set_storage(cell, ov_cell);
        } else {
            self.gc.set_storage(cell, 0);
        }
        self.gc.write_raw(
            cell,
            arena_store::OBJ_SLOT_LEN_OFFSET,
            new_slots.len() as u64,
        );
        if new_pairs.is_empty() {
            self.tables.accessors.remove(&cell);
        } else {
            arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::HAS_SPARSE_DATA, true);
            self.tables.accessors.insert(cell, Box::new(new_pairs));
        }
        self.gc.barrier(cell);
        self.note_global_struct_change(cell);
        Ok(true)
    }

    /// Freezes an ordinary object (`Object.freeze`).
    pub fn freeze_object(&mut self, handle: Handle, shapes: &mut ShapeTable) -> EcmaResult<()> {
        self.seal_or_freeze(handle, shapes, true)
    }

    /// Seals an ordinary object (`Object.seal`).
    pub fn seal_object(&mut self, handle: Handle, shapes: &mut ShapeTable) -> EcmaResult<()> {
        self.seal_or_freeze(handle, shapes, false)
    }

    fn seal_or_freeze(
        &mut self,
        handle: Handle,
        shapes: &mut ShapeTable,
        freeze: bool,
    ) -> EcmaResult<()> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Ok(());
        }
        let shape = (!self.gc.flags(cell).contains(CellFlags::DICT_MODE))
            .then(|| ShapeId(self.gc.shape(cell)));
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
        if freeze {
            arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::FROZEN, true);
        }
        arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::EXTENSIBLE, false);
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            if let Some(dict) = self.tables.dict_props.get_mut(&cell) {
                for (k, desc_opt) in dict.iter_mut_desc() {
                    if k.is_private() {
                        continue;
                    }
                    let entry = desc_opt.get_or_insert_with(PropertyDescriptor::data_default);
                    entry.attrs.configurable = false;
                    if freeze && matches!(entry.kind, PropertyKind::Data) {
                        entry.attrs.writable = false;
                    }
                }
                dict.bump_version();
            }
        } else if let Some(s) = new_shape {
            self.gc.set_shape(cell, s.0);
        }
        self.note_global_struct_change(cell);
        Ok(())
    }

    /// Attaches opaque Rust [`HostData`] to an ordinary object or function.
    pub fn set_host_data(&mut self, handle: Handle, data: Box<dyn HostData>) -> EcmaResult<()> {
        let cell = handle.index();
        if !self.supports_host_data(cell) {
            return Err(EcmaError::TypeError(
                "Cannot attach host data to non-object".into(),
            ));
        }
        self.tables.host_data.insert(cell, data);
        arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::HAS_HOST_DATA, true);
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            self.sync_dict_cell_meta(cell);
        }
        self.gc.barrier(cell);
        Ok(())
    }

    /// Attaches a [`HostCollection`] to an ordinary object while keeping it in
    /// normal shape mode so non-overridden own and prototype inline caches stay fast.
    pub fn set_host_collection(
        &mut self,
        handle: Handle,
        coll: std::rc::Rc<dyn HostCollection>,
    ) -> EcmaResult<()> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Err(EcmaError::TypeError(
                "Cannot attach host collection to non-object".into(),
            ));
        }
        let override_builtins = coll.override_builtins() && coll.supports_named();
        self.tables.host_collections.insert(cell, coll);
        arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::HAS_HOST_DATA, true);
        arena_store::set_cell_flag(
            &mut self.gc,
            cell,
            arena_store::OBJ_FLAG_HOST_COLLECTION,
            true,
        );
        arena_store::set_cell_flag(
            &mut self.gc,
            cell,
            arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE,
            override_builtins,
        );
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            self.sync_dict_cell_meta(cell);
        }
        self.gc.barrier(cell);
        Ok(())
    }

    /// Direct table lookup by raw cell index for JIT callers that already verified
    /// `HeapKind::Object` and `OBJ_FLAG_HOST_COLLECTION_OVERRIDE` in the cell header.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn host_collection_by_cell(&self, cell: u32) -> Option<&dyn HostCollection> {
        self.tables
            .host_collections
            .get(&cell)
            .map(std::convert::AsRef::as_ref)
    }

    /// Returns a borrowed reference to the [`HostCollection`] attached to `handle`.
    #[inline]
    pub(crate) fn host_collection_ref(&self, handle: Handle) -> Option<&dyn HostCollection> {
        if !self.is_host_collection(handle) {
            return None;
        }
        self.tables
            .host_collections
            .get(&handle.index())
            .map(|rc| rc.as_ref())
    }

    /// Returns a cloned [`Rc`](std::rc::Rc) handle to the [`HostCollection`] attached to `handle`.
    #[inline]
    pub fn host_collection_rc(&self, handle: Handle) -> Option<std::rc::Rc<dyn HostCollection>> {
        if !self.is_host_collection(handle) {
            return None;
        }
        self.tables.host_collections.get(&handle.index()).cloned()
    }

    /// Returns `true` if `handle` is an ordinary object with an attached [`HostCollection`].
    /// Checks the dedicated `OBJ_FLAG_HOST_COLLECTION` bit with no hash lookup.
    #[inline]
    pub fn is_host_collection(&self, handle: Handle) -> bool {
        let cell = handle.index();
        self.is_object_cell(cell)
            && self
                .gc
                .flags(cell)
                .contains(arena_store::OBJ_FLAG_HOST_COLLECTION)
    }

    /// Returns `true` if `handle` is a [`HostCollection`] with `[LegacyOverrideBuiltIns]`.
    #[inline]
    pub fn is_host_collection_override(&self, handle: Handle) -> bool {
        let cell = handle.index();
        self.is_object_cell(cell)
            && self
                .gc
                .flags(cell)
                .contains(arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE)
    }

    /// Returns a typed reference to the object's or function's attached [`HostData`].
    pub fn host_data<T: HostData>(&self, handle: Handle) -> Option<&T> {
        let cell = handle.index();
        if !self.supports_host_data(cell) {
            return None;
        }
        if let Some(hd) = self.tables.host_data.get(&cell) {
            return hd.as_any().downcast_ref::<T>();
        }
        self.tables
            .host_collections
            .get(&cell)?
            .as_any()
            .downcast_ref::<T>()
    }

    /// Returns a typed mutable reference to the object's or function's attached [`HostData`].
    pub fn host_data_mut<T: HostData>(&mut self, handle: Handle) -> Option<&mut T> {
        let cell = handle.index();
        if !self.supports_host_data(cell) {
            return None;
        }
        self.gc.barrier(cell);
        self.tables
            .host_data
            .get_mut(&cell)?
            .as_any_mut()
            .downcast_mut::<T>()
    }

    /// Removes and returns the object's or function's attached [`HostData`], if any.
    /// Does not remove or clear any attached [`HostCollection`].
    pub fn take_host_data(&mut self, handle: Handle) -> Option<Box<dyn HostData>> {
        let cell = handle.index();
        if !self.supports_host_data(cell) {
            return None;
        }
        let removed = self.tables.host_data.remove(&cell);
        if !self.tables.host_collections.contains_key(&cell) {
            arena_store::set_cell_flag(&mut self.gc, cell, CellFlags::HAS_HOST_DATA, false);
            if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
                self.sync_dict_cell_meta(cell);
            }
        }
        removed
    }

    /// Adds or replaces a private member on an ordinary object.
    fn put_private(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        attrs: SlotAttrs,
        pair: AccessorPair,
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return Err(EcmaError::TypeError(format!(
                "Cannot initialize private member '{}' on non-object",
                crate::bytecode::display_private_name(&shapes.key_name(key))
            )));
        }
        let stored_val = if attrs.is_accessor() {
            match (pair.getter, pair.setter) {
                (Some(g), None) => g,
                (None, Some(s)) => s,
                _ => JsValue::undefined(),
            }
        } else {
            value
        };
        let is_dict = self.gc.flags(cell).contains(CellFlags::DICT_MODE);
        let shape = ShapeId(self.gc.shape(cell));
        let (slot_count, existing) = if is_dict {
            let dict = self.tables.dict_props.get(&cell);
            (
                dict.map_or(0, |d| d.len()),
                dict.and_then(|d| d.get_index(key).map(|i| i as u32)),
            )
        } else {
            (
                self.gc.read(cell, arena_store::OBJ_SLOT_LEN_OFFSET) as usize,
                shapes.lookup_key(shape, key),
            )
        };
        if existing.is_some() && !attrs.is_accessor() {
            return Err(EcmaError::TypeError(format!(
                "Cannot initialize {} twice on the same object",
                crate::bytecode::display_private_name(&shapes.key_name(key))
            )));
        }
        let desc = private_dict_desc(attrs, pair);
        if is_dict {
            if existing.is_none() {
                self.grow_accounting(VALUE_BYTES)?;
            }
            self.tables
                .dict_props
                .entry(cell)
                .or_default()
                .insert(key, stored_val, Some(desc));
            if self.gc.read(cell, arena_store::OBJ_INLINE_OFFSET) == 0 {
                self.sync_dict_cell_meta(cell);
            }
            self.gc.barrier(cell);
            self.note_global_struct_change(cell);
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
        let (new_shape, slot, _added) = match step {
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
        arena_store::write_obj_slot(&mut self.gc, &mut self.tables, cell, slot, stored_val)
            .map_err(|_| EcmaError::OutOfMemory)?;
        self.tables.put_accessor(
            &mut self.gc,
            cell,
            slot,
            attrs.is_accessor().then_some(pair),
        );
        self.gc.set_shape(cell, new_shape.0);
        self.gc.barrier(cell);
        self.note_global_struct_change(cell);
        Ok(())
    }

    /// Moves the private members of an object to other names, given as `(from, to)` pairs.
    pub(crate) fn rename_private(
        &mut self,
        handle: Handle,
        renames: &[(PropertyKey, PropertyKey)],
        shapes: &mut ShapeTable,
    ) -> EcmaResult<()> {
        let mut entries = Vec::with_capacity(renames.len());
        for &(from, to) in renames {
            if let Some(entry) = self.get_private(handle, from, shapes) {
                entries.push((to, entry));
            }
            self.force_remove_property_key(handle, from, shapes)?;
        }
        for (key, entry) in entries {
            let (value, attrs, pair) = match entry {
                PrivateEntry::Field(v) => (v, SlotAttrs::PRIVATE_FIELD, AccessorPair::default()),
                PrivateEntry::Method(v) => (v, SlotAttrs::PRIVATE_METHOD, AccessorPair::default()),
                PrivateEntry::Accessor { get, set } => (
                    JsValue::undefined(),
                    SlotAttrs::PRIVATE_ACCESSOR,
                    AccessorPair {
                        getter: get,
                        setter: set,
                    },
                ),
            };
            self.put_private(handle, key, value, attrs, pair, shapes)?;
        }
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
            Some(PrivateEntry::Accessor { get: None, set }) => set,
            Some(_) => {
                return Err(EcmaError::TypeError(format!(
                    "Cannot initialize {} twice on the same object",
                    crate::bytecode::display_private_name(&shapes.key_name(key))
                )));
            }
            None => None,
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
            Some(PrivateEntry::Accessor { get, set: None }) => get,
            Some(_) => {
                return Err(EcmaError::TypeError(format!(
                    "Cannot initialize {} twice on the same object",
                    crate::bytecode::display_private_name(&shapes.key_name(key))
                )));
            }
            None => None,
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
    #[inline]
    pub fn private_slot(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<(ShapeId, u32, SlotAttrs)> {
        let cell = handle.index();
        if !self.is_object_cell(cell) || self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            return None;
        }
        let shape = ShapeId(self.gc.shape(cell));
        let (slot, attrs) = shapes.find(shape, key)?;
        Some((shape, slot, attrs))
    }

    /// Reads a private member entry (`#name`) from an object.
    pub fn get_private(
        &self,
        handle: Handle,
        key: PropertyKey,
        shapes: &ShapeTable,
    ) -> Option<PrivateEntry> {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return None;
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            let (val, desc) = self.tables.dict_props.get(&cell)?.get(key)?;
            return Some(private_entry_from_dict(val, desc));
        }
        let (slot, attrs) = shapes.find(ShapeId(self.gc.shape(cell)), key)?;
        if attrs.is_accessor() {
            let pair = self.tables.get_accessor(cell, slot).unwrap_or_default();
            return Some(PrivateEntry::Accessor {
                get: pair.getter,
                set: pair.setter,
            });
        }
        let val =
            arena_store::read_obj_slot(&self.gc, cell, slot).unwrap_or_else(JsValue::undefined);
        if attrs.writable() {
            Some(PrivateEntry::Field(val))
        } else {
            Some(PrivateEntry::Method(val))
        }
    }

    /// Writes an existing private field slot (`#name`) on an object.
    pub fn set_private(
        &mut self,
        handle: Handle,
        key: PropertyKey,
        value: JsValue,
        shapes: &ShapeTable,
    ) -> bool {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return false;
        }
        if !self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            let shape = ShapeId(self.gc.shape(cell));
            return match shapes.find(shape, key) {
                Some((slot, attrs)) if attrs.is_writable_data() => {
                    self.set_object_slot_in_place(handle, slot, value)
                }
                _ => false,
            };
        }
        let wrote = match self.tables.dict_props.get_mut(&cell).and_then(|dict| {
            let i = dict.get_index(key)?;
            dict.get_entry_mut(i)
        }) {
            Some((_, v, desc))
                if matches!(
                    *desc,
                    Some(PropertyDescriptor {
                        kind: PropertyKind::Data,
                        attrs: PropertyAttributes { writable: true, .. },
                    })
                ) =>
            {
                *v = value;
                true
            }
            _ => false,
        };
        if wrote {
            self.gc.barrier(cell);
            self.note_global_value_change(cell);
        }
        wrote
    }

    /// Returns `true` if `handle` owns a private member named `key`.
    pub fn has_private(&self, handle: Handle, key: PropertyKey, shapes: &ShapeTable) -> bool {
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return false;
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            self.tables
                .dict_props
                .get(&cell)
                .is_some_and(|d| d.get_index(key).is_some())
        } else {
            shapes
                .lookup_key(ShapeId(self.gc.shape(cell)), key)
                .is_some()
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
        let cell = handle.index();
        if !self.is_object_cell(cell) {
            return None;
        }
        if self.gc.flags(cell).contains(CellFlags::DICT_MODE) {
            return self.tables.dict_props.get(&cell)?.get_value(key);
        }
        let slot = shapes.lookup_key(ShapeId(self.gc.shape(cell)), key)?;
        arena_store::read_obj_slot(&self.gc, cell, slot)
    }

    /// Returns the accessor pair stored at `(cell, slot)`, if any.
    #[inline]
    #[cfg(feature = "jit")]
    pub(crate) fn get_accessor(&self, cell: u32, slot: u32) -> Option<AccessorPair> {
        self.tables.get_accessor(cell, slot)
    }

    /// Returns the underlying arena for read-only inspection (e.g. retaining-path BFS).
    #[inline]
    pub(crate) fn arena(&self) -> &crate::gc::Arena {
        self.gc.arena()
    }

    /// Returns the side-table payloads for read-only inspection (e.g. retaining-path BFS).
    #[inline]
    pub(crate) fn side_tables(&self) -> &arena_store::SideTables {
        &self.tables
    }

    /// Returns `true` when raw cell offset `cell` is currently allocated.
    #[inline]
    pub(crate) fn is_cell_allocated(&self, cell: u32) -> bool {
        self.gc.is_allocated(cell)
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
        let empty_instance_protos = FxHashMap::default();
        let empty_async = FxHashMap::default();
        let empty_re = FxHashMap::default();
        let mut live_continuations = FxHashSet::default();
        let empty_natives = NativeGcTables {
            natives: &[],
            native_props: &empty_props,
            native_protos: &empty_protos,
            instance_protos: &empty_instance_protos,
            async_continuations: &empty_async,
            regexp_match_slots: &empty_re,
        };
        self.collect_garbage_with_proto_roots(
            roots,
            array_props,
            &empty_natives,
            &mut live_continuations,
            |_, _, _, _, _, _, _| {},
        )
    }

    /// Returns the per-evaluation template ID attached to a function cell, or `0` if none.
    #[inline]
    pub(crate) fn fn_eval_id(&self, handle: Handle) -> u64 {
        let cell = handle.index();
        if handle.kind() == HeapKind::Function
            && self.gc.is_allocated(cell)
            && self.gc.kind(cell) == HeapKind::Function as u8
        {
            fn_cell::eval_id(&self.gc, &self.tables, cell)
        } else {
            0
        }
    }

    /// Installs or clears the per-evaluation template ID on a function cell.
    #[inline]
    pub(crate) fn set_fn_eval_id(&mut self, handle: Handle, eval_id: u64) {
        let cell = handle.index();
        if handle.kind() == HeapKind::Function
            && self.gc.is_allocated(cell)
            && self.gc.kind(cell) == HeapKind::Function as u8
        {
            fn_cell::set_eval_id(&mut self.gc, &mut self.tables, cell, eval_id);
        }
    }

    /// Returns the owning realm of a function cell (`RealmId::ROOT` fast path).
    #[inline]
    pub(crate) fn fn_realm(&self, handle: Handle) -> crate::vm::RealmId {
        let cell = handle.index();
        if handle.kind() == HeapKind::Function
            && self.gc.is_allocated(cell)
            && self.gc.kind(cell) == HeapKind::Function as u8
        {
            if fn_cell::realm_slot_idx(&self.gc, cell) == 0 {
                return crate::vm::RealmId::ROOT;
            }
            return self
                .tables
                .fn_realms
                .get(&cell)
                .copied()
                .unwrap_or(crate::vm::RealmId::ROOT);
        }
        crate::vm::RealmId::ROOT
    }

    /// Installs the owning realm on a function cell.
    #[inline]
    pub(crate) fn set_fn_realm(&mut self, handle: Handle, realm: crate::vm::RealmId) {
        let cell = handle.index();
        if handle.kind() == HeapKind::Function
            && self.gc.is_allocated(cell)
            && self.gc.kind(cell) == HeapKind::Function as u8
        {
            if realm == crate::vm::RealmId::ROOT {
                fn_cell::set_realm_slot_idx(&mut self.gc, cell, 0);
                if !self.tables.fn_realms.is_empty() {
                    self.tables.fn_realms.remove(&cell);
                }
            } else {
                let slot_idx = realm.index().min(u32::from(u16::MAX)) as u16;
                fn_cell::set_realm_slot_idx(&mut self.gc, cell, slot_idx);
                self.tables.fn_realms.insert(cell, realm);
            }
        }
    }

    /// Synchronizes a `Proxy` cell's cached inline `target`/`handler` words from its side payload.
    #[inline]
    pub fn sync_proxy_cell(&mut self, handle: Handle) {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Proxy as u8 {
            return;
        }
        if let Some(px) = self.proxy(handle) {
            let (target, handler, revoked) = (px.target, px.handler, px.revoked);
            arena_store::sync_proxy_cell(&mut self.gc, cell, target, handler, revoked);
        }
    }

    /// Replaces a proxy's target value in place, preserving proxy object identity.
    #[inline]
    pub fn set_proxy_target(&mut self, handle: Handle, target: JsValue) {
        if let Some(px) = self.proxy_mut(handle) {
            px.target = target;
        }
        self.sync_proxy_cell(handle);
        if target.as_handle().is_some() {
            self.write_barrier(handle.index() as usize);
        }
    }

    /// Runs tracing mark-sweep collection with an arena-native post-mark hook that receives
    /// newly marked `(live_fn_protos, live_eval_ids, live_native_ids, live_fn_realms, weak, worklist, live_continuations)`
    /// before ephemeron convergence and weak-reference clearing.
    pub(crate) fn collect_garbage_with_proto_roots<F>(
        &mut self,
        roots: &[JsValue],
        array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
        native_tables: &NativeGcTables<'_>,
        live_continuations: &mut FxHashSet<u64>,
        mut extra_roots_from_marked: F,
    ) -> (usize, Vec<(JsValue, JsValue)>)
    where
        F: FnMut(
            &[u32],
            &[u64],
            &[u32],
            &[crate::vm::RealmId],
            &crate::gc::WeakView<'_>,
            &mut Vec<Handle>,
            &FxHashSet<u64>,
        ),
    {
        let live_before = self.gc.live_bytes() as usize;
        let total_before = live_before.saturating_add(self.side_bytes);
        let (pending_finalizations, weak_reclaimed) = {
            let mut gc_host = host::HeapGcHost::new(
                &mut self.tables,
                roots,
                array_props,
                native_tables,
                live_continuations,
            )
            .with_extra_roots(&mut extra_roots_from_marked);
            self.gc.collect(&mut gc_host, Collection::Full);
            (gc_host.pending_finalizations, gc_host.weak_reclaimed_bytes)
        };
        {
            let mut sweep_host = arena_store::SweepHost(&mut self.tables);
            self.gc.finish_sweeping(&mut sweep_host);
        }
        if !self.ta_cells.is_empty() {
            self.ta_cells.retain(|&(_, cell)| {
                self.gc.is_allocated(cell) && self.gc.kind(cell) == HeapKind::TypedArray as u8
            });
        }
        if !self.global_cells.is_empty() {
            self.global_cells.retain(|&cell| {
                self.gc.is_allocated(cell) && self.gc.kind(cell) == HeapKind::Object as u8
            });
            #[cfg(feature = "jit")]
            self.refresh_root_global_dict_cache();
        }
        if !self.iter_watched_protos.is_empty() {
            self.iter_watched_protos.retain(|&cell| {
                self.gc.is_allocated(cell) && self.gc.flags(cell).contains(CellFlags::IS_PROTOTYPE)
            });
        }
        let freed_side = self.drain_freed_side_bytes();
        debug_assert!(
            weak_reclaimed <= self.side_bytes,
            "side_bytes underflow in full GC weak sweep: reclaimed={weak_reclaimed} > side_bytes={}",
            self.side_bytes
        );
        self.side_bytes = self.side_bytes.saturating_sub(weak_reclaimed);
        let live_after = self.gc.live_bytes() as usize;
        let reclaimed = live_before
            .saturating_sub(live_after)
            .saturating_add(weak_reclaimed)
            .saturating_add(freed_side);
        self.gc_runs = self.gc_runs.saturating_add(1);
        self.full_gc_runs = self.full_gc_runs.saturating_add(1);
        let ext_before = self.external_bytes;
        self.next_full_trigger = Self::trigger_after_full_gc(
            self.live_bytes().saturating_add(ext_before),
            reclaimed,
            total_before.saturating_add(ext_before),
            self.max_heap_bytes,
        );
        (reclaimed, pending_finalizations)
    }

    /// Runs a young-generation minor collection starting from `roots` and the sticky
    /// remembered set.
    ///
    /// Returns the number of heap bytes reclaimed.
    pub(crate) fn collect_minor_garbage(
        &mut self,
        roots: &[JsValue],
        array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
        instance_protos: &FxHashMap<Handle, Option<Handle>>,
        natives: &[crate::vm::NativeCallable],
        regexp_match_slots: &FxHashMap<u32, crate::vm::RegExpMatchMeta>,
    ) -> usize {
        if !self.can_minor_collect() {
            return 0;
        }
        let empty_props = FxHashMap::default();
        let empty_protos = FxHashMap::default();
        let empty_async = FxHashMap::default();
        let mut live_continuations = FxHashSet::default();
        let native_tables = NativeGcTables {
            natives,
            native_props: &empty_props,
            native_protos: &empty_protos,
            instance_protos,
            async_continuations: &empty_async,
            regexp_match_slots,
        };
        let live_before = self.gc.live_bytes() as usize;
        let weak_reclaimed = {
            let mut gc_host = host::HeapGcHost::new(
                &mut self.tables,
                roots,
                array_props,
                &native_tables,
                &mut live_continuations,
            );
            self.gc.collect(&mut gc_host, Collection::Minor);
            #[cfg(any(test, feature = "gc-verify-edges"))]
            self.gc.verify_minor_gc_edges(&mut gc_host);
            gc_host.weak_reclaimed_bytes
        };
        {
            let mut sweep_host = arena_store::SweepHost(&mut self.tables);
            self.gc.finish_sweeping(&mut sweep_host);
        }
        if !self.ta_cells.is_empty() {
            self.ta_cells.retain(|&(_, cell)| {
                self.gc.is_allocated(cell) && self.gc.kind(cell) == HeapKind::TypedArray as u8
            });
        }
        if !self.global_cells.is_empty() {
            self.global_cells.retain(|&cell| {
                self.gc.is_allocated(cell) && self.gc.kind(cell) == HeapKind::Object as u8
            });
            #[cfg(feature = "jit")]
            self.refresh_root_global_dict_cache();
        }
        if !self.iter_watched_protos.is_empty() {
            self.iter_watched_protos.retain(|&cell| {
                self.gc.is_allocated(cell) && self.gc.flags(cell).contains(CellFlags::IS_PROTOTYPE)
            });
        }
        let freed_side = self.drain_freed_side_bytes();
        debug_assert!(
            weak_reclaimed <= self.side_bytes,
            "side_bytes underflow in minor GC weak sweep: reclaimed={weak_reclaimed} > side_bytes={}",
            self.side_bytes
        );
        self.side_bytes = self.side_bytes.saturating_sub(weak_reclaimed);
        let live_after = self.gc.live_bytes() as usize;
        let reclaimed = live_before
            .saturating_sub(live_after)
            .saturating_add(weak_reclaimed)
            .saturating_add(freed_side);
        self.minor_gc_runs = self.minor_gc_runs.saturating_add(1);
        self.gc_runs = self.gc_runs.saturating_add(1);
        reclaimed
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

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
        let view = heap.obj(obj).expect("obj view");
        assert_eq!(view.slot_len(), 4);
        assert!(!view.has_overflow());

        for _ in 0..4096 {
            let _ = heap.alloc_object(None).expect("alloc filler");
        }
        let _ = heap.collect_garbage(&[JsValue::from_handle(obj)]);
        assert_eq!(heap.get_own_property(obj, "a", &shapes), Some(kept_inline));
        if let Some(h) = kept_inline.as_handle() {
            assert_eq!(heap.get_string(h).as_deref(), Some("inline-kept"));
        }

        // Fill remaining inline slots up to INLINE_PROP_SLOTS, then transition to overflow.
        for (idx, name) in ["e", "f", "g", "h"].iter().enumerate() {
            let _ = heap
                .set_property(obj, name, JsValue::from_int((5 + idx) as i32), &mut shapes)
                .expect("set inline prop");
        }
        let ov_first = INLINE_PROP_SLOTS as u32;
        let _ = heap
            .set_property(obj, "ov0", kept_overflow, &mut shapes)
            .expect("set ov0");
        let _ = heap
            .set_property(obj, "ov1", JsValue::from_int(10), &mut shapes)
            .expect("set ov1");
        let view = heap.obj(obj).expect("obj view");
        assert_eq!(view.slot_len(), ov_first + 2);
        assert!(view.has_overflow());

        let _ = heap.collect_garbage(&[JsValue::from_handle(obj)]);
        assert_eq!(heap.get_object_slot(obj, 0), Some(kept_inline));
        assert_eq!(heap.get_object_slot(obj, 3), Some(JsValue::from_int(4)));
        assert_eq!(heap.get_object_slot(obj, ov_first), Some(kept_overflow));
        assert_eq!(
            heap.get_object_slot(obj, ov_first + 1),
            Some(JsValue::from_int(10))
        );
        assert!(heap.set_object_slot_in_place(obj, 1, JsValue::from_int(22)));
        assert!(heap.set_object_slot_in_place(obj, ov_first + 1, JsValue::from_int(66)));
        assert_eq!(heap.get_object_slot(obj, 1), Some(JsValue::from_int(22)));
        assert_eq!(
            heap.get_object_slot(obj, ov_first + 1),
            Some(JsValue::from_int(66))
        );
    }

    #[test]
    fn minor_gc_promotes_survivors_and_preserves_old_to_young_refs() {
        let mut heap = Heap::new(1024 * 1024);
        let mut shapes = ShapeTable::default();

        let old_obj = heap.alloc_object(None).expect("alloc old_obj");
        let _ = heap.collect_garbage(&[JsValue::from_handle(old_obj)]);
        assert_eq!(
            heap.gc.state(old_obj.index()),
            Some(crate::gc::CellState::Old)
        );
        assert_eq!(heap.minor_gc_runs(), 0);

        let kept_young = heap.alloc_string("survivor").expect("alloc survivor");
        let _dead_young = heap.alloc_string("garbage").expect("alloc garbage");
        let _ = heap
            .set_property(old_obj, "child", kept_young, &mut shapes)
            .expect("link old -> young");
        assert_eq!(
            heap.gc.state(old_obj.index()),
            Some(crate::gc::CellState::Remembered)
        );

        let before = heap.live_bytes();
        let empty_re = FxHashMap::default();
        // Two strings stay far below the nursery budget: stress mode asks for the minor GC.
        heap.set_gc_stress(true);
        let empty_instance_protos = FxHashMap::default();
        let reclaimed = heap.collect_minor_garbage(
            &[JsValue::from_handle(old_obj)],
            &FxHashMap::default(),
            &empty_instance_protos,
            &[],
            &empty_re,
        );
        assert!(reclaimed > 0);
        assert!(heap.minor_gc_runs() > 0);
        assert!(heap.live_bytes() < before);
        assert_eq!(
            heap.gc.state(old_obj.index()),
            Some(crate::gc::CellState::Old)
        );
        let kept_h = kept_young.as_handle().expect("kept handle");
        assert_eq!(
            heap.gc.state(kept_h.index()),
            Some(crate::gc::CellState::Old)
        );
        assert_eq!(heap.get_string(kept_h).as_deref(), Some("survivor"));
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
        let (len_v, slice_len_v, s_v, sliced_v) = {
            let elems = realm
                .vm()
                .heap
                .array(arr_h)
                .ok_or_else(|| EcmaError::TypeError("expected array".into()))?;
            (elems[0], elems[1], elems[2], elems[3])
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
        assert!(realm.vm().heap.string_is_part(s_h));
        let s_parent_cell = realm.vm().heap.gc.read(s_h.index(), STR_WORD2_OFFSET) as u32;
        assert!(realm.vm().heap.string_is_part(sliced_h));
        let sliced_w2 = realm.vm().heap.gc.read(sliced_h.index(), STR_WORD2_OFFSET);
        assert_eq!(sliced_w2 as u32, s_parent_cell);
        assert_eq!((sliced_w2 >> 32) as u32, 100);
        assert_eq!(realm.vm().heap.string_byte_len(sliced_h), Some(1000));
        assert_eq!(realm.vm().heap.string_utf16_len(sliced_h), Some(1000));
        assert!(realm.vm().heap.string_is_ascii(sliced_h));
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
        let t = Heap::trigger_after_full_gc(MIB, MIB, 2 * MIB, 16 * MIB);
        assert_eq!(t, 4 * MIB);
    }

    #[test]
    fn initial_full_trigger_ignores_thrash_guard() {
        let t = Heap::initial_full_trigger(300 * 1024, 16 * MIB);
        assert_eq!(t, 4 * MIB);
    }

    #[test]
    fn full_trigger_progress_floor_advances_past_cap() {
        let live_after = 15 * MIB + 9 * MIB / 10;
        let t = Heap::trigger_after_full_gc(live_after, 0, live_after, 16 * MIB);
        assert_eq!(t, live_after + MIB);
    }

    #[test]
    fn minor_gc_remains_enabled_above_four_mib_arena_live() -> EcmaResult<()> {
        let mut heap = Heap::new(32 * MIB);
        let mut keep = Vec::new();
        // Allocate arena cells until arena live bytes exceed 4 MiB while staying below next_full_trigger.
        heap.set_max_heap_bytes(32 * MIB);
        while heap.gc.live_bytes() <= 4 * MIB as u64 {
            let h = heap.alloc_object(None)?;
            keep.push(JsValue::from_handle(h));
        }
        // Raise the full trigger above current live bytes (e.g. via a larger cap) without running a full GC.
        heap.set_max_heap_bytes(64 * MIB);
        assert!(heap.live_bytes() < heap.next_full_trigger());
        assert!(heap.gc.live_bytes() > 4 * MIB as u64);
        assert!(heap.nursery_full());
        assert!(heap.can_minor_collect());
        Ok(())
    }

    fn run_oom_fault_injection_no_replay(sync_jit: bool, jit_enabled: bool) {
        let mut realm = crate::Realm::with_config(crate::VmConfig {
            sync_jit,
            fuel: u64::MAX,
            ..crate::VmConfig::default()
        })
        .expect("realm init");
        realm.set_jit_enabled(jit_enabled);
        realm
            .eval(
                r#"
                var counter = 0;
                function bumpAndAlloc() {
                    counter++;
                    var a = [1, 2, 3, 4];
                    var o = { x: a, y: "v" + counter };
                    return o;
                }
                "#,
            )
            .expect("define");
        if jit_enabled {
            realm
                .eval("for (var i = 0; i < 500; i++) bumpAndAlloc();")
                .expect("warmup");
        }
        for n in 1..=200 {
            realm.eval("counter = 0;").expect("reset counter");
            realm.vm_mut().heap.set_fail_check_budget_after(Some(n));
            let res = realm.eval("bumpAndAlloc();");
            realm.vm_mut().heap.set_fail_check_budget_after(None);
            assert!(
                matches!(res, Ok(_) | Err(EcmaError::OutOfMemory)),
                "unexpected error at n={n}: {res:?}"
            );
            let c = realm
                .eval("counter;")
                .expect("read counter")
                .as_number()
                .expect("number");
            assert!(
                c <= 1.0,
                "side effect ran more than once at n={n} (jit={jit_enabled}): counter={c}"
            );
        }
    }

    #[test]
    fn oom_fault_injection_never_replays_no_jit() {
        run_oom_fault_injection_no_replay(false, false);
    }

    #[test]
    fn oom_fault_injection_never_replays_sync_jit() {
        run_oom_fault_injection_no_replay(true, true);
    }

    #[test]
    fn typed_array_reservation_roots_survive_gc_stress() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(crate::VmConfig {
            max_heap_bytes: 2 * MIB,
            fuel: u64::MAX,
            ..crate::VmConfig::default()
        })?;
        realm.vm_mut().heap.set_gc_stress(true);
        let res = realm.eval(
            r#"
            function check(ta, expected) {
              if (ta.length !== expected.length) throw new Error("len " + ta.length + " != " + expected.length);
              for (var i = 0; i < expected.length; i++) {
                if (ta[i] !== expected[i]) throw new Error("idx " + i + ": " + ta[i] + " != " + expected[i]);
              }
            }
            // 1. Array of fresh objects with valueOf
            var objs = [];
            var exp = [];
            for (var i = 0; i < 32; i++) {
              (function (v) {
                objs.push({ valueOf: function () { return v; } });
                exp.push(v);
              })(i * 3 + 1);
            }
            var fromObjs = new Int32Array(objs);
            check(fromObjs, exp);

            // 2. Iterator
            var iter = {
              [Symbol.iterator]: function () {
                var idx = 0;
                return {
                  next: function () {
                    if (idx < 24) {
                      var v = idx * 2 + 5;
                      idx++;
                      return { value: { valueOf: function () { return v; } }, done: false };
                    }
                    return { value: undefined, done: true };
                  }
                };
              }
            };
            var expIter = [];
            for (var j = 0; j < 24; j++) expIter.push(j * 2 + 5);
            var fromIter = new Int32Array(iter);
            check(fromIter, expIter);

            // 3. Another typed array
            var fromTa = new Int32Array(fromObjs);
            check(fromTa, exp);

            // 4. slice, map, subarray
            var sliced = fromTa.slice(4, 20);
            check(sliced, exp.slice(4, 20));

            var mapped = sliced.map(function (x) { return x + 10; });
            check(mapped, exp.slice(4, 20).map(function (x) { return x + 10; }));

            var sub = mapped.subarray(2, 10);
            check(sub, exp.slice(6, 14).map(function (x) { return x + 10; }));

            true;
            "#,
        )?;
        assert_eq!(res, JsValue::from_bool(true));
        Ok(())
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
        // Frees 1/32 of live: below the 1/16 bar. 31 * 3 = 93 MiB, capped at 64 MiB.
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
    fn full_trigger_thrash_guard_scales_with_live_bytes() {
        // 1 GiB limit, 60 MiB live, frees 1 MiB (< 1/16): 59 * 3 = 177 MiB, NOT 1 GiB.
        let t = Heap::trigger_after_full_gc(59 * MIB, MIB, 60 * MIB, 1024 * MIB);
        assert_eq!(t, 177 * MIB);
        // 1 GiB limit, 400 MiB live, frees 0: 1200 MiB clamps to 1 GiB.
        let t = Heap::trigger_after_full_gc(400 * MIB, 0, 400 * MIB, 1024 * MIB);
        assert_eq!(t, 1024 * MIB);
    }

    #[test]
    fn full_trigger_floor_capped_at_16_mib() {
        // 1 GiB / 16 = 64 MiB, capped to 16 MiB.
        assert_eq!(Heap::initial_full_trigger(0, 1024 * MIB), 16 * MIB);
        assert_eq!(Heap::initial_full_trigger(60 * MIB, 1024 * MIB), 120 * MIB);
        assert_eq!(Heap::trigger_after_full_gc(0, 0, 0, 1024 * MIB), 16 * MIB);
        assert_eq!(
            Heap::trigger_after_full_gc(1020 * MIB, 0, 1020 * MIB, 1024 * MIB),
            1020 * MIB + 16 * MIB
        );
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
    fn small_slice_of_large_string_copies_instead_of_pinning_parent() -> EcmaResult<()> {
        let mut heap = Heap::new(16 * 1024 * 1024);

        let large = heap.alloc(HeapObject::String(JsString::from_flat("x".repeat(4096))))?;
        let small_slice = heap.alloc_sliced_string(large, 10, 16)?;
        assert_eq!(
            str_kind(heap.gc.flags(small_slice.index())),
            STR_KIND_FLAT_ASCII
        );
        assert_eq!(heap.string_as_flat_str(small_slice), Some("xxxxxx"));
        assert!(heap.string_is_large_flat(large));

        let medium = heap.alloc(HeapObject::String(JsString::from_flat("a".repeat(64))))?;
        let medium_slice = heap.alloc_sliced_string(medium, 0, 32)?;
        assert!(heap.string_is_part(medium_slice));
        let medium_w2 = heap.gc.read(medium_slice.index(), STR_WORD2_OFFSET);
        assert_eq!(medium_w2 as u32, medium.index());
        assert_eq!((medium_w2 >> 32) as u32, 0);
        assert_eq!(heap.string_byte_len(medium_slice), Some(32));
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
        let mut entries = WeakMapTable::default();
        for pair in keys.windows(2) {
            if let [k, v] = pair {
                entries.insert(*k, JsValue::from_handle(*v));
            }
        }
        let wm = heap.alloc(HeapObject::WeakMap(JsWeakMap { entries }))?;

        // Rooting only the WeakMap and chain head must keep all 20,000 keys alive.
        let _ = heap.collect_garbage(&[JsValue::from_handle(wm), JsValue::from_handle(keys[0])]);
        for &k in &keys {
            assert!(heap.is_live(k));
        }
        if let Some(wm_obj) = heap.weak_map(wm) {
            assert_eq!(wm_obj.entries.len(), CHAIN_LEN - 1);
        } else {
            return Err(EcmaError::TypeError("expected WeakMap".to_string()));
        }

        // Unrooting the chain head must reclaim the entire chain and clear all entries.
        let _ = heap.collect_garbage(&[JsValue::from_handle(wm)]);
        if let Some(wm_obj) = heap.weak_map(wm) {
            assert!(wm_obj.entries.is_empty());
        } else {
            return Err(EcmaError::TypeError("expected WeakMap".to_string()));
        }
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
        let shape_of = |heap: &Heap, h: Handle| heap.obj(h).map_or(ShapeId::ROOT, ObjView::shape);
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
        let shape = heap.obj(obj).map_or(ShapeId::ROOT, ObjView::shape);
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
        assert!(heap.obj(obj).is_some_and(|o| !o.has_accessors()));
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

        let shape = heap.obj(obj).map_or(ShapeId::ROOT, ObjView::shape);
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
        assert!(heap.obj(obj).is_some_and(ObjView::is_dict));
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

    struct TestHostData(u32);

    impl HostData for TestHostData {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct TestHostCollection;

    impl HostData for TestHostCollection {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    impl HostCollection for TestHostCollection {
        fn length(&self, _vm: &mut crate::vm::Vm, _this: Handle) -> EcmaResult<u32> {
            Ok(0)
        }

        fn get_index(
            &self,
            _vm: &mut crate::vm::Vm,
            _this: Handle,
            _index: u32,
        ) -> EcmaResult<Option<JsValue>> {
            Ok(None)
        }
    }

    #[test]
    fn host_collection_and_iter_watched_are_independent() -> EcmaResult<()> {
        let mut heap = Heap::default();
        let obj = heap.alloc_object(None)?;
        assert!(!heap.is_host_collection(obj));
        assert!(!heap.is_iter_watched(obj));

        heap.set_host_collection(obj, std::rc::Rc::new(TestHostCollection))?;
        assert!(heap.is_host_collection(obj));
        assert!(!heap.is_iter_watched(obj));

        heap.mark_iter_watched(obj);
        assert!(heap.is_host_collection(obj));
        assert!(heap.is_iter_watched(obj));

        // Setting arbitrary HostData on a watched prototype never marks it a HostCollection.
        let proto = heap.alloc_object(None)?;
        heap.mark_iter_watched(proto);
        heap.set_host_data(proto, Box::new(TestHostData(7)))?;
        assert!(heap.is_iter_watched(proto));
        assert!(!heap.is_host_collection(proto));

        heap.set_iter_watched(obj, false);
        assert!(heap.is_host_collection(obj));
        assert!(!heap.is_iter_watched(obj));
        Ok(())
    }

    #[test]
    fn take_host_data_preserves_host_collection() -> EcmaResult<()> {
        let mut heap = Heap::default();
        let obj = heap.alloc_object(None)?;
        heap.set_host_collection(obj, std::rc::Rc::new(TestHostCollection))?;
        heap.set_host_data(obj, Box::new(TestHostData(42)))?;
        assert!(heap.is_host_collection(obj));
        assert_eq!(heap.host_data::<TestHostData>(obj).map(|d| d.0), Some(42));

        let taken = heap.take_host_data(obj);
        assert!(taken.is_some());
        assert!(heap.is_host_collection(obj));
        assert!(heap.host_collection_rc(obj).is_some());
        Ok(())
    }

    #[test]
    fn gc_collects_dead_iter_watched_protos() -> EcmaResult<()> {
        let mut heap = Heap::default();
        let dead = heap.alloc_object(None)?;
        let live = heap.alloc_object(None)?;
        heap.mark_iter_watched(dead);
        heap.mark_iter_watched(live);
        assert_eq!(heap.iter_watched_protos.len(), 2);

        let roots = [JsValue::from_handle(live)];
        heap.collect_garbage(&roots);

        assert_eq!(heap.iter_watched_protos.len(), 1);
        assert!(heap.is_iter_watched(live));
        assert!(!heap.is_iter_watched(dead));
        Ok(())
    }

    #[test]
    fn dict_fast_slots_probe_matches_index_across_mutations() {
        use crate::atom::Atom;

        fn probe_fast(dict: &DictProperties, key: PropertyKey) -> Option<usize> {
            let PropertyKey::String(atom) = key else {
                return None;
            };
            if atom.0 >= u32::MAX - 1 || dict.fast_slots.is_empty() {
                return None;
            }
            let target = atom.0 + 1;
            let mask = dict.fast_mask;
            let mut slot = target.wrapping_mul(0x9E37_79B1) & mask;
            for _ in 0..dict.fast_slots.len() {
                let entry = dict.fast_slots[slot as usize];
                if entry.atom_plus1 == target {
                    return Some(entry.entry_idx as usize);
                }
                if entry.atom_plus1 == 0 {
                    return None;
                }
                slot = slot.wrapping_add(1) & mask;
            }
            None
        }

        fn assert_invariants(dict: &DictProperties, universe: &[PropertyKey]) {
            let mut live_count = 0u32;
            let mut tomb_count = 0u32;
            for slot in &dict.fast_slots {
                if slot.atom_plus1 == FAST_SLOT_TOMBSTONE {
                    tomb_count += 1;
                } else if slot.atom_plus1 != 0 {
                    live_count += 1;
                }
            }
            assert_eq!(dict.fast_live, live_count, "fast_live drift");
            assert_eq!(dict.fast_tombstones, tomb_count, "fast_tombstones drift");
            assert_eq!(dict.live_len(), dict.index.len(), "entries/index len");
            if dict.is_empty() {
                assert!(dict.fast_slots.is_empty());
                assert_eq!(dict.fast_ptr, 0);
                assert_eq!(dict.fast_mask, 0);
            } else {
                assert_eq!(dict.fast_ptr, dict.fast_slots.as_ptr() as usize);
                assert_eq!(dict.fast_mask as usize, dict.fast_slots.len() - 1);
            }

            for &key in universe {
                let expected = dict.index.get(&key).copied().filter(|&idx| {
                    matches!(key, PropertyKey::String(a) if a.0 < u32::MAX - 1)
                        && dict
                            .get_entry(idx)
                            .and_then(|(_, _, d)| d)
                            .is_none_or(|d| matches!(d.kind, PropertyKind::Data))
                });
                let got = probe_fast(dict, key);
                assert_eq!(got, expected, "probe mismatch for {key:?}");
                if let Some(idx) = expected {
                    assert_eq!(dict.get_entry(idx).expect("live entry").0, key);
                }
            }
        }

        let mut dict = DictProperties {
            fast_ok: 1,
            ..Default::default()
        };
        let universe: Vec<PropertyKey> =
            (0..128u32).map(|i| PropertyKey::String(Atom(i))).collect();

        // Seed 64 entries so incremental updates stay inside a real table.
        for (i, &key) in universe.iter().take(64).enumerate() {
            dict.insert(key, JsValue::from_int(i as i32), None);
        }
        assert_invariants(&dict, &universe);

        // Data -> nonwritable leaves fast_slots completely untouched.
        let ptr_before = dict.fast_ptr;
        let tomb_before = dict.fast_tombstones;
        let ro_desc = PropertyDescriptor {
            kind: PropertyKind::Data,
            attrs: PropertyAttributes {
                writable: false,
                enumerable: true,
                configurable: true,
            },
        };
        dict.insert(universe[10], JsValue::from_int(999), Some(ro_desc));
        assert_eq!(dict.fast_ptr, ptr_before);
        assert_eq!(dict.fast_tombstones, tomb_before);
        assert_invariants(&dict, &universe);

        // Data -> accessor -> data reuses tombstone without rebuilding.
        let acc_desc = PropertyDescriptor {
            kind: PropertyKind::Accessor {
                getter: None,
                setter: None,
            },
            attrs: PropertyAttributes::default(),
        };
        let ptr_before = dict.fast_ptr;
        dict.insert(universe[11], JsValue::undefined(), Some(acc_desc));
        assert_eq!(dict.fast_ptr, ptr_before);
        assert_eq!(dict.fast_tombstones, tomb_before + 1);
        assert_invariants(&dict, &universe);
        dict.insert(universe[11], JsValue::from_int(111), None);
        assert_eq!(dict.fast_ptr, ptr_before);
        assert_eq!(dict.fast_tombstones, tomb_before);
        assert_invariants(&dict, &universe);

        // Deleting the last entry pops and tombstones without rebuilding.
        let last_key = dict.iter().last().expect("non-empty").0;
        let ptr_before = dict.fast_ptr;
        dict.remove(last_key);
        assert_eq!(dict.fast_ptr, ptr_before);
        assert_eq!(dict.fast_tombstones, tomb_before + 1);
        assert_invariants(&dict, &universe);

        // 5,000 deterministic pseudo-random operations.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };

        for step in 0..5_000u32 {
            let op = next_u32() % 10;
            let key = universe[(next_u32() as usize) % universe.len()];
            match op {
                // Insert or re-add data property.
                0..=2 => {
                    dict.insert(key, JsValue::from_int(step as i32), None);
                }
                // Delete random key (first, middle, or last).
                3..=4 if !dict.is_empty() => {
                    let live_keys: Vec<PropertyKey> = dict.iter().map(|(k, _, _)| k).collect();
                    let pick = match next_u32() % 3 {
                        0 => 0,
                        1 => live_keys.len() / 2,
                        _ => live_keys.len() - 1,
                    };
                    let target = live_keys[pick];
                    dict.remove(target);
                }
                // Data -> accessor (or update accessor).
                5..=6 => {
                    dict.insert(key, JsValue::undefined(), Some(acc_desc));
                }
                // Accessor -> data or non-writable data.
                7 => {
                    dict.insert(key, JsValue::from_int(step as i32), Some(ro_desc));
                }
                // Update existing key value/descriptor back to plain data.
                _ => {
                    dict.insert(key, JsValue::from_int(-(step as i32)), None);
                }
            }
            if step % 25 == 0 || step == 4_999 {
                assert_invariants(&dict, &universe);
            }
        }
    }
}
