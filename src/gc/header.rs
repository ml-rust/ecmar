//! Two-word cell header encoding.
//!
//! Word 0 holds the shape id (bits 0..31), kind (32..39), GC cell state
//! (40..47), size class (48..55) and flags (56..63). Word 1 holds the proto
//! handle (bits 0..31) and the out-of-line storage handle (32..63).

/// Number of header words at the start of every cell.
pub const HEADER_WORDS: u32 = 2;

/// Bit offset of the shape id in header word 0.
pub const SHAPE_SHIFT: u32 = 0;
/// Bit offset of the kind byte in header word 0.
pub const KIND_SHIFT: u32 = 32;
/// Bit offset of the GC cell state byte in header word 0.
pub const STATE_SHIFT: u32 = 40;
/// Bit offset of the size class byte in header word 0.
pub const SIZE_CLASS_SHIFT: u32 = 48;
/// Bit offset of the flags byte in header word 0.
pub const FLAGS_SHIFT: u32 = 56;
/// Bit offset of the proto handle in header word 1.
pub const PROTO_SHIFT: u32 = 0;
/// Bit offset of the out-of-line storage handle in header word 1.
pub const STORAGE_SHIFT: u32 = 32;

impl crate::value::HeapKind {
    /// Returns `true` when returning a handle of this kind from a constructor overrides `this`.
    #[inline]
    pub const fn is_ctor_object_override(self) -> bool {
        use crate::value::HeapKind;
        match self {
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt | HeapKind::Context => false,
            HeapKind::Object
            | HeapKind::Array
            | HeapKind::Function
            | HeapKind::NativeFn
            | HeapKind::Promise
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::ArrayBuffer
            | HeapKind::TypedArray
            | HeapKind::RegExp
            | HeapKind::Generator
            | HeapKind::Proxy
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::DataView
            | HeapKind::SharedArrayBuffer
            | HeapKind::Iterator => true,
        }
    }
}

/// All [`crate::value::HeapKind`] variants, kept in sync with `is_ctor_object_override`.
const ALL_HEAP_KINDS: [crate::value::HeapKind; 23] = {
    use crate::value::HeapKind;
    [
        HeapKind::String,
        HeapKind::Object,
        HeapKind::Array,
        HeapKind::Function,
        HeapKind::NativeFn,
        HeapKind::Promise,
        HeapKind::Map,
        HeapKind::Set,
        HeapKind::Symbol,
        HeapKind::ArrayBuffer,
        HeapKind::TypedArray,
        HeapKind::RegExp,
        HeapKind::Generator,
        HeapKind::Proxy,
        HeapKind::WeakMap,
        HeapKind::WeakSet,
        HeapKind::WeakRef,
        HeapKind::FinalizationRegistry,
        HeapKind::BigInt,
        HeapKind::DataView,
        HeapKind::SharedArrayBuffer,
        HeapKind::Iterator,
        HeapKind::Context,
    ]
};

/// Bitmask of [`crate::value::HeapKind`] discriminants whose return value overrides `this`.
pub const CTOR_OBJECT_OVERRIDE_KIND_MASK: u64 = {
    let mut mask = 0u64;
    let mut i = 0;
    while i < ALL_HEAP_KINDS.len() {
        let kind = ALL_HEAP_KINDS[i];
        assert!((kind as u8) < 64);
        if kind.is_ctor_object_override() {
            mask |= 1u64 << (kind as u8);
        }
        i += 1;
    }
    mask
};

/// Byte offset of the state byte inside header word 0 (little-endian).
///
/// JIT code loads this byte for the write barrier test.
pub const STATE_BYTE_OFFSET: u32 = STATE_SHIFT / 8;

/// Size class byte of a cell in large space.
pub const LARGE_SIZE_CLASS: u8 = 0xff;

/// GC state of a cell (§5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CellState {
    /// The cell is unallocated. Zeroed arena memory reads as free.
    Free = 0,
    /// Allocated since the last GC and not yet marked.
    New = 1,
    /// Survived at least one GC (sticky mark).
    Old = 2,
    /// `Old`, and written with a handle since the last GC.
    Remembered = 3,
}

impl CellState {
    /// Decodes a state byte. Returns `None` for an unknown value.
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            0 => Some(Self::Free),
            1 => Some(Self::New),
            2 => Some(Self::Old),
            3 => Some(Self::Remembered),
            _ => None,
        }
    }

    /// Returns the state byte.
    pub const fn bits(self) -> u8 {
        self as u8
    }
}

/// Flag byte of header word 0.
///
/// Per-[`HeapKind`](crate::value::HeapKind) bit ownership:
/// - Bits 0..=2:
///   - `Object` / general: `EXTENSIBLE` (0), `FROZEN` (1), `IS_PROTOTYPE` (2; also gates
///     the fast-path check for the heap's `iter_watched_protos` table).
///   - `String`: `STR_KIND_MASK` (`0x07`) — `0` = `FLAT_ASCII`, `1` = `FLAT_UTF8`,
///     `2` = `FLAT_UTF16`, `3` = `ROPE`, `4` = `PART`, `5` = `LARGE_FLAT`.
/// - Bit 3 (`DICT_MODE`): dictionary property storage on `Object` (unused on `String`).
/// - Bit 4 (`HAS_HOST_DATA`): entry exists in `SideTables::host_data`
///   (and set alongside `HOST_COLLECTION` on `Object` host collections).
/// - Bit 5 (`HAS_ELEMENTS`): kind-specific fast flag —
///   `Object`: `OBJ_FLAG_HOST_COLLECTION_OVERRIDE`,
///   `Array`: `ARRAY_FLAG_INLINE`,
///   `Function`: `FN_FLAG_DIRECT`,
///   `TypedArray`: `TA_FLAG_WRITABLE`,
///   `String`: `STR_FLAG_ASCII`,
///   `BigInt`: `BIGINT_FLAG_LARGE`.
/// - Bit 6 (`HAS_SPARSE_DATA`): sparse side-map entries keyed by this cell
///   (triggers `GcHost::cell_freed` on sweep); repurposed on `String` as `STR_FLAG_LARGE`
///   (set only on `STR_KIND_LARGE_FLAT`).
/// - Bit 7 (`HOST_COLLECTION`): `Object` = `OBJ_FLAG_HOST_COLLECTION`;
///   `String` = `STR_FLAG_LONE_SURROGATE`. Never used for iteration watching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CellFlags(u8);

impl CellFlags {
    /// Wraps a raw flag byte.
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    /// No flags set.
    pub const NONE: Self = Self(0);
    /// New properties can be added (`Object`). Repurposed on `String` in `STR_KIND_MASK`.
    pub const EXTENSIBLE: Self = Self(1 << 0);
    /// The object is frozen (`Object`). Repurposed on `String` in `STR_KIND_MASK`.
    pub const FROZEN: Self = Self(1 << 1);
    /// The object is used as a prototype (`Object`). Repurposed on `String` in `STR_KIND_MASK`.
    pub const IS_PROTOTYPE: Self = Self(1 << 2);
    /// Properties live in a side-table dictionary (`Object`).
    pub const DICT_MODE: Self = Self(1 << 3);
    /// Host data exists in the side table for this cell.
    pub const HAS_HOST_DATA: Self = Self(1 << 4);
    /// Kind-specific fast flag (unused as generic elements bit):
    /// `OBJ_FLAG_HOST_COLLECTION_OVERRIDE`, `ARRAY_FLAG_INLINE`, `FN_FLAG_DIRECT`,
    /// `TA_FLAG_WRITABLE`, `STR_FLAG_ASCII`, `BIGINT_FLAG_LARGE`.
    pub const HAS_ELEMENTS: Self = Self(1 << 5);
    /// The heap layer holds sparse side-map entries keyed by this cell, or a
    /// `STR_KIND_LARGE_FLAT` backing buffer on `String` (`STR_FLAG_LARGE`).
    ///
    /// The sweeper reports such a cell to [`crate::gc::GcHost::cell_freed`].
    pub const HAS_SPARSE_DATA: Self = Self(1 << 6);
    /// Attached `HostCollection` on `Object`, or `STR_FLAG_LONE_SURROGATE` on `String`.
    pub const HOST_COLLECTION: Self = Self(1 << 7);

    /// Returns the raw flag byte.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if every bit of `other` is set in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Returns `self` with the bits of `other` set.
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `self` with the bits of `other` cleared.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Encodes header word 0.
pub const fn encode_word0(
    shape: u32,
    kind: u8,
    state: CellState,
    size_class: u8,
    flags: CellFlags,
) -> u64 {
    (shape as u64)
        | ((kind as u64) << KIND_SHIFT)
        | ((state as u64) << STATE_SHIFT)
        | ((size_class as u64) << SIZE_CLASS_SHIFT)
        | ((flags.0 as u64) << FLAGS_SHIFT)
}

/// Encodes header word 1.
pub const fn encode_word1(proto: u32, storage: u32) -> u64 {
    (proto as u64) | ((storage as u64) << STORAGE_SHIFT)
}

/// Returns the shape id field of header word 0.
pub const fn word0_shape(word0: u64) -> u32 {
    word0 as u32
}

/// Returns the kind field of header word 0.
pub const fn word0_kind(word0: u64) -> u8 {
    (word0 >> KIND_SHIFT) as u8
}

/// Returns the raw state byte of header word 0.
pub const fn word0_state_bits(word0: u64) -> u8 {
    (word0 >> STATE_SHIFT) as u8
}

/// Returns the size class field of header word 0.
pub const fn word0_size_class(word0: u64) -> u8 {
    (word0 >> SIZE_CLASS_SHIFT) as u8
}

/// Returns the flags field of header word 0.
pub const fn word0_flags(word0: u64) -> CellFlags {
    CellFlags((word0 >> FLAGS_SHIFT) as u8)
}

/// Returns `word0` with the shape field replaced.
pub const fn word0_with_shape(word0: u64, shape: u32) -> u64 {
    (word0 & !0xffff_ffff_u64) | (shape as u64)
}

/// Returns `word0` with the kind field replaced.
pub const fn word0_with_kind(word0: u64, kind: u8) -> u64 {
    (word0 & !(0xff_u64 << KIND_SHIFT)) | ((kind as u64) << KIND_SHIFT)
}

/// Returns `word0` with the state field replaced.
pub const fn word0_with_state(word0: u64, state: CellState) -> u64 {
    (word0 & !(0xff_u64 << STATE_SHIFT)) | ((state as u64) << STATE_SHIFT)
}

/// Returns `word0` with the flags field replaced.
pub const fn word0_with_flags(word0: u64, flags: CellFlags) -> u64 {
    (word0 & !(0xff_u64 << FLAGS_SHIFT)) | ((flags.0 as u64) << FLAGS_SHIFT)
}

/// Returns the proto handle field of header word 1.
pub const fn word1_proto(word1: u64) -> u32 {
    word1 as u32
}

/// Returns the storage handle field of header word 1.
pub const fn word1_storage(word1: u64) -> u32 {
    (word1 >> STORAGE_SHIFT) as u32
}

/// Returns `word1` with the proto field replaced.
pub const fn word1_with_proto(word1: u64, proto: u32) -> u64 {
    (word1 & !0xffff_ffff_u64) | (proto as u64)
}

/// Returns `word1` with the storage field replaced.
pub const fn word1_with_storage(word1: u64, storage: u32) -> u64 {
    (word1 & !(0xffff_ffff_u64 << STORAGE_SHIFT)) | ((storage as u64) << STORAGE_SHIFT)
}

/// Decoded two-word cell header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Header {
    /// Shape id, or a kind-specific tag for non-shaped cells.
    pub shape: u32,
    /// Cell kind byte. The heap layer assigns its meaning.
    pub kind: u8,
    /// GC cell state.
    pub state: CellState,
    /// Size class index, or [`LARGE_SIZE_CLASS`].
    pub size_class: u8,
    /// Object flags.
    pub flags: CellFlags,
    /// Proto handle (0 = null).
    pub proto: u32,
    /// Out-of-line storage handle (0 = none).
    pub storage: u32,
}

impl Header {
    /// Encodes both header words.
    pub const fn encode(&self) -> [u64; 2] {
        [
            encode_word0(
                self.shape,
                self.kind,
                self.state,
                self.size_class,
                self.flags,
            ),
            encode_word1(self.proto, self.storage),
        ]
    }

    /// Decodes both header words. Returns `None` for an unknown state byte.
    pub const fn decode(word0: u64, word1: u64) -> Option<Self> {
        let Some(state) = CellState::from_bits(word0_state_bits(word0)) else {
            return None;
        };
        Some(Self {
            shape: word0_shape(word0),
            kind: word0_kind(word0),
            state,
            size_class: word0_size_class(word0),
            flags: word0_flags(word0),
            proto: word1_proto(word1),
            storage: word1_storage(word1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Header {
        Header {
            shape: 0xdead_beef,
            kind: 0x7a,
            state: CellState::Remembered,
            size_class: 14,
            flags: CellFlags::EXTENSIBLE.with(CellFlags::HAS_ELEMENTS),
            proto: 0x1234_5678,
            storage: 0x8765_4321,
        }
    }

    #[test]
    fn header_round_trip() {
        let h = sample();
        let [w0, w1] = h.encode();
        assert_eq!(Header::decode(w0, w1), Some(h));
    }

    #[test]
    fn field_positions_match_layout() {
        let [w0, w1] = sample().encode();
        assert_eq!(w0 & 0xffff_ffff, 0xdead_beef);
        assert_eq!((w0 >> 32) & 0xff, 0x7a);
        assert_eq!((w0 >> 40) & 0xff, 3);
        assert_eq!((w0 >> 48) & 0xff, 14);
        assert_eq!((w0 >> 56) & 0xff, 0b10_0001);
        assert_eq!(w1 & 0xffff_ffff, 0x1234_5678);
        assert_eq!(w1 >> 32, 0x8765_4321);
        assert_eq!(STATE_BYTE_OFFSET, 5);
    }

    #[test]
    fn every_state_round_trips() {
        for state in [
            CellState::Free,
            CellState::New,
            CellState::Old,
            CellState::Remembered,
        ] {
            assert_eq!(CellState::from_bits(state.bits()), Some(state));
            let w0 = encode_word0(1, 2, state, 3, CellFlags::NONE);
            assert_eq!(word0_state_bits(w0), state.bits());
        }
        assert_eq!(CellState::from_bits(4), None);
        assert_eq!(Header::decode(0xff_u64 << STATE_SHIFT, 0), None);
    }

    #[test]
    fn field_setters_touch_only_their_field() {
        let [w0, w1] = sample().encode();
        let w0s = word0_with_shape(w0, 7);
        assert_eq!(word0_shape(w0s), 7);
        assert_eq!(w0s >> 32, w0 >> 32);
        let w0k = word0_with_kind(w0, 9);
        assert_eq!(word0_kind(w0k), 9);
        assert_eq!(w0k & !(0xff << KIND_SHIFT), w0 & !(0xff << KIND_SHIFT));
        let w0st = word0_with_state(w0, CellState::Old);
        assert_eq!(word0_state_bits(w0st), CellState::Old.bits());
        assert_eq!(w0st & !(0xff << STATE_SHIFT), w0 & !(0xff << STATE_SHIFT));
        let w0f = word0_with_flags(w0, CellFlags::FROZEN);
        assert_eq!(word0_flags(w0f), CellFlags::FROZEN);
        assert_eq!(w0f & !(0xff << FLAGS_SHIFT), w0 & !(0xff << FLAGS_SHIFT));
        let w1p = word1_with_proto(w1, 5);
        assert_eq!(word1_proto(w1p), 5);
        assert_eq!(word1_storage(w1p), 0x8765_4321);
        let w1s = word1_with_storage(w1, 6);
        assert_eq!(word1_storage(w1s), 6);
        assert_eq!(word1_proto(w1s), 0x1234_5678);
    }

    #[test]
    fn flag_helpers() {
        let f = CellFlags::NONE
            .with(CellFlags::FROZEN)
            .with(CellFlags::DICT_MODE);
        assert!(f.contains(CellFlags::FROZEN));
        assert!(f.contains(CellFlags::DICT_MODE));
        assert!(!f.contains(CellFlags::IS_PROTOTYPE));
        let g = f.without(CellFlags::FROZEN);
        assert!(!g.contains(CellFlags::FROZEN));
        assert_eq!(g.bits(), CellFlags::DICT_MODE.bits());
        assert_eq!(CellFlags::HAS_HOST_DATA.bits(), 16);
        assert_eq!(CellFlags::HOST_COLLECTION.bits(), 128);
    }
}
