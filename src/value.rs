//! NaN-boxed 64-bit ECMAScript value representation.
//!
//! Layout (zero `unsafe`):
//! - IEEE-754 `f64` values occupy their raw bit pattern; any `NaN` is canonicalized
//!   to positive quiet `NaN` (`0x7ff8_0000_0000_0000`).
//! - Tagged non-double values use negative quiet `NaN` prefixes (`0xfff8_0000_0000_0000`
//!   plus a 3-bit tag in bits 48..=50):
//!   - `TAG_INT` (1): 32-bit signed integer (`i32`) in bits 0..=31.
//!   - `TAG_BOOL` (2): boolean in bit 0.
//!   - `TAG_NULL` (3): `null`.
//!   - `TAG_UNDEFINED` (4): `undefined`.
//!   - `TAG_HANDLE` (5): 8-bit [`HeapKind`] in bits 32..=39 and `u32` slot index in bits 0..=31.
//!   - `TAG_EMPTY` (6): sparse array hole sentinel (never exposed directly to JS code).

/// Canonical positive quiet `NaN`.
const CANONICAL_NAN: u64 = 0x7ff8_0000_0000_0000;

/// Mask identifying negative quiet `NaN` tagged values.
const TAG_MASK: u64 = 0xfff8_0000_0000_0000;

/// Tag value for signed 32-bit integers.
const TAG_INT: u64 = 0xfff9_0000_0000_0000;

/// Tag value for booleans.
const TAG_BOOL: u64 = 0xfffa_0000_0000_0000;

/// Tag value for `null`.
const TAG_NULL: u64 = 0xfffb_0000_0000_0000;

/// Tag value for `undefined`.
const TAG_UNDEFINED: u64 = 0xfffc_0000_0000_0000;

/// Tag value for typed heap handles.
const TAG_HANDLE: u64 = 0xfffd_0000_0000_0000;

/// Tag value for sparse array hole sentinels.
const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000;

/// Kind tag embedded in a heap [`Handle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HeapKind {
    /// Interned or heap-allocated UTF-8 string.
    String = 0,
    /// Ordinary property-bearing object backed by a hidden class.
    Object = 1,
    /// Dense array object.
    Array = 2,
    /// ECMAScript closure (bytecode function + captured context).
    Function = 3,
    /// Native Rust or host-registered function.
    NativeFn = 4,
    /// ECMAScript `Promise`.
    Promise = 5,
    /// ECMAScript `Map`.
    Map = 6,
    /// ECMAScript `Set`.
    Set = 7,
    /// ECMAScript `Symbol`.
    Symbol = 8,
    /// ECMAScript `ArrayBuffer`.
    ArrayBuffer = 9,
    /// ECMAScript typed array view (`Uint8Array`, `Float32Array`).
    TypedArray = 10,
    /// ECMAScript `RegExp`.
    RegExp = 11,
    /// ECMAScript generator or async generator object.
    Generator = 12,
    /// ECMAScript `Proxy` object.
    Proxy = 13,
    /// ECMAScript `WeakMap` collection.
    WeakMap = 14,
    /// ECMAScript `WeakSet` collection.
    WeakSet = 15,
    /// ECMAScript `WeakRef` handle wrapper.
    WeakRef = 16,
    /// ECMAScript `FinalizationRegistry` cleanup registry.
    FinalizationRegistry = 17,
    /// ECMAScript `BigInt` primitive value stored on the heap.
    BigInt = 18,
    /// ECMAScript `DataView` over an `ArrayBuffer` or `SharedArrayBuffer`.
    DataView = 19,
    /// ECMAScript `SharedArrayBuffer`.
    SharedArrayBuffer = 20,
    /// ECMAScript `Iterator` helper object.
    Iterator = 21,
    /// Engine-internal context holding captured variables (never exposed to JS code).
    Context = 22,
}

impl HeapKind {
    /// Decodes an 8-bit tag into a [`HeapKind`].
    fn from_bits(bits: u64) -> Option<Self> {
        match bits & 0xff {
            0 => Some(Self::String),
            1 => Some(Self::Object),
            2 => Some(Self::Array),
            3 => Some(Self::Function),
            4 => Some(Self::NativeFn),
            5 => Some(Self::Promise),
            6 => Some(Self::Map),
            7 => Some(Self::Set),
            8 => Some(Self::Symbol),
            9 => Some(Self::ArrayBuffer),
            10 => Some(Self::TypedArray),
            11 => Some(Self::RegExp),
            12 => Some(Self::Generator),
            13 => Some(Self::Proxy),
            14 => Some(Self::WeakMap),
            15 => Some(Self::WeakSet),
            16 => Some(Self::WeakRef),
            17 => Some(Self::FinalizationRegistry),
            18 => Some(Self::BigInt),
            19 => Some(Self::DataView),
            20 => Some(Self::SharedArrayBuffer),
            21 => Some(Self::Iterator),
            22 => Some(Self::Context),
            _ => None,
        }
    }
}

/// Typed index referencing an object stored inside the engine heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Handle {
    kind: HeapKind,
    index: u32,
}

impl Handle {
    /// Creates a new handle from a kind tag and slot index.
    #[inline]
    pub const fn new(kind: HeapKind, index: u32) -> Self {
        Self { kind, index }
    }

    /// Returns the object kind encoded in this handle.
    #[inline]
    pub const fn kind(self) -> HeapKind {
        self.kind
    }

    /// Returns the heap slot index encoded in this handle.
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }
}

/// Compact 64-bit NaN-boxed ECMAScript value.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct JsValue(u64);

impl std::fmt::Debug for JsValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(n) = self.as_int() {
            write!(f, "Int({n})")
        } else if let Some(b) = self.as_bool() {
            write!(f, "Bool({b})")
        } else if self.is_null() {
            f.write_str("Null")
        } else if self.is_undefined() {
            f.write_str("Undefined")
        } else if self.is_empty() {
            f.write_str("Empty")
        } else if let Some(h) = self.as_handle() {
            write!(f, "Handle({:?}, {})", h.kind(), h.index())
        } else {
            write!(f, "Float({})", f64::from_bits(self.0))
        }
    }
}

impl Default for JsValue {
    #[inline]
    fn default() -> Self {
        Self::undefined()
    }
}

impl JsValue {
    /// Returns `undefined`.
    #[inline]
    pub const fn undefined() -> Self {
        Self(TAG_UNDEFINED)
    }

    /// Returns `null`.
    #[inline]
    pub const fn null() -> Self {
        Self(TAG_NULL)
    }

    /// Returns the internal sparse array hole sentinel.
    #[inline]
    pub const fn empty() -> Self {
        Self(TAG_EMPTY)
    }

    /// Converts an internal hole sentinel to `undefined`, leaving other values unchanged.
    #[inline]
    pub const fn or_undefined(self) -> Self {
        if self.0 == TAG_EMPTY {
            Self(TAG_UNDEFINED)
        } else {
            self
        }
    }

    /// Encodes a boolean value.
    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        Self(TAG_BOOL | (b as u64))
    }

    /// Encodes a signed 32-bit integer (`Smi`).
    #[inline]
    pub const fn from_int(n: i32) -> Self {
        Self(TAG_INT | (n as u32 as u64))
    }

    /// Encodes an IEEE-754 `f64`, canonicalizing any `NaN` bit pattern.
    #[inline]
    pub fn from_f64(n: f64) -> Self {
        if n.is_nan() {
            Self(CANONICAL_NAN)
        } else {
            Self(n.to_bits())
        }
    }

    /// Encodes a typed heap handle.
    #[inline]
    pub const fn from_handle(handle: Handle) -> Self {
        let kind = (handle.kind() as u64) << 32;
        Self(TAG_HANDLE | kind | (handle.index() as u64))
    }

    /// Returns the raw 64-bit representation.
    #[inline]
    pub const fn to_bits(self) -> u64 {
        self.0
    }

    /// Reconstructs a [`JsValue`] from its raw 64-bit NaN-boxed bit pattern.
    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Returns `true` if this value is tagged (not an `f64`).
    #[inline]
    const fn is_tagged(self) -> bool {
        (self.0 & TAG_MASK) == TAG_MASK
    }

    /// Returns `true` if this value is `undefined`.
    #[inline]
    pub const fn is_undefined(self) -> bool {
        self.0 == TAG_UNDEFINED
    }

    /// Returns `true` if this value is `null`.
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == TAG_NULL
    }

    /// Returns `true` if this value is an internal sparse array hole sentinel.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == TAG_EMPTY
    }

    /// Returns `true` if this value is `null`, `undefined`, or an empty slot sentinel.
    #[inline]
    pub const fn is_nullish(self) -> bool {
        self.0 == TAG_NULL || self.0 == TAG_UNDEFINED || self.0 == TAG_EMPTY
    }

    /// Extracts a boolean if this value holds one.
    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        if (self.0 & 0xffff_0000_0000_0000) == TAG_BOOL {
            Some((self.0 & 1) != 0)
        } else {
            None
        }
    }

    /// Extracts a signed 32-bit integer if this value is a `Smi`.
    #[inline]
    pub const fn as_int(self) -> Option<i32> {
        if (self.0 & 0xffff_0000_0000_0000) == TAG_INT {
            Some(self.0 as u32 as i32)
        } else {
            None
        }
    }

    /// Extracts an `f64` if this value is a double (not a `Smi` or other tag).
    #[inline]
    pub fn as_f64(self) -> Option<f64> {
        if self.is_tagged() {
            None
        } else {
            Some(f64::from_bits(self.0))
        }
    }

    /// Converts an `Int` or `Float` value into an `f64`.
    #[inline]
    pub fn as_number(self) -> Option<f64> {
        if let Some(i) = self.as_int() {
            Some(f64::from(i))
        } else {
            self.as_f64()
        }
    }

    /// Extracts a typed heap handle if this value holds one.
    #[inline]
    pub fn as_handle(self) -> Option<Handle> {
        if (self.0 & 0xffff_0000_0000_0000) == TAG_HANDLE {
            let kind = HeapKind::from_bits(self.0 >> 32)?;
            let index = self.0 as u32;
            Some(Handle::new(kind, index))
        } else {
            None
        }
    }

    /// Returns `true` if this value is a number (`Smi` or `f64`).
    #[inline]
    pub const fn is_number(self) -> bool {
        !self.is_tagged() || (self.0 & 0xffff_0000_0000_0000) == TAG_INT
    }

    /// Returns `true` if this value is a heap string handle.
    #[inline]
    pub fn is_string(self) -> bool {
        matches!(self.as_handle(), Some(h) if h.kind() == HeapKind::String)
    }

    /// Evaluates JavaScript truthiness for non-string primitives and handles.
    ///
    /// Note: empty strings are falsy; callers with access to the heap should check
    /// string length when [`JsValue::is_string`] is `true`.
    #[inline]
    pub fn is_truthy_without_heap(self) -> bool {
        if let Some(b) = self.as_bool() {
            b
        } else if let Some(i) = self.as_int() {
            i != 0
        } else if let Some(f) = self.as_f64() {
            f != 0.0 && !f.is_nan()
        } else {
            !self.is_nullish()
        }
    }

    /// Checks ECMAScript strict equality (`===`) for non-string values.
    #[inline]
    pub fn strict_eq_non_string(self, other: Self) -> bool {
        if self.is_number() && other.is_number() {
            match (self.as_number(), other.as_number()) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            }
        } else {
            self.0 == other.0
        }
    }
}
