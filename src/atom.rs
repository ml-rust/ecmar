//! Interned property names (atoms) and the compact [`PropertyKey`] type.
//!
//! Every non-index property name is interned once per realm into a `u32` [`Atom`].
//! Shapes, dictionaries, inline caches and bytecode name operands compare keys as
//! integers, so a property lookup never hashes or compares string bytes.
//!
//! Key kinds:
//! - Canonical array-index strings (`"0"` .. `"4294967294"`) become [`PropertyKey::Index`].
//!   They are never interned.
//! - Symbol keys use the engine's encoded symbol string (`SYMBOL_KEY_PREFIX` + id).
//!   Symbol identity is the numeric id, not a heap handle, so a symbol key holds no
//!   GC reference and needs no tracing.
//! - Private names (`#x`) use the compiler's mangled name under [`PropertyKey::Private`].
//!   A private key never equals a string key with the same text.
//!
//! Atoms live as long as the realm. The table has no atom GC.

use std::borrow::Cow;
use std::sync::Arc;

use crate::fxhash::FxHashMap;
use crate::vm::SYMBOL_KEY_PREFIX;

/// Interned property name identifier, unique per [`AtomTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Atom(pub u32);

/// Largest canonical array index (`2^32 - 2`).
pub const MAX_ARRAY_INDEX: u32 = u32::MAX - 1;

/// Compact property key: 8 bytes, `Copy`, compared as integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PropertyKey {
    /// String-named property.
    String(Atom),
    /// Symbol-keyed property. The atom names the encoded symbol key string.
    Symbol(Atom),
    /// Private name (`#x`). The atom names the compiler's mangled private name.
    Private(Atom),
    /// Canonical array-index key. Never interned.
    Index(u32),
}

const _: () = assert!(std::mem::size_of::<PropertyKey>() == 8);

impl PropertyKey {
    /// Returns `true` for private-name keys.
    #[inline]
    pub const fn is_private(self) -> bool {
        matches!(self, Self::Private(_))
    }

    /// Returns `true` for symbol keys.
    #[inline]
    pub const fn is_symbol(self) -> bool {
        matches!(self, Self::Symbol(_))
    }

    /// Returns `true` for canonical array-index keys.
    #[inline]
    pub const fn is_index(self) -> bool {
        matches!(self, Self::Index(_))
    }

    /// Converts a string key with the same text into a private key.
    ///
    /// Returns `None` for index, symbol and private keys.
    #[inline]
    pub const fn to_private(self) -> Option<Self> {
        match self {
            Self::String(a) => Some(Self::Private(a)),
            Self::Symbol(_) | Self::Private(_) | Self::Index(_) => None,
        }
    }
}

/// Parses a canonical array-index string (`"0"` or no leading zero, value `<= 2^32 - 2`).
#[inline]
pub fn parse_array_index(s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    let (&first, rest) = bytes.split_first()?;
    if !first.is_ascii_digit() || bytes.len() > 10 {
        return None;
    }
    if first == b'0' {
        return rest.is_empty().then_some(0);
    }
    let mut n: u64 = u64::from(first - b'0');
    for &b in rest {
        if !b.is_ascii_digit() {
            return None;
        }
        n = n * 10 + u64::from(b - b'0');
    }
    if n > u64::from(MAX_ARRAY_INDEX) {
        return None;
    }
    u32::try_from(n).ok()
}

/// Fast non-zero 32-bit FNV-1a hash of raw string bytes (`0` is remapped to `1`).
///
/// For ASCII inputs, [`hash_utf16_units`] produces the exact same value.
#[inline]
pub fn hash_str_bytes(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 { 1 } else { h }
}

/// Fast non-zero 32-bit FNV-1a hash of UTF-16 code units (`0` is remapped to `1`).
///
/// For ASCII inputs (`u < 0x80`), this matches [`hash_str_bytes`] identically.
#[inline]
pub fn hash_utf16_units(units: &[u16]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &u in units {
        h ^= u32::from(u);
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 { 1 } else { h }
}

/// Per-realm intern table mapping property names to [`Atom`]s.
#[derive(Debug, Clone, Default)]
pub struct AtomTable {
    names: Vec<Arc<str>>,
    hashes: Vec<u32>,
    index: FxHashMap<Arc<str>, Atom>,
}

impl AtomTable {
    /// Creates an empty atom table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of interned atoms.
    #[inline]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    /// Returns `true` when no atom is interned.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Interns `s` and returns its atom.
    pub fn intern(&mut self, s: &str) -> Atom {
        if let Some(&a) = self.index.get(s) {
            return a;
        }
        let atom = Atom(self.names.len() as u32);
        let text: Arc<str> = Arc::from(s);
        self.names.push(Arc::clone(&text));
        self.hashes.push(hash_str_bytes(s.as_bytes()));
        self.index.insert(text, atom);
        atom
    }

    /// Returns the cached non-zero hash of `atom`, or `0` for an unknown atom.
    #[inline]
    pub fn hash(&self, atom: Atom) -> u32 {
        self.hashes.get(atom.0 as usize).copied().unwrap_or(0)
    }

    /// Returns the atom for `s` without interning.
    #[inline]
    pub fn lookup(&self, s: &str) -> Option<Atom> {
        self.index.get(s).copied()
    }

    /// Returns the text of `atom`, or `""` for an unknown atom.
    #[inline]
    pub fn str(&self, atom: Atom) -> &str {
        self.names.get(atom.0 as usize).map_or("", |s| &**s)
    }

    /// Returns the shared text of `atom`.
    #[inline]
    pub fn arc_str(&self, atom: Atom) -> Option<Arc<str>> {
        self.names.get(atom.0 as usize).map(Arc::clone)
    }

    /// Classifies and interns a string-encoded property key.
    #[inline]
    pub fn key(&mut self, s: &str) -> PropertyKey {
        if let Some(i) = parse_array_index(s) {
            return PropertyKey::Index(i);
        }
        let atom = self.intern(s);
        if s.starts_with(SYMBOL_KEY_PREFIX) {
            PropertyKey::Symbol(atom)
        } else {
            PropertyKey::String(atom)
        }
    }

    /// Classifies a string-encoded property key without interning.
    ///
    /// Returns `None` when the name was never interned, so no object can own it.
    #[inline]
    pub fn lookup_key(&self, s: &str) -> Option<PropertyKey> {
        if let Some(i) = parse_array_index(s) {
            return Some(PropertyKey::Index(i));
        }
        let atom = self.lookup(s)?;
        if s.starts_with(SYMBOL_KEY_PREFIX) {
            Some(PropertyKey::Symbol(atom))
        } else {
            Some(PropertyKey::String(atom))
        }
    }

    /// Interns a mangled private name and returns its private key.
    #[inline]
    pub fn private_key(&mut self, name: &str) -> PropertyKey {
        PropertyKey::Private(self.intern(name))
    }

    /// Returns the private key for a mangled private name without interning.
    #[inline]
    pub fn lookup_private_key(&self, name: &str) -> Option<PropertyKey> {
        self.lookup(name).map(PropertyKey::Private)
    }

    /// Returns the string-encoded form of `key`.
    ///
    /// Symbol keys return the encoded symbol string. Private keys return the mangled name.
    #[inline]
    pub fn name(&self, key: PropertyKey) -> Cow<'_, str> {
        match key {
            PropertyKey::String(a) | PropertyKey::Symbol(a) | PropertyKey::Private(a) => {
                Cow::Borrowed(self.str(a))
            }
            PropertyKey::Index(i) => Cow::Owned(i.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interning_is_stable_and_deduplicated() {
        let mut t = AtomTable::new();
        let a = t.intern("x");
        let b = t.intern("y");
        assert_ne!(a, b);
        assert_eq!(t.intern("x"), a);
        assert_eq!(t.lookup("y"), Some(b));
        assert_eq!(t.lookup("z"), None);
        assert_eq!(t.str(a), "x");
        assert_eq!(t.len(), 2);
    }

    #[test]
    fn key_classification() {
        let mut t = AtomTable::new();
        assert_eq!(t.key("0"), PropertyKey::Index(0));
        assert_eq!(t.key("42"), PropertyKey::Index(42));
        assert_eq!(t.key("4294967294"), PropertyKey::Index(MAX_ARRAY_INDEX));
        // Index keys never intern.
        assert!(t.is_empty());
        assert!(matches!(t.key("4294967295"), PropertyKey::String(_)));
        assert!(matches!(t.key("01"), PropertyKey::String(_)));
        assert!(matches!(t.key("-1"), PropertyKey::String(_)));
        assert!(matches!(t.key(""), PropertyKey::String(_)));
        assert!(matches!(t.key("1.5"), PropertyKey::String(_)));
        let sym = format!("{SYMBOL_KEY_PREFIX}7");
        let k = t.key(&sym);
        assert!(k.is_symbol());
        assert_eq!(t.name(k), sym.as_str());
        assert_eq!(t.lookup_key(&sym), Some(k));
        assert_eq!(t.name(PropertyKey::Index(9)), "9");
        assert_eq!(t.lookup_key("never-seen"), None);
        assert_eq!(t.lookup_key("12"), Some(PropertyKey::Index(12)));
    }

    #[test]
    fn private_keys_do_not_alias_string_keys() {
        let mut t = AtomTable::new();
        let s = t.key("#x\x00001");
        let p = t.private_key("#x\x00001");
        assert_ne!(s, p);
        assert!(p.is_private());
        assert_eq!(s.to_private(), Some(p));
        assert_eq!(t.lookup_private_key("#x\x00001"), Some(p));
        assert_eq!(t.name(p), "#x\x00001");
        assert_eq!(PropertyKey::Index(1).to_private(), None);
    }

    #[test]
    fn array_index_parser() {
        assert_eq!(parse_array_index("0"), Some(0));
        assert_eq!(parse_array_index("10"), Some(10));
        assert_eq!(parse_array_index("00"), None);
        assert_eq!(parse_array_index("+1"), None);
        assert_eq!(parse_array_index("99999999999"), None);
        assert_eq!(parse_array_index("1e3"), None);
    }

    #[test]
    fn string_hash_matches_ascii_utf16_and_is_cached_on_atoms() {
        let mut t = AtomTable::new();
        let a = t.intern("hello");
        let h_bytes = hash_str_bytes(b"hello");
        let h_u16 = hash_utf16_units(&[
            b'h' as u16,
            b'e' as u16,
            b'l' as u16,
            b'l' as u16,
            b'o' as u16,
        ]);
        assert_ne!(h_bytes, 0);
        assert_eq!(h_bytes, h_u16);
        assert_eq!(t.hash(a), h_bytes);
        assert_eq!(t.hash(Atom(999)), 0);
        assert_ne!(hash_str_bytes(b""), 0);
        assert_eq!(hash_str_bytes(b""), hash_utf16_units(&[]));
    }
}
