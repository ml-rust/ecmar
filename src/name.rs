//! Contiguous UTF-8 arena interner for JavaScript identifiers, property names, and bindings.

const FX_K: u64 = 0x517cc1b727220a95;

const WELL_KNOWN: [&str; 12] = [
    "",
    "arguments",
    "eval",
    "constructor",
    "prototype",
    "__proto__",
    "default",
    "await",
    "yield",
    "async",
    "length",
    "this",
];

#[inline]
fn fxhash_bytes(mut bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0;
    while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
        hash = (hash.rotate_left(5) ^ u64::from_ne_bytes(*chunk)).wrapping_mul(FX_K);
        bytes = rest;
    }
    if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
        hash = (hash.rotate_left(5) ^ u64::from(u32::from_ne_bytes(*chunk))).wrapping_mul(FX_K);
        bytes = rest;
    }
    if let Some((chunk, rest)) = bytes.split_first_chunk::<2>() {
        hash = (hash.rotate_left(5) ^ u64::from(u16::from_ne_bytes(*chunk))).wrapping_mul(FX_K);
        bytes = rest;
    }
    if let Some(&byte) = bytes.first() {
        hash = (hash.rotate_left(5) ^ u64::from(byte)).wrapping_mul(FX_K);
    }
    hash
}

/// Compact handle into a [`NameTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct NameId(pub u32);

impl NameId {
    /// Pre-interned `""`.
    pub const EMPTY: Self = Self(0);
    /// Pre-interned `"arguments"`.
    pub const ARGUMENTS: Self = Self(1);
    /// Pre-interned `"eval"`.
    pub const EVAL: Self = Self(2);
    /// Pre-interned `"constructor"`.
    pub const CONSTRUCTOR: Self = Self(3);
    /// Pre-interned `"prototype"`.
    pub const PROTOTYPE: Self = Self(4);
    /// Pre-interned `"__proto__"`.
    pub const PROTO: Self = Self(5);
    /// Pre-interned `"default"`.
    pub const DEFAULT: Self = Self(6);
    /// Pre-interned `"await"`.
    pub const AWAIT: Self = Self(7);
    /// Pre-interned `"yield"`.
    pub const YIELD: Self = Self(8);
    /// Pre-interned `"async"`.
    pub const ASYNC: Self = Self(9);
    /// Pre-interned `"length"`.
    pub const LENGTH: Self = Self(10);
    /// Pre-interned `"this"`.
    pub const THIS: Self = Self(11);
}

/// Single-arena UTF-8 string interner backed by a power-of-two open-addressed hash table.
///
/// Stores all interned names contiguously in `buf` with zero per-name heap allocations.
#[derive(Debug, Clone)]
pub struct NameTable {
    buf: String,
    spans: Vec<(u32, u32)>,
    table: Vec<u32>,
}

impl Default for NameTable {
    fn default() -> Self {
        Self::new()
    }
}

impl NameTable {
    /// Creates a new table pre-populated with the well-known [`NameId`] constants.
    pub fn new() -> Self {
        let mut nt = Self {
            buf: String::with_capacity(256),
            spans: Vec::with_capacity(64),
            table: vec![0; 64],
        };
        for s in WELL_KNOWN {
            nt.insert_unchecked(s);
        }
        nt
    }

    /// Resets the table back to the pre-interned well-known names while preserving capacity.
    pub fn clear_reuse(&mut self) {
        if self.spans.len() <= WELL_KNOWN.len() && !self.table.is_empty() {
            return;
        }
        let keep_buf = self
            .spans
            .get(WELL_KNOWN.len() - 1)
            .map_or(0, |&(s, l)| s as usize + l as usize);
        if self.spans.len() >= WELL_KNOWN.len() {
            self.buf.truncate(keep_buf);
            self.spans.truncate(WELL_KNOWN.len());
        } else {
            self.buf.clear();
            self.spans.clear();
        }
        if self.table.is_empty() {
            self.table.resize(64, 0);
        } else {
            self.table.fill(0);
        }
        if self.spans.len() < WELL_KNOWN.len() {
            for s in WELL_KNOWN {
                self.insert_unchecked(s);
            }
        } else {
            let mask = self.table.len() - 1;
            for id in 0..WELL_KNOWN.len() {
                if let Some(&(start, len)) = self.spans.get(id) {
                    let s = start as usize;
                    let e = s + len as usize;
                    if let Some(bytes) = self.buf.as_bytes().get(s..e) {
                        let mut idx = (fxhash_bytes(bytes) as usize) & mask;
                        while self.table.get(idx).copied().unwrap_or(0) != 0 {
                            idx = (idx + 1) & mask;
                        }
                        if let Some(slot) = self.table.get_mut(idx) {
                            *slot = id as u32 + 1;
                        }
                    }
                }
            }
        }
    }

    /// Interns `s` and returns its [`NameId`], reusing an existing entry if present.
    #[inline]
    pub fn intern(&mut self, s: &str) -> NameId {
        if s.is_empty() {
            return NameId::EMPTY;
        }
        if self.table.is_empty() {
            self.table.resize(64, 0);
        }
        let bytes = s.as_bytes();
        let hash = fxhash_bytes(bytes);
        let mask = self.table.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let entry = self.table.get(idx).copied().unwrap_or(0);
            if entry == 0 {
                break;
            }
            let id = (entry - 1) as usize;
            if let Some(&(start, len)) = self.spans.get(id)
                && len as usize == bytes.len()
            {
                let start = start as usize;
                if self.buf.as_bytes().get(start..start + bytes.len()) == Some(bytes) {
                    return NameId(id as u32);
                }
            }
            idx = (idx + 1) & mask;
        }
        if (self.spans.len() + 1) * 4 >= self.table.len() * 3 {
            self.grow_table();
            let mask = self.table.len() - 1;
            idx = (hash as usize) & mask;
            while self.table.get(idx).copied().unwrap_or(0) != 0 {
                idx = (idx + 1) & mask;
            }
        }
        let start = self.buf.len() as u32;
        let len = s.len() as u32;
        self.buf.push_str(s);
        let id = self.spans.len() as u32;
        self.spans.push((start, len));
        if let Some(slot) = self.table.get_mut(idx) {
            *slot = id + 1;
        }
        NameId(id)
    }

    /// Looks up `s` without inserting it.
    #[inline]
    pub fn lookup(&self, s: &str) -> Option<NameId> {
        if s.is_empty() {
            return Some(NameId::EMPTY);
        }
        if self.table.is_empty() {
            return None;
        }
        let bytes = s.as_bytes();
        let mask = self.table.len() - 1;
        let mut idx = (fxhash_bytes(bytes) as usize) & mask;
        loop {
            let entry = self.table.get(idx).copied().unwrap_or(0);
            if entry == 0 {
                return None;
            }
            let id = (entry - 1) as usize;
            if let Some(&(start, len)) = self.spans.get(id)
                && len as usize == bytes.len()
            {
                let start = start as usize;
                if self.buf.as_bytes().get(start..start + bytes.len()) == Some(bytes) {
                    return Some(NameId(id as u32));
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Resolves `id` back to its interned `&str`, returning `""` if out of bounds.
    #[inline]
    pub fn resolve(&self, id: NameId) -> &str {
        let Some(&(start, len)) = self.spans.get(id.0 as usize) else {
            return "";
        };
        let s = start as usize;
        let e = s + len as usize;
        self.buf.get(s..e).unwrap_or("")
    }

    /// Returns the number of interned names (including well-known constants).
    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Returns `true` if the table has no interned names.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    fn insert_unchecked(&mut self, s: &str) -> NameId {
        let bytes = s.as_bytes();
        let hash = fxhash_bytes(bytes);
        let mask = self.table.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.table.get(idx).copied().unwrap_or(0) != 0 {
            idx = (idx + 1) & mask;
        }
        let start = self.buf.len() as u32;
        let len = s.len() as u32;
        self.buf.push_str(s);
        let id = self.spans.len() as u32;
        self.spans.push((start, len));
        if let Some(slot) = self.table.get_mut(idx) {
            *slot = id + 1;
        }
        NameId(id)
    }

    fn grow_table(&mut self) {
        let new_cap = (self.table.len() * 2).max(64);
        let mut new_table = vec![0u32; new_cap];
        let mask = new_cap - 1;
        let buf_bytes = self.buf.as_bytes();
        for (id, &(start, len)) in self.spans.iter().enumerate() {
            let s = start as usize;
            let e = s + len as usize;
            if let Some(bytes) = buf_bytes.get(s..e) {
                let mut idx = (fxhash_bytes(bytes) as usize) & mask;
                while new_table.get(idx).copied().unwrap_or(0) != 0 {
                    idx = (idx + 1) & mask;
                }
                if let Some(slot) = new_table.get_mut(idx) {
                    *slot = id as u32 + 1;
                }
            }
        }
        self.table = new_table;
    }
}
