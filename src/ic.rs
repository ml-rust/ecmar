//! Inline property caches (ICs) accelerating shape-to-slot lookups.

use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};

/// Maximum number of entries cached in polymorphic state before megamorphic fallback.
pub const MAX_POLY_ENTRIES: usize = 4;

/// State of an inline property cache site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcState {
    /// No shape has been observed at this site yet.
    Uninitialized,
    /// Exactly one shape has been observed at this site.
    Monomorphic,
    /// Between two and [`MAX_POLY_ENTRIES`] shapes have been observed.
    Polymorphic,
    /// Too many shapes observed; always fall back to shape-table lookup.
    Megamorphic,
}

/// Cached mapping from hidden-class [`ShapeId`] to fixed object slot offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IcEntry {
    /// Observed shape identifier.
    pub shape: ShapeId,
    /// Cached slot index inside the object's slot vector.
    pub slot: u32,
}

/// Cached prototype-chain property lookup entry for a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtoIcEntry {
    /// Expected heap kind of the receiver.
    pub receiver_kind: HeapKind,
    /// Expected hidden class of the receiver (relevant for `HeapKind::Object`).
    pub receiver_shape: ShapeId,
    /// Expected direct prototype handle of the receiver (relevant for `HeapKind::Object`).
    pub expected_proto: Option<Handle>,
    /// Prototype object handle that holds the cached property.
    pub holder_handle: Handle,
    /// Slot index inside `holder_handle`'s slot vector.
    pub holder_slot: u32,
    /// Getter function to invoke directly on accessor hits, or `None` for plain data slots.
    pub getter: Option<JsValue>,
    /// Global prototype epoch at which this entry was recorded.
    pub proto_epoch: u64,
}

/// Hit/miss counters for an inline cache site or aggregated across a VM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IcStats {
    /// Number of lookups resolved directly from the inline cache.
    pub hits: u64,
    /// Number of lookups that missed the cache.
    pub misses: u64,
}

/// Inline cache attached to a property get/set bytecode instruction.
#[derive(Debug, Clone)]
pub struct PropertyIc {
    state: IcState,
    entries: [IcEntry; MAX_POLY_ENTRIES],
    len: u8,
    stats: IcStats,
    proto_entry: Option<ProtoIcEntry>,
}

impl Default for PropertyIc {
    fn default() -> Self {
        Self::new()
    }
}

impl PropertyIc {
    /// Creates an uninitialized inline cache.
    pub const fn new() -> Self {
        const EMPTY: IcEntry = IcEntry {
            shape: ShapeId(0),
            slot: 0,
        };
        Self {
            state: IcState::Uninitialized,
            entries: [EMPTY; MAX_POLY_ENTRIES],
            len: 0,
            stats: IcStats { hits: 0, misses: 0 },
            proto_entry: None,
        }
    }

    /// Returns the cached prototype-chain entry, if any.
    #[inline]
    pub const fn proto_entry(&self) -> Option<ProtoIcEntry> {
        self.proto_entry
    }

    /// Records a prototype-chain cache entry for this site.
    ///
    /// Returns `true` when the cached entry was newly populated or updated.
    #[inline]
    pub fn record_proto(&mut self, entry: ProtoIcEntry) -> bool {
        if self.proto_entry == Some(entry) {
            return false;
        }
        self.proto_entry = Some(entry);
        true
    }

    /// Clears the cached prototype-chain entry for this site.
    #[inline]
    pub fn clear_proto(&mut self) {
        self.proto_entry = None;
    }

    /// Returns the current cache state.
    #[inline]
    pub const fn state(&self) -> IcState {
        self.state
    }

    /// Returns cache hit/miss telemetry for this site.
    #[inline]
    pub const fn stats(&self) -> IcStats {
        self.stats
    }

    /// Returns the active cached shape-to-slot entries.
    #[inline]
    pub fn entries(&self) -> &[IcEntry] {
        &self.entries[..self.len as usize]
    }

    /// Returns the sole cached entry when this site is in [`IcState::Monomorphic`].
    #[inline]
    pub fn monomorphic_entry(&self) -> Option<IcEntry> {
        if self.state == IcState::Monomorphic && self.len == 1 {
            Some(self.entries[0])
        } else {
            None
        }
    }

    /// Looks up `shape` in this cache.
    #[inline]
    pub fn lookup(&mut self, shape: ShapeId) -> Option<u32> {
        if self.state == IcState::Megamorphic {
            self.stats.misses += 1;
            return None;
        }
        let len = self.len as usize;
        for entry in &self.entries[..len] {
            if entry.shape == shape {
                self.stats.hits += 1;
                return Some(entry.slot);
            }
        }
        self.stats.misses += 1;
        None
    }

    /// Records a shape-to-slot mapping, advancing the IC state machine as needed.
    ///
    /// Returns `true` when a new monomorphic or polymorphic entry was added.
    pub fn record(&mut self, shape: ShapeId, slot: u32) -> bool {
        if self.state == IcState::Megamorphic {
            return false;
        }
        let len = self.len as usize;
        for entry in &mut self.entries[..len] {
            if entry.shape == shape {
                entry.slot = slot;
                return false;
            }
        }
        match self.state {
            IcState::Uninitialized => {
                self.entries[0] = IcEntry { shape, slot };
                self.len = 1;
                self.state = IcState::Monomorphic;
                true
            }
            IcState::Monomorphic | IcState::Polymorphic => {
                if len < MAX_POLY_ENTRIES {
                    self.entries[len] = IcEntry { shape, slot };
                    self.len = (len + 1) as u8;
                    self.state = IcState::Polymorphic;
                    true
                } else {
                    self.len = 0;
                    self.state = IcState::Megamorphic;
                    false
                }
            }
            IcState::Megamorphic => false,
        }
    }
}
