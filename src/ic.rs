//! Inline property caches (ICs) accelerating shape-to-slot lookups.

use crate::shape::ShapeId;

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
        }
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
    pub fn record(&mut self, shape: ShapeId, slot: u32) {
        if self.state == IcState::Megamorphic {
            return;
        }
        let len = self.len as usize;
        for entry in &mut self.entries[..len] {
            if entry.shape == shape {
                entry.slot = slot;
                return;
            }
        }
        match self.state {
            IcState::Uninitialized => {
                self.entries[0] = IcEntry { shape, slot };
                self.len = 1;
                self.state = IcState::Monomorphic;
            }
            IcState::Monomorphic | IcState::Polymorphic => {
                if len < MAX_POLY_ENTRIES {
                    self.entries[len] = IcEntry { shape, slot };
                    self.len = (len + 1) as u8;
                    self.state = IcState::Polymorphic;
                } else {
                    self.len = 0;
                    self.state = IcState::Megamorphic;
                }
            }
            IcState::Megamorphic => {}
        }
    }
}
