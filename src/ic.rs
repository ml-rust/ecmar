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
    entries: Vec<IcEntry>,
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
        Self {
            state: IcState::Uninitialized,
            entries: Vec::new(),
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

    /// Looks up `shape` in this cache.
    #[inline]
    pub fn lookup(&mut self, shape: ShapeId) -> Option<u32> {
        if self.state == IcState::Megamorphic {
            self.stats.misses += 1;
            return None;
        }
        for entry in &self.entries {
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
        for entry in &mut self.entries {
            if entry.shape == shape {
                entry.slot = slot;
                return;
            }
        }
        match self.state {
            IcState::Uninitialized => {
                self.entries.push(IcEntry { shape, slot });
                self.state = IcState::Monomorphic;
            }
            IcState::Monomorphic | IcState::Polymorphic => {
                if self.entries.len() < MAX_POLY_ENTRIES {
                    self.entries.push(IcEntry { shape, slot });
                    self.state = IcState::Polymorphic;
                } else {
                    self.entries.clear();
                    self.state = IcState::Megamorphic;
                }
            }
            IcState::Megamorphic => {}
        }
    }
}
