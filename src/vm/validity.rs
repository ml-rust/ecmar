//! Per-prototype validity cells for fine-grained inline-cache and JIT invalidation.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// Approximate heap footprint of one [`ValidityCell`] (struct + `Arc` control block).
pub const VALIDITY_CELL_BYTES: usize = std::mem::size_of::<ValidityCell>() + 16;

/// Permanent invalid version sentinel (`0`) used by empty/cleared native IC slots so
/// `*cell_ptr == expected_version` always misses with no null check.
static INVALID_CELL_VERSION: AtomicU32 = AtomicU32::new(0);

/// Returns a stable pointer to a permanently invalid version (`0`).
#[inline]
pub fn invalid_cell_version_ptr() -> *const u32 {
    INVALID_CELL_VERSION.as_ptr()
}

/// Stable-address version cell invalidated when a prototype (or one of its ancestors) changes.
///
/// Live versions are always `>= 1` so zeroed or cleared IC slots comparing against `0`
/// always miss.
pub struct ValidityCell {
    version: AtomicU32,
    live_counter: Arc<AtomicUsize>,
}

impl ValidityCell {
    /// Allocates a new cell starting at version `1`, incrementing `live_counter`.
    #[inline]
    pub fn new(live_counter: Arc<AtomicUsize>) -> Self {
        live_counter.fetch_add(1, Ordering::Relaxed);
        Self {
            version: AtomicU32::new(1),
            live_counter,
        }
    }

    /// Returns the current version using relaxed ordering.
    #[inline]
    pub fn version(&self) -> u32 {
        self.version.load(Ordering::Relaxed)
    }

    /// Returns a stable raw pointer to the `u32` version word for native JIT guards.
    #[inline]
    pub fn version_ptr(&self) -> *const u32 {
        self.version.as_ptr()
    }

    /// Advances the version, skipping `0` so cleared IC sentinels can never match.
    #[inline]
    pub fn bump(&self) {
        let prev = self.version.fetch_add(1, Ordering::Relaxed);
        if prev == u32::MAX {
            self.version.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for ValidityCell {
    #[inline]
    fn drop(&mut self) {
        self.live_counter.fetch_sub(1, Ordering::Relaxed);
    }
}

impl fmt::Debug for ValidityCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValidityCell")
            .field("version", &self.version())
            .finish()
    }
}

/// Captured `(cell, version)` dependency pair for IC entries and background compiles.
#[derive(Clone, Debug)]
pub struct ValidityCellGuard {
    /// The validity cell guarding the prototype chain or invariant.
    pub cell: Arc<ValidityCell>,
    /// Expected version of [`Self::cell`] at the time the cache or guard was recorded.
    pub version: u32,
}

impl ValidityCellGuard {
    /// Captures `cell`'s current version.
    #[inline]
    pub fn capture(cell: Arc<ValidityCell>) -> Self {
        let version = cell.version();
        Self { cell, version }
    }

    /// Returns `true` if `cell` has not been bumped since capture.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.cell.version() == self.version
    }

    /// Returns a stable raw pointer to the underlying `u32` version word.
    #[inline]
    pub fn version_ptr(&self) -> *const u32 {
        self.cell.version_ptr()
    }
}

impl PartialEq for ValidityCellGuard {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.cell, &other.cell) && self.version == other.version
    }
}

impl Eq for ValidityCellGuard {}
