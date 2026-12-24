//! Collection policy (§5.5).

/// Default nursery budget: 2 MiB of allocation between minor GCs.
pub const DEFAULT_NURSERY_BYTES: u64 = 2 * 1024 * 1024;

/// Floor of the full-GC trigger: 4 MiB.
pub const MIN_FULL_TRIGGER_BYTES: u64 = 4 * 1024 * 1024;

/// Floor of a nursery budget derived from the remaining heap budget: 64 KiB.
const MIN_NURSERY_BYTES: u64 = 64 * 1024;

/// Kind of collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Collection {
    /// Marks from roots and the remembered set. Frees only `New` cells.
    Minor,
    /// Clears marks and retraces the whole heap. Processes weak references.
    Full,
}

/// Decides when minor and full collections run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GcPolicy {
    max_heap_bytes: u64,
    nursery_budget: u64,
    nursery_request: u64,
    next_full_trigger: u64,
    thrash_guarded: bool,
}

impl GcPolicy {
    /// Creates a policy for a heap limit and a requested nursery size.
    ///
    /// The nursery budget is clamped to `max_heap_bytes / 8`, and to at least 1 byte.
    pub fn new(max_heap_bytes: u64, nursery_bytes: u64) -> Self {
        let nursery_budget = nursery_bytes.min(max_heap_bytes / 8).max(1);
        Self {
            max_heap_bytes,
            nursery_budget,
            nursery_request: nursery_bytes,
            next_full_trigger: full_trigger_for(0, max_heap_bytes),
            thrash_guarded: false,
        }
    }

    /// Clamps the requested nursery to an eighth of `budget_bytes`, the bytes
    /// the program can still allocate under its limit.
    ///
    /// The budget stays at least [`MIN_NURSERY_BYTES`], or the request if smaller.
    pub fn set_heap_budget(&mut self, budget_bytes: u64) {
        self.nursery_budget = self
            .nursery_request
            .min((budget_bytes / 8).max(MIN_NURSERY_BYTES))
            .max(1);
    }

    /// Returns the heap limit in bytes.
    pub fn max_heap_bytes(&self) -> u64 {
        self.max_heap_bytes
    }

    /// Returns the nursery budget in bytes.
    pub fn nursery_budget(&self) -> u64 {
        self.nursery_budget
    }

    /// Returns the live-byte level that triggers the next full GC.
    pub fn next_full_trigger(&self) -> u64 {
        self.next_full_trigger
    }

    /// Returns `true` if the last full GC freed less than 1/16 of live bytes.
    pub fn thrash_guarded(&self) -> bool {
        self.thrash_guarded
    }

    /// Returns the collection the policy wants now, if any.
    ///
    /// Full wins when `live_bytes` reached the full trigger. Minor runs when
    /// the bytes allocated since the last GC reached the nursery budget.
    pub fn wants(&self, live_bytes: u64, allocated_since_gc: u64) -> Option<Collection> {
        if live_bytes >= self.next_full_trigger {
            Some(Collection::Full)
        } else if allocated_since_gc >= self.nursery_budget {
            Some(Collection::Minor)
        } else {
            None
        }
    }

    /// Returns `true` if `live_bytes` reached the full trigger.
    pub fn wants_full(&self, live_bytes: u64) -> bool {
        live_bytes >= self.next_full_trigger
    }

    /// Updates the full trigger after a full GC.
    ///
    /// The trigger becomes `min(max(live_after * 2, 4 MiB), max_heap_bytes)`.
    /// If the GC freed less than 1/16 of `live_before`, the trigger moves to
    /// `min(live_after * 3, max_heap_bytes)` so it scales with live bytes
    /// instead of jumping straight to the heap limit.
    pub fn after_full(&mut self, live_before: u64, live_after: u64) {
        let freed = live_before.saturating_sub(live_after);
        if freed.saturating_mul(16) < live_before {
            self.thrash_guarded = true;
            self.next_full_trigger = live_after.saturating_mul(3).min(self.max_heap_bytes);
        } else {
            self.thrash_guarded = false;
            self.next_full_trigger = full_trigger_for(live_after, self.max_heap_bytes);
        }
    }
}

/// Returns `min(max(live_after * 2, 4 MiB), max_heap_bytes)`.
pub fn full_trigger_for(live_after: u64, max_heap_bytes: u64) -> u64 {
    live_after
        .saturating_mul(2)
        .max(MIN_FULL_TRIGGER_BYTES)
        .min(max_heap_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn nursery_budget_clamps_to_an_eighth() {
        assert_eq!(
            GcPolicy::new(16 * MIB, DEFAULT_NURSERY_BYTES).nursery_budget(),
            2 * MIB
        );
        assert_eq!(
            GcPolicy::new(4 * MIB, DEFAULT_NURSERY_BYTES).nursery_budget(),
            MIB / 2
        );
        assert_eq!(GcPolicy::new(64 * MIB, 3 * MIB).nursery_budget(), 3 * MIB);
        assert_eq!(GcPolicy::new(0, DEFAULT_NURSERY_BYTES).nursery_budget(), 1);
    }

    #[test]
    fn heap_budget_reclamps_the_nursery() {
        let mut p = GcPolicy::new(64 * MIB, 2 * MIB);
        assert_eq!(p.nursery_budget(), 2 * MIB);
        p.set_heap_budget(2 * MIB);
        assert_eq!(p.nursery_budget(), MIB / 4);
        p.set_heap_budget(0);
        assert_eq!(p.nursery_budget(), MIN_NURSERY_BYTES);
        p.set_heap_budget(64 * MIB);
        assert_eq!(p.nursery_budget(), 2 * MIB);
    }

    #[test]
    fn trigger_formula() {
        assert_eq!(full_trigger_for(0, 16 * MIB), 4 * MIB);
        assert_eq!(full_trigger_for(MIB, 16 * MIB), 4 * MIB);
        assert_eq!(full_trigger_for(3 * MIB, 16 * MIB), 6 * MIB);
        assert_eq!(full_trigger_for(10 * MIB, 16 * MIB), 16 * MIB);
        assert_eq!(full_trigger_for(MIB, 2 * MIB), 2 * MIB);
        assert_eq!(full_trigger_for(u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(GcPolicy::new(16 * MIB, MIB).next_full_trigger(), 4 * MIB);
        assert_eq!(GcPolicy::new(MIB, MIB).next_full_trigger(), MIB);
    }

    #[test]
    fn after_full_updates_trigger() {
        let mut p = GcPolicy::new(64 * MIB, MIB);
        p.after_full(8 * MIB, 3 * MIB);
        assert!(!p.thrash_guarded());
        assert_eq!(p.next_full_trigger(), 6 * MIB);
        p.after_full(6 * MIB, MIB);
        assert_eq!(p.next_full_trigger(), 4 * MIB);
    }

    #[test]
    fn thrash_guard_scales_with_live_bytes() {
        let mut p = GcPolicy::new(1024 * MIB, MIB);
        // 60 MiB live, frees 1 MiB < 3.75 MiB (1/16): trigger becomes 59 * 3 = 177 MiB.
        p.after_full(60 * MIB, 59 * MIB);
        assert!(p.thrash_guarded());
        assert_eq!(p.next_full_trigger(), 177 * MIB);
        // 400 MiB live, frees 0: 1200 MiB clamps to 1024 MiB limit.
        p.after_full(400 * MIB, 400 * MIB);
        assert!(p.thrash_guarded());
        assert_eq!(p.next_full_trigger(), 1024 * MIB);
        // Exactly 1/16 freed is not thrashing.
        p.after_full(16 * MIB, 15 * MIB);
        assert!(!p.thrash_guarded());
        assert_eq!(p.next_full_trigger(), 30 * MIB);
        // An empty heap is not thrashing.
        p.after_full(0, 0);
        assert!(!p.thrash_guarded());
        assert_eq!(p.next_full_trigger(), 4 * MIB);
    }

    #[test]
    fn wants_prefers_full() {
        let p = GcPolicy::new(16 * MIB, MIB);
        assert_eq!(p.wants(0, 0), None);
        assert_eq!(p.wants(0, MIB - 1), None);
        assert_eq!(p.wants(0, MIB), Some(Collection::Minor));
        assert_eq!(p.wants(4 * MIB, 0), Some(Collection::Full));
        assert_eq!(p.wants(4 * MIB, MIB), Some(Collection::Full));
        assert!(p.wants_full(4 * MIB));
        assert!(!p.wants_full(4 * MIB - 1));
    }
}
