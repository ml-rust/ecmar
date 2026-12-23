//! Collector counters.

/// Running totals kept by the collector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GcStats {
    /// Minor collections run.
    pub minor_collections: u64,
    /// Full collections run.
    pub full_collections: u64,
    /// Cells freed by the sweeper, small and large.
    pub cells_freed: u64,
    /// Reported edges that did not point at an allocated cell.
    pub invalid_edges: u64,
    /// Live bytes right after the last collection.
    pub live_after_last_gc: u64,
    /// Write barrier slow paths taken (`Old` to `Remembered`).
    pub barrier_slow_paths: u64,
}
