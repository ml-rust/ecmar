//! Marking and collection cycles (§5.3, §5.5).
//!
//! Minor GC: a reached `New` cell becomes `Old` and is traced. `Old` cells
//! count as marked (sticky) and are not traced, except remembered cells. At
//! the end every survivor is `Old`, so the remembered set is cleared.
//!
//! Full GC: every mark bit is cleared and the whole heap is retraced from the
//! roots. Ephemerons and weak references are processed before any cell is
//! freed.

use super::block::{BlockUse, SweepState};
use super::collector::Gc;
use super::header::{CellState, word0_kind};
use super::policy::Collection;
use super::trace::{GcHost, Tracer, WeakSweep, WeakView};

impl Gc {
    /// Returns the collection the policy wants now, if any.
    ///
    /// In stress mode a minor GC is wanted at every poll.
    pub fn should_collect(&self) -> Option<Collection> {
        self.policy
            .wants(self.live_bytes, self.allocated_since_gc)
            .or(self.stress.then_some(Collection::Minor))
    }

    /// Runs the collection the policy wants, if any. Call it at safepoints.
    ///
    /// A minor GC that leaves `live_bytes` at the full trigger escalates to a
    /// full GC. Returns the last collection run.
    pub fn collect_if_needed<H: GcHost + ?Sized>(&mut self, host: &mut H) -> Option<Collection> {
        let want = self.should_collect()?;
        self.collect(host, want);
        if want == Collection::Minor && self.policy.wants_full(self.live_bytes) {
            self.collect(host, Collection::Full);
            return Some(Collection::Full);
        }
        Some(want)
    }

    /// Runs one collection of the given kind.
    pub fn collect<H: GcHost + ?Sized>(&mut self, host: &mut H, collection: Collection) {
        self.retire_all_windows();
        self.finish_sweeping(host);
        let live_before = self.live_bytes;
        self.pending.clear();
        self.gray.clear();
        self.marked_bytes = 0;
        match collection {
            Collection::Minor => self.minor(host, live_before),
            Collection::Full => self.full(host, live_before),
        }
        self.allocated_since_gc = 0;
        self.stats.live_after_last_gc = self.live_bytes;
    }

    fn minor<H: GcHost + ?Sized>(&mut self, host: &mut H, live_before: u64) {
        {
            let mut tracer = Tracer::new(&mut self.pending, Collection::Minor);
            host.trace_roots(&self.arena, &mut tracer);
        }
        // Remembered cells are traced as gray, then return to Old.
        let mut remembered = std::mem::take(&mut self.remembered);
        for &cell in &remembered {
            if self.arena.state(cell) == Some(CellState::Remembered)
                && self.space.cell_info(&self.arena, cell).is_some()
            {
                self.arena.set_state(cell, CellState::Old);
                self.gray.push(cell);
            }
        }
        remembered.clear();
        self.remembered = remembered;
        self.drain(host, Collection::Minor);
        self.sweep_large(host, Collection::Minor);
        let mut with_new = std::mem::take(&mut self.blocks_with_new);
        for &b in &with_new {
            if let Some(meta) = self.space.meta_mut(b)
                && matches!(meta.usage, BlockUse::Small(_))
                && meta.has_new
            {
                meta.sweep = SweepState::PendingMinor;
                meta.has_new = false;
                meta.scan = 0;
                self.pending_sweep.push(b);
            }
        }
        with_new.clear();
        self.blocks_with_new = with_new;
        let dead_new = self.allocated_since_gc.saturating_sub(self.marked_bytes);
        self.live_bytes = live_before.saturating_sub(dead_new);
        self.stats.minor_collections += 1;
        #[cfg(feature = "gc-poison")]
        self.finish_sweeping(host);
    }

    fn full<H: GcHost + ?Sized>(&mut self, host: &mut H, live_before: u64) {
        self.remembered.clear();
        self.space.clear_all_marks();
        {
            let mut tracer = Tracer::new(&mut self.pending, Collection::Full);
            host.trace_roots(&self.arena, &mut tracer);
        }
        self.drain(host, Collection::Full);
        loop {
            self.newly_marked = 0;
            {
                let view = WeakView::new(&self.arena, &self.space);
                let mut tracer = Tracer::new(&mut self.pending, Collection::Full);
                host.trace_ephemerons(&view, &mut tracer);
            }
            self.drain(host, Collection::Full);
            if self.newly_marked == 0 {
                break;
            }
        }
        {
            let mut weak = WeakSweep::new(&mut self.arena, &self.space);
            host.sweep_weak(&mut weak);
        }
        self.sweep_large(host, Collection::Full);
        self.blocks_with_new.clear();
        for ci in 0..self.space.classes.len() {
            for idx in 0..self.space.classes[ci].blocks.len() {
                let b = self.space.classes[ci].blocks[idx];
                if let Some(meta) = self.space.meta_mut(b)
                    && matches!(meta.usage, BlockUse::Small(_))
                {
                    meta.sweep = SweepState::PendingFull;
                    meta.has_new = false;
                    meta.scan = 0;
                    self.pending_sweep.push(b);
                }
            }
        }
        self.live_bytes = self.marked_bytes;
        self.policy.after_full(live_before, self.live_bytes);
        self.stats.full_collections += 1;
        #[cfg(feature = "gc-poison")]
        self.finish_sweeping(host);
    }

    /// Marks pending edges and traces gray cells until both stacks are empty.
    fn drain<H: GcHost + ?Sized>(&mut self, host: &mut H, collection: Collection) {
        loop {
            self.mark_pending(collection);
            let Some(cell) = self.gray.pop() else {
                break;
            };
            let kind = word0_kind(self.arena.read(cell, 0));
            let mut tracer = Tracer::new(&mut self.pending, collection);
            host.trace_cell(&self.arena, cell, kind, &mut tracer);
        }
    }

    /// Marks every pending edge. Newly marked cells become `Old` and gray.
    fn mark_pending(&mut self, collection: Collection) {
        while let Some(cell) = self.pending.pop() {
            let Some(info) = self.space.cell_info(&self.arena, cell) else {
                self.stats.invalid_edges += 1;
                continue;
            };
            let newly = match collection {
                Collection::Minor => self.arena.state(cell) == Some(CellState::New),
                Collection::Full => self
                    .space
                    .meta_mut(info.block)
                    .is_some_and(|m| m.set_mark(info.rel)),
            };
            if newly {
                self.arena.set_state(cell, CellState::Old);
                self.marked_bytes += info.bytes;
                self.newly_marked += 1;
                self.gray.push(cell);
            }
        }
    }

    /// Returns `true` if `cell` was marked by the last full GC.
    ///
    /// Valid between a full GC and the next collection.
    pub fn is_marked(&self, cell: u32) -> bool {
        self.space.is_marked(&self.arena, cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::block::{BLOCK_BYTES, BlockMeta};
    use crate::gc::collector::CellInit;
    use crate::gc::test_host::{
        KIND_EPHEMERON, KIND_VALUES, KIND_WEAK, TestHost, gc_with_blocks, node,
    };
    use crate::gc::value_bits::VALUE_HANDLE_TAG;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn setup() -> Result<(Gc, TestHost), Box<dyn std::error::Error>> {
        Ok((gc_with_blocks(6)?, TestHost::default()))
    }

    fn freed(host: &TestHost, cell: u32) -> bool {
        host.freed.iter().any(|&(c, _)| c == cell)
    }

    #[test]
    fn allocate_gives_new() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let a = gc.alloc(&mut host, 4, node(0))?;
        assert_eq!(gc.state(a), Some(CellState::New));
        Ok(())
    }

    #[test]
    fn minor_marks_new_to_old_and_frees_unreachable_new() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let live = gc.alloc(&mut host, 4, node(0))?;
        let dead = gc.alloc(&mut host, 4, node(0))?;
        host.roots.push(live);
        gc.collect(&mut host, Collection::Minor);
        assert_eq!(gc.state(live), Some(CellState::Old));
        assert_eq!(
            gc.block_meta(dead >> 11).map(BlockMeta::sweep_state),
            Some(SweepState::PendingMinor)
        );
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, dead));
        assert!(!freed(&host, live));
        assert_eq!(gc.state(dead), Some(CellState::Free));
        assert_eq!(gc.live_bytes(), 32);
        assert_eq!(gc.stats().minor_collections, 1);
        Ok(())
    }

    #[test]
    fn minor_traces_children_of_new_cells() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let parent = gc.alloc(&mut host, 4, node(2))?;
        let a = gc.alloc(&mut host, 4, node(0))?;
        let b = gc.alloc(&mut host, 4, node(0))?;
        gc.write_handle(parent, 2, a);
        gc.write_handle(parent, 3, b);
        host.roots.push(parent);
        gc.collect(&mut host, Collection::Minor);
        for c in [parent, a, b] {
            assert_eq!(gc.state(c), Some(CellState::Old));
        }
        Ok(())
    }

    #[test]
    fn remembered_old_parent_keeps_young_child() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let parent = gc.alloc(&mut host, 4, node(1))?;
        host.roots.push(parent);
        gc.collect(&mut host, Collection::Minor);
        host.roots.clear();
        let child = gc.alloc(&mut host, 4, node(0))?;
        gc.write_handle(parent, 2, child);
        assert_eq!(gc.state(parent), Some(CellState::Remembered));
        gc.collect(&mut host, Collection::Minor);
        gc.finish_sweeping(&mut host);
        // The parent is Old, so minor GC keeps it, and the remembered set keeps the child.
        assert_eq!(gc.state(child), Some(CellState::Old));
        assert!(!freed(&host, child));
        // End of minor GC: Remembered goes back to Old and the set is cleared.
        assert_eq!(gc.state(parent), Some(CellState::Old));
        assert!(gc.remembered().is_empty());
        // Full GC sees both are unreachable.
        gc.collect(&mut host, Collection::Full);
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, parent));
        assert!(freed(&host, child));
        assert_eq!(gc.live_bytes(), 0);
        Ok(())
    }

    #[test]
    fn unbarriered_store_loses_young_child() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let parent = gc.alloc(&mut host, 4, node(1))?;
        host.roots.push(parent);
        gc.collect(&mut host, Collection::Minor);
        let child = gc.alloc(&mut host, 4, node(0))?;
        // A raw store bypasses the barrier, so minor GC never sees the edge.
        gc.write_raw(parent, 2, u64::from(child));
        gc.collect(&mut host, Collection::Minor);
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, child));
        Ok(())
    }

    #[test]
    fn minor_skips_old_cells_not_remembered() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let old = gc.alloc(&mut host, 4, node(0))?;
        host.roots.push(old);
        gc.collect(&mut host, Collection::Minor);
        host.traced.clear();
        gc.collect(&mut host, Collection::Minor);
        assert!(host.traced.is_empty());
        gc.barrier(old);
        gc.collect(&mut host, Collection::Minor);
        assert_eq!(host.traced, vec![old]);
        Ok(())
    }

    #[test]
    fn minor_keeps_unreachable_old_cells() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let old = gc.alloc(&mut host, 4, node(0))?;
        host.roots.push(old);
        gc.collect(&mut host, Collection::Minor);
        host.roots.clear();
        gc.collect(&mut host, Collection::Minor);
        gc.finish_sweeping(&mut host);
        assert!(!freed(&host, old));
        assert_eq!(gc.state(old), Some(CellState::Old));
        Ok(())
    }

    #[test]
    fn full_gc_reclaims_dead_old_cells() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let a = gc.alloc(&mut host, 4, node(0))?;
        let b = gc.alloc(&mut host, 4, node(0))?;
        host.roots = vec![a, b];
        gc.collect(&mut host, Collection::Minor);
        host.roots = vec![a];
        gc.collect(&mut host, Collection::Full);
        assert!(gc.is_marked(a));
        assert!(!gc.is_marked(b));
        assert_eq!(gc.live_bytes(), 32);
        assert_eq!(
            gc.block_meta(a >> 11).map(BlockMeta::sweep_state),
            Some(SweepState::PendingFull)
        );
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, b));
        assert!(!freed(&host, a));
        assert_eq!(gc.stats().full_collections, 1);
        Ok(())
    }

    #[test]
    fn full_gc_clears_marks_and_retraces() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let a = gc.alloc(&mut host, 4, node(0))?;
        host.roots = vec![a];
        gc.collect(&mut host, Collection::Full);
        assert!(gc.is_marked(a));
        assert_eq!(gc.state(a), Some(CellState::Old));
        host.roots.clear();
        gc.collect(&mut host, Collection::Full);
        assert!(!gc.is_marked(a));
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, a));
        Ok(())
    }

    #[test]
    fn full_gc_resets_remembered_cells() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let a = gc.alloc(&mut host, 4, node(1))?;
        let dead = gc.alloc(&mut host, 4, node(1))?;
        host.roots = vec![a, dead];
        gc.collect(&mut host, Collection::Minor);
        host.roots = vec![a];
        let child = gc.alloc(&mut host, 4, node(0))?;
        gc.write_handle(a, 2, child);
        gc.write_handle(dead, 2, child);
        assert_eq!(gc.remembered().len(), 2);
        gc.collect(&mut host, Collection::Full);
        assert!(gc.remembered().is_empty());
        assert_eq!(gc.state(a), Some(CellState::Old));
        assert_eq!(gc.state(child), Some(CellState::Old));
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, dead));
        assert!(!freed(&host, child));
        Ok(())
    }

    #[test]
    fn value_slots_trace_nan_boxed_handles() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let holder = gc.alloc(&mut host, 4, CellInit::new(KIND_VALUES).with_shape(2))?;
        let target = gc.alloc(&mut host, 4, node(0))?;
        gc.write_value(holder, 2, 7.0f64.to_bits());
        gc.write_value(holder, 3, VALUE_HANDLE_TAG | (1 << 32) | u64::from(target));
        host.roots = vec![holder];
        gc.collect(&mut host, Collection::Full);
        assert!(gc.is_marked(target));
        Ok(())
    }

    #[test]
    fn weak_targets_are_strong_in_minor_and_cleared_in_full() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let weak = gc.alloc(&mut host, 4, CellInit::new(KIND_WEAK))?;
        let target = gc.alloc(&mut host, 4, node(0))?;
        gc.write_handle(weak, 2, target);
        host.roots = vec![weak];
        host.weak_cells = vec![weak];
        gc.collect(&mut host, Collection::Minor);
        assert_eq!(gc.state(target), Some(CellState::Old));
        assert!(host.cleared.is_empty());
        gc.collect(&mut host, Collection::Full);
        assert_eq!(host.cleared, vec![weak]);
        assert_eq!(gc.read_handle(weak, 2), 0);
        gc.finish_sweeping(&mut host);
        assert!(freed(&host, target));
        assert!(!freed(&host, weak));
        Ok(())
    }

    #[test]
    fn weak_target_kept_when_strongly_reachable() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let weak = gc.alloc(&mut host, 4, CellInit::new(KIND_WEAK))?;
        let target = gc.alloc(&mut host, 4, node(0))?;
        gc.write_handle(weak, 2, target);
        host.roots = vec![weak, target];
        host.weak_cells = vec![weak];
        gc.collect(&mut host, Collection::Full);
        assert!(host.cleared.is_empty());
        assert_eq!(gc.read_handle(weak, 2), target);
        Ok(())
    }

    #[test]
    fn ephemerons_reach_fixpoint() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let e1 = gc.alloc(&mut host, 4, CellInit::new(KIND_EPHEMERON))?;
        let e2 = gc.alloc(&mut host, 4, CellInit::new(KIND_EPHEMERON))?;
        let k1 = gc.alloc(&mut host, 4, node(0))?;
        let v1 = gc.alloc(&mut host, 4, node(0))?;
        let v2 = gc.alloc(&mut host, 4, node(0))?;
        gc.write_handle(e1, 2, k1);
        gc.write_handle(e1, 3, v1);
        // The value of e1 is the key of e2.
        gc.write_handle(e2, 2, v1);
        gc.write_handle(e2, 3, v2);
        // e2 is listed first, so one pass cannot settle it.
        host.ephemerons = vec![e2, e1];
        host.roots = vec![e1, e2, k1];
        gc.collect(&mut host, Collection::Full);
        for c in [k1, v1, v2] {
            assert!(gc.is_marked(c));
        }
        assert!(host.cleared.is_empty());
        host.roots = vec![e1, e2];
        gc.collect(&mut host, Collection::Full);
        for c in [k1, v1, v2] {
            assert!(!gc.is_marked(c));
        }
        assert_eq!(gc.read_handle(e1, 2), 0);
        assert_eq!(gc.read_handle(e2, 3), 0);
        Ok(())
    }

    #[test]
    fn invalid_edges_are_counted_and_ignored() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let a = gc.alloc(&mut host, 4, node(0))?;
        // Misaligned, free, reserved and out-of-range offsets.
        host.roots = vec![a, a + 2, a + 400, 5, u32::MAX];
        gc.collect(&mut host, Collection::Full);
        assert!(gc.is_marked(a));
        assert_eq!(gc.stats().invalid_edges, 4);
        Ok(())
    }

    #[test]
    fn policy_runs_minor_at_nursery_budget() -> TestResult {
        let (mut gc, mut host) = setup()?;
        assert_eq!(gc.should_collect(), None);
        // Exact accounting: 384 cells * 32 bytes = 12 KiB passes the nursery budget.
        assert_eq!(gc.policy().nursery_budget(), 12 * 1024);
        for _ in 0..384 {
            let _ = gc.alloc(&mut host, 4, node(0))?;
        }
        assert_eq!(gc.should_collect(), Some(Collection::Minor));
        assert_eq!(gc.collect_if_needed(&mut host), Some(Collection::Minor));
        assert_eq!(gc.allocated_since_gc(), 0);
        assert_eq!(gc.collect_if_needed(&mut host), None);
        Ok(())
    }

    #[test]
    fn full_trigger_and_thrash_guard() -> TestResult {
        let (mut gc, mut host) = setup()?;
        let max = 6 * BLOCK_BYTES;
        assert_eq!(gc.policy().next_full_trigger(), max);
        // Fill every block with rooted 256-word cells.
        for _ in 0..48 {
            let c = gc.alloc(&mut host, 256, node(0))?;
            host.roots.push(c);
        }
        gc.collect(&mut host, Collection::Full);
        assert_eq!(gc.live_bytes(), max);
        assert!(gc.policy().thrash_guarded());
        assert_eq!(gc.policy().next_full_trigger(), max);
        assert_eq!(gc.should_collect(), Some(Collection::Full));
        // Freeing most of the heap resets the trigger by the formula.
        host.roots.truncate(4);
        gc.collect(&mut host, Collection::Full);
        assert!(!gc.policy().thrash_guarded());
        assert_eq!(gc.live_bytes(), 4 * 2048);
        assert_eq!(gc.policy().next_full_trigger(), max);
        Ok(())
    }

    #[test]
    fn minor_escalates_to_full_at_trigger() -> TestResult {
        let (mut gc, mut host) = setup()?;
        for _ in 0..48 {
            let c = gc.alloc_without_gc(&mut host, 256, node(0))?;
            host.roots.push(c);
        }
        let before = gc.stats().full_collections;
        assert_eq!(gc.collect_if_needed(&mut host), Some(Collection::Full));
        assert!(gc.stats().full_collections > before);
        Ok(())
    }
}
