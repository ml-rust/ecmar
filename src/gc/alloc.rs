//! Allocation (§5.2).
//!
//! 1. Bump `cursor` toward `end` in the current free run of the class.
//! 2. On exhaustion, take the next free run of the same block.
//! 3. Then take the next block of the class with free cells, sweeping it
//!    lazily, or a fresh empty block.
//! 4. If no block is free, collect, then retry once.
//! 5. If the retry fails, return [`GcError::OutOfMemory`].
//!
//! Bytes are charged per bumped cell so [`Gc::live_bytes`] is exact in O(1).

use super::block::{BLOCK_BYTES, BLOCK_WORDS, BlockUse, SweepState, block_start};
use super::collector::{AllocCursor, CellInit, Gc};
use super::error::GcError;
use super::header::{
    CellState, HEADER_WORDS, LARGE_SIZE_CLASS, encode_word0, encode_word1, word0_state_bits,
};
use super::policy::Collection;
use super::size_class::{NUM_SIZE_CLASSES, SizeClass};
use super::trace::GcHost;

impl Gc {
    /// Allocates a cell of at least `words` words, header included.
    ///
    /// This is a GC safepoint: it can run a collection, so every live handle
    /// must be reachable from the host roots. In stress mode it runs a full GC
    /// first. The header is written from `init` with state `New`. The body is zeroed.
    pub fn alloc<H: GcHost + ?Sized>(
        &mut self,
        host: &mut H,
        words: u32,
        init: CellInit,
    ) -> Result<u32, GcError> {
        if self.stress {
            self.collect(host, Collection::Full);
        }
        self.alloc_impl(host, words, init, true)
    }

    /// Allocates like [`Gc::alloc`] but never collects.
    ///
    /// Returns [`GcError::OutOfMemory`] when steps 1 to 3 find no space. Lazy
    /// sweeping can still call [`GcHost::cell_freed`].
    pub fn alloc_without_gc<H: GcHost + ?Sized>(
        &mut self,
        host: &mut H,
        words: u32,
        init: CellInit,
    ) -> Result<u32, GcError> {
        self.alloc_impl(host, words, init, false)
    }

    fn alloc_impl<H: GcHost + ?Sized>(
        &mut self,
        host: &mut H,
        words: u32,
        init: CellInit,
        may_collect: bool,
    ) -> Result<u32, GcError> {
        let words = words.max(HEADER_WORDS);
        let Some(class) = SizeClass::for_words(words) else {
            return self.alloc_large(host, words, init, may_collect);
        };
        if let Some(cell) = self.bump(class) {
            self.init_small(cell, class, init);
            return Ok(cell);
        }
        let ran = if may_collect {
            self.collect_if_needed(host)
        } else {
            None
        };
        if self.refill(host, class)
            && let Some(cell) = self.bump(class)
        {
            self.init_small(cell, class, init);
            return Ok(cell);
        }
        // Step 4: a full GC that just ran cannot free more, so skip the retry GC.
        if may_collect && ran != Some(Collection::Full) {
            self.collect(host, Collection::Full);
            if self.refill(host, class)
                && let Some(cell) = self.bump(class)
            {
                self.init_small(cell, class, init);
                return Ok(cell);
            }
        }
        Err(GcError::OutOfMemory)
    }

    /// Step 1 fast path: bumps and initializes one small cell from the active window.
    #[inline(always)]
    pub fn try_bump_small(&mut self, words: u32, init: CellInit) -> Option<u32> {
        let words = words.max(HEADER_WORDS);
        let class = SizeClass::for_words(words)?;
        let cell = self.bump(class)?;
        self.init_small(cell, class, init);
        Some(cell)
    }

    /// Step 1: bumps the class cursor by one cell.
    #[inline]
    fn bump(&mut self, class: SizeClass) -> Option<u32> {
        let w = class.words();
        let window = &mut self.cursors[class.index() as usize];
        if window.end.saturating_sub(window.cursor) >= w {
            let cell = window.cursor;
            window.cursor += w;
            let bytes = u64::from(w) * 8;
            self.live_bytes += bytes;
            self.allocated_since_gc += bytes;
            Some(cell)
        } else {
            None
        }
    }

    #[inline]
    fn init_small(&mut self, cell: u32, class: SizeClass, init: CellInit) {
        self.arena.write(
            cell,
            0,
            encode_word0(
                init.shape,
                init.kind,
                CellState::New,
                class.index(),
                init.flags,
            ),
        );
        self.arena.write(cell, 1, encode_word1(init.proto, 0));
        self.arena
            .zero(cell, HEADER_WORDS, class.words() - HEADER_WORDS);
    }

    /// Steps 2 and 3: installs a new free run for `class`. Returns `false` when none exists.
    pub(super) fn refill<H: GcHost + ?Sized>(&mut self, host: &mut H, class: SizeClass) -> bool {
        let ci = class.index() as usize;
        self.retire_window(ci);
        let current = self.space.classes[ci].current;
        if current != 0 && self.take_run_in_block(current, class) {
            return true;
        }
        loop {
            let list = &self.space.classes[ci];
            let Some(&b) = list.blocks.get(list.next) else {
                break;
            };
            let pending = self
                .space
                .meta(b)
                .is_some_and(|m| m.sweep != SweepState::Swept);
            if pending {
                self.sweep_block(host, b);
            }
            // A sweep that empties the block returns it to the pool.
            if self
                .space
                .meta(b)
                .is_none_or(|m| m.usage != BlockUse::Small(class.index()))
            {
                let list = &mut self.space.classes[ci];
                let at = list.next;
                list.blocks.swap_remove(at);
                continue;
            }
            self.space.classes[ci].next += 1;
            if self.space.meta(b).is_some_and(|m| m.free_cells > 0) {
                self.space.classes[ci].current = b;
                if self.take_run_in_block(b, class) {
                    return true;
                }
            }
        }
        let Some(b) = self.take_fresh_block(class) else {
            self.space.classes[ci].current = 0;
            return false;
        };
        let list = &mut self.space.classes[ci];
        list.blocks.push(b);
        list.next = list.blocks.len();
        list.current = b;
        self.take_run_in_block(b, class)
    }

    /// Claims an empty block for `class` and clears every cell header in it.
    fn take_fresh_block(&mut self, class: SizeClass) -> Option<u32> {
        let b = self.space.take_block(BlockUse::Small(class.index()))?;
        let start = block_start(b);
        let w = class.words();
        let cells = class.cells_per_block();
        for i in 0..cells {
            self.arena.write(start + i * w, 0, 0);
        }
        if let Some(meta) = self.space.meta_mut(b) {
            meta.free_cells = cells as u16;
            for i in 0..cells {
                meta.set_start(i * w);
            }
        }
        Some(b)
    }

    /// Step 2: finds the next run of free cells in block `b` from its scan position.
    fn take_run_in_block(&mut self, b: u32, class: SizeClass) -> bool {
        let start = block_start(b);
        let w = class.words();
        let cells = class.cells_per_block();
        let Some(scan) = self.space.meta(b).map(|m| u32::from(m.scan)) else {
            return false;
        };
        let block = self.arena.slice(start, 0, BLOCK_WORDS);
        let step = w as usize;
        let mut i = scan;
        let mut off = (i * w) as usize;
        while i < cells
            && block
                .get(off)
                .is_none_or(|&word0| word0_state_bits(word0) != CellState::Free.bits())
        {
            i += 1;
            off += step;
        }
        let mut j = i;
        while j < cells
            && block
                .get(off)
                .is_some_and(|&word0| word0_state_bits(word0) == CellState::Free.bits())
        {
            j += 1;
            off += step;
        }
        let mut pushed_new = false;
        if let Some(meta) = self.space.meta_mut(b) {
            meta.scan = j as u16;
            if i < cells && !meta.has_new {
                meta.has_new = true;
                pushed_new = true;
            }
        }
        if pushed_new {
            self.blocks_with_new.push(b);
        }
        if i >= cells {
            return false;
        }
        let window = AllocCursor {
            cursor: start + i * w,
            end: start + j * w,
        };
        self.cursors[class.index() as usize] = window;
        true
    }

    /// Ends the bump window of class index `ci`.
    fn retire_window(&mut self, ci: usize) {
        self.cursors[ci] = AllocCursor::default();
    }

    /// Ends every bump window and forgets the current block of every class.
    pub(super) fn retire_all_windows(&mut self) {
        for ci in 0..NUM_SIZE_CLASSES {
            self.retire_window(ci);
            self.space.classes[ci].current = 0;
            self.space.classes[ci].next = 0;
        }
    }

    fn alloc_large<H: GcHost + ?Sized>(
        &mut self,
        host: &mut H,
        words: u32,
        init: CellInit,
        may_collect: bool,
    ) -> Result<u32, GcError> {
        let blocks = words.div_ceil(BLOCK_WORDS);
        let ran = if may_collect {
            self.collect_if_needed(host)
        } else {
            None
        };
        if let Some(cell) = self.try_alloc_large(blocks, words, init) {
            return Ok(cell);
        }
        if may_collect && ran != Some(Collection::Full) {
            self.collect(host, Collection::Full);
            if let Some(cell) = self.try_alloc_large(blocks, words, init) {
                return Ok(cell);
            }
        }
        Err(GcError::OutOfMemory)
    }

    fn try_alloc_large(&mut self, blocks: u32, words: u32, init: CellInit) -> Option<u32> {
        let b = self.space.take_run(blocks)?;
        let cell = block_start(b);
        if let Some(meta) = self.space.meta_mut(b) {
            meta.set_start(0);
        }
        self.arena.write(
            cell,
            0,
            encode_word0(
                init.shape,
                init.kind,
                CellState::New,
                LARGE_SIZE_CLASS,
                init.flags,
            ),
        );
        self.arena.write(cell, 1, encode_word1(init.proto, 0));
        self.arena.zero(cell, HEADER_WORDS, words - HEADER_WORDS);
        let bytes = u64::from(blocks) * BLOCK_BYTES;
        self.live_bytes += bytes;
        self.allocated_since_gc += bytes;
        self.space.large.push(b);
        Some(cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::block::BlockMeta;
    use crate::gc::test_host::{TestHost, gc_with_blocks, node};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn bump_allocates_consecutive_cells() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        let a = gc.alloc(&mut host, 4, node(0))?;
        let b = gc.alloc(&mut host, 3, node(0))?;
        let c = gc.alloc(&mut host, 4, node(0))?;
        assert_eq!(a, BLOCK_WORDS);
        assert_eq!(b, a + 4);
        assert_eq!(c, b + 4);
        let class = SizeClass::for_words(4).ok_or("class")?;
        assert_eq!(gc.alloc_cursor(class).cursor, c + 4);
        assert_eq!(gc.alloc_cursor(class).end, 2 * BLOCK_WORDS);
        let h = gc.header(a).ok_or("header")?;
        assert_eq!(h.state, CellState::New);
        assert_eq!(h.size_class, class.index());
        assert_eq!(gc.cell_words(a), Some(4));
        Ok(())
    }

    #[test]
    fn body_is_zeroed_and_init_applied() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        let init = CellInit::new(9)
            .with_shape(77)
            .with_proto(BLOCK_WORDS)
            .with_flags(crate::gc::header::CellFlags::EXTENSIBLE);
        let a = gc.alloc(&mut host, 10, init)?;
        let h = gc.header(a).ok_or("header")?;
        assert_eq!(
            (h.kind, h.shape, h.proto, h.storage),
            (9, 77, BLOCK_WORDS, 0)
        );
        assert!(h.flags.contains(crate::gc::header::CellFlags::EXTENSIBLE));
        for off in 2..10 {
            assert_eq!(gc.read(a, off), 0);
        }
        Ok(())
    }

    #[test]
    fn accounting_counts_windows_and_retires_tails() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        assert_eq!(gc.live_bytes(), 0);
        let _ = gc.alloc(&mut host, 4, node(0))?;
        // Exact per-bump accounting counts only the allocated cell, not the window tail.
        assert_eq!(gc.live_bytes(), 32);
        assert_eq!(gc.allocated_since_gc(), 32);
        gc.retire_all_windows();
        assert_eq!(gc.live_bytes(), 32);
        assert_eq!(gc.allocated_since_gc(), 32);
        Ok(())
    }

    #[test]
    fn only_cell_headers_are_allocated() -> TestResult {
        // One usable block.
        let (mut gc, mut host) = (gc_with_blocks(2)?, TestHost::default());
        let a = gc.alloc(&mut host, 6, node(0))?;
        // Body words that look like headers must not count.
        let forged = u64::from(CellState::Old.bits()) << crate::gc::header::STATE_SHIFT;
        gc.write_raw(a, 2, forged);
        assert!(gc.is_allocated(a));
        for off in 1..6 {
            assert!(!gc.is_allocated(a + off));
        }
        assert!(!gc.is_allocated(0));
        assert!(!gc.is_allocated(a + 6));
        assert!(!gc.is_allocated(u32::MAX - 1));
        gc.collect(&mut host, Collection::Full);
        gc.finish_sweeping(&mut host);
        assert!(!gc.is_allocated(a));
        // The released block serves a smaller class: the old offsets follow it.
        let b = gc.alloc(&mut host, 4, node(0))?;
        assert_eq!(b, a);
        let c = gc.alloc(&mut host, 4, node(0))?;
        gc.write_raw(c, 2, forged);
        assert!(!gc.is_allocated(c + 2));
        Ok(())
    }

    #[test]
    fn unswept_dead_cells_are_not_live() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        for collection in [Collection::Minor, Collection::Full] {
            let kept = gc.alloc(&mut host, 4, node(0))?;
            let dead = gc.alloc(&mut host, 4, node(0))?;
            host.roots = vec![kept];
            gc.collect(&mut host, collection);
            assert!(gc.is_allocated(dead));
            assert!(!gc.is_live(dead));
            assert!(gc.is_live(kept));
            gc.finish_sweeping(&mut host);
            assert!(!gc.is_live(dead));
            assert!(gc.is_live(kept));
        }
        Ok(())
    }

    #[test]
    fn classes_use_separate_blocks() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        let a = gc.alloc(&mut host, 4, node(0))?;
        let b = gc.alloc(&mut host, 6, node(0))?;
        assert_ne!(a >> 11, b >> 11);
        let meta = gc.block_meta(b >> 11).ok_or("meta")?;
        let class6 = SizeClass::for_words(6).ok_or("class")?;
        assert_eq!(meta.usage(), BlockUse::Small(class6.index()));
        Ok(())
    }

    #[test]
    fn fills_block_then_takes_next() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        let mut last = 0;
        for _ in 0..512 {
            last = gc.alloc_without_gc(&mut host, 4, node(0))?;
        }
        assert_eq!(last, 2 * BLOCK_WORDS - 4);
        let next = gc.alloc_without_gc(&mut host, 4, node(0))?;
        assert_eq!(next >> 11, 2);
        Ok(())
    }

    #[test]
    fn lazy_sweep_yields_runs_between_live_cells() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        let mut cells = Vec::new();
        for _ in 0..8 {
            cells.push(gc.alloc(&mut host, 4, node(0))?);
        }
        // Keep cells 0, 3 and 4. Cells 1, 2 and 5..8 die.
        host.roots = vec![cells[0], cells[3], cells[4]];
        gc.collect(&mut host, Collection::Full);
        let b = cells[0] >> 11;
        assert_eq!(
            gc.block_meta(b).map(BlockMeta::sweep_state),
            Some(SweepState::PendingFull)
        );
        // Nothing is freed until the allocator reaches the block.
        assert!(host.freed.is_empty());
        let x = gc.alloc(&mut host, 4, node(0))?;
        assert_eq!(
            gc.block_meta(b).map(BlockMeta::sweep_state),
            Some(SweepState::Swept)
        );
        assert_eq!(x, cells[1]);
        let class = SizeClass::for_words(4).ok_or("class")?;
        // The first run is cells 1..3.
        assert_eq!(gc.alloc_cursor(class).end, cells[3]);
        let y = gc.alloc(&mut host, 4, node(0))?;
        assert_eq!(y, cells[2]);
        // The next run starts after the live cell 4.
        let z = gc.alloc(&mut host, 4, node(0))?;
        assert_eq!(z, cells[5]);
        let mut freed: Vec<u32> = host.freed.iter().map(|&(c, _)| c).collect();
        freed.sort_unstable();
        assert_eq!(
            freed,
            vec![cells[1], cells[2], cells[5], cells[6], cells[7]]
        );
        Ok(())
    }

    #[test]
    fn swept_empty_block_returns_to_pool() -> TestResult {
        // One usable block.
        let (mut gc, mut host) = (gc_with_blocks(2)?, TestHost::default());
        let a = gc.alloc(&mut host, 4, node(0))?;
        gc.collect(&mut host, Collection::Full);
        gc.finish_sweeping(&mut host);
        assert_eq!(
            gc.block_meta(a >> 11).map(BlockMeta::usage),
            Some(BlockUse::Empty)
        );
        assert_eq!(host.freed, vec![(a, crate::gc::test_host::KIND_NODE)]);
        // The released block serves another size class.
        let b = gc.alloc(&mut host, 6, node(0))?;
        assert_eq!(b >> 11, a >> 11);
        assert_eq!(
            gc.block_meta(b >> 11).map(BlockMeta::usage),
            SizeClass::for_words(6).map(|c| BlockUse::Small(c.index()))
        );
        Ok(())
    }

    #[test]
    fn out_of_memory_after_retry() -> TestResult {
        // Three usable blocks of 256-word cells: 8 cells each.
        let (mut gc, mut host) = (gc_with_blocks(3)?, TestHost::default());
        for _ in 0..24 {
            let c = gc.alloc(&mut host, 256, node(0))?;
            host.roots.push(c);
        }
        let full_before = gc.stats().full_collections;
        assert_eq!(gc.alloc(&mut host, 256, node(0)), Err(GcError::OutOfMemory));
        assert!(gc.stats().full_collections > full_before);
        assert_eq!(
            gc.alloc_without_gc(&mut host, 4, node(0)),
            Err(GcError::OutOfMemory)
        );
        for &r in &host.roots {
            assert!(gc.is_allocated(r));
        }
        // Dropping a root lets the retry succeed.
        host.roots.pop();
        assert!(gc.alloc(&mut host, 256, node(0)).is_ok());
        Ok(())
    }

    #[test]
    fn large_cells_take_block_runs() -> TestResult {
        // Six usable blocks.
        let (mut gc, mut host) = (gc_with_blocks(6)?, TestHost::default());
        let big = gc.alloc(&mut host, 3 * BLOCK_WORDS - 5, node(0))?;
        host.roots.push(big);
        assert_eq!(big & (BLOCK_WORDS - 1), 0);
        assert_eq!(gc.cell_words(big), Some(3 * BLOCK_WORDS));
        let h = gc.header(big).ok_or("header")?;
        assert_eq!(h.size_class, LARGE_SIZE_CLASS);
        assert_eq!(h.state, CellState::New);
        assert_eq!(gc.live_bytes(), 3 * BLOCK_BYTES);
        let small = gc.alloc(&mut host, 257, node(0))?;
        assert_ne!(small, big);
        assert_eq!(gc.cell_words(small), Some(BLOCK_WORDS));
        host.roots = vec![small];
        gc.collect(&mut host, Collection::Full);
        // Large cells are swept at the end of the collection.
        assert!(host.freed.iter().any(|&(c, _)| c == big));
        assert!(!gc.is_allocated(big));
        assert!(gc.is_allocated(small));
        assert_eq!(gc.state(small), Some(CellState::Old));
        assert_eq!(gc.live_bytes(), BLOCK_BYTES);
        let again = gc.alloc(&mut host, 3 * BLOCK_WORDS, node(0))?;
        assert_eq!(gc.cell_words(again), Some(3 * BLOCK_WORDS));
        Ok(())
    }

    #[test]
    fn minor_gc_frees_dead_new_large_cell() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(6)?, TestHost::default());
        let old = gc.alloc(&mut host, 300, node(0))?;
        host.roots.push(old);
        gc.collect(&mut host, Collection::Minor);
        assert_eq!(gc.state(old), Some(CellState::Old));
        let young = gc.alloc(&mut host, 300, node(0))?;
        host.roots.clear();
        gc.collect(&mut host, Collection::Minor);
        // The dead Old cell survives a minor GC. The dead New cell does not.
        assert!(gc.is_allocated(old));
        assert!(!gc.is_allocated(young));
        assert_eq!(gc.live_bytes(), BLOCK_BYTES);
        gc.collect(&mut host, Collection::Full);
        assert!(!gc.is_allocated(old));
        assert_eq!(gc.live_bytes(), 0);
        Ok(())
    }

    #[test]
    fn large_cell_too_big_is_oom() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        assert_eq!(
            gc.alloc(&mut host, 5 * BLOCK_WORDS, node(0)),
            Err(GcError::OutOfMemory)
        );
        Ok(())
    }

    #[test]
    fn jit_cursor_sync() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        let class = SizeClass::for_words(8).ok_or("class")?;
        let a = gc.alloc(&mut host, 8, node(0))?;
        let window = gc.alloc_cursor(class);
        assert_eq!(window.cursor, a + 8);
        assert!(!gc.sync_alloc_cursor(class, window.cursor + 3));
        assert!(!gc.sync_alloc_cursor(class, window.end + 8));
        assert!(!gc.sync_alloc_cursor(class, a));
        assert!(gc.sync_alloc_cursor(class, window.cursor + 16));
        let b = gc.alloc(&mut host, 8, node(0))?;
        assert_eq!(b, a + 24);
        Ok(())
    }

    #[test]
    fn stress_mode_collects_every_allocation() -> TestResult {
        let (mut gc, mut host) = (gc_with_blocks(4)?, TestHost::default());
        gc.set_gc_stress(true);
        assert!(gc.gc_stress());
        for _ in 0..5 {
            let c = gc.alloc(&mut host, 4, node(0))?;
            host.roots.push(c);
        }
        assert_eq!(gc.stats().full_collections, 5);
        for &r in &host.roots {
            assert!(gc.is_allocated(r));
        }
        Ok(())
    }
}
