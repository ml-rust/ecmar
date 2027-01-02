//! Block space: metadata table, empty-block run allocator and per-class block lists.

use super::arena::Arena;
use super::block::{
    BLOCK_BYTES, BLOCK_SHIFT, BLOCK_WORDS, BlockMeta, BlockUse, SweepState, block_of,
};
use super::header::CellState;
use super::size_class::{NUM_SIZE_CLASSES, SizeClass};

/// Blocks a size class allocates from, with the step-3 scan position.
#[derive(Debug, Clone, Default)]
pub(super) struct ClassBlocks {
    /// Blocks holding cells of this class.
    pub(super) blocks: Vec<u32>,
    /// Index of the next block to try for free cells.
    pub(super) next: usize,
    /// Block of the current free run, or 0 for none.
    pub(super) current: u32,
}

/// Validated location of a live-looking cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CellInfo {
    /// Block index of the header.
    pub(super) block: u32,
    /// Header offset relative to the block start.
    pub(super) rel: u32,
    /// Accounted size in bytes.
    pub(super) bytes: u64,
}

/// Block metadata and block-level allocation.
#[derive(Debug)]
pub(super) struct Space {
    /// Metadata indexed by `offset >> 11`, grown lazily as blocks are claimed.
    /// Blocks at index `>= metas.len()` within `1..usable_end` are implicitly `Empty`.
    pub(super) metas: Vec<BlockMeta>,
    /// Total number of blocks in the backing arena.
    pub(super) total_blocks: u32,
    /// One past the last block the heap limit allows.
    pub(super) usable_end: u32,
    /// Blocks currently in the empty pool.
    pub(super) empty_count: u32,
    /// Lower-bound hint for first-fit single-block allocation.
    first_empty_hint: u32,
    /// Per-class block lists.
    pub(super) classes: [ClassBlocks; NUM_SIZE_CLASSES],
    /// Head blocks of large cells.
    pub(super) large: Vec<u32>,
}

impl Space {
    /// Creates the block table for `arena` with at most `max_heap_bytes` of usable blocks.
    ///
    /// Block 0 holds the null cell and is never allocated. Metadata for blocks
    /// `1..usable_end` is allocated lazily on first claim.
    pub(super) fn new(arena: &Arena, max_heap_bytes: u64) -> Self {
        let total_blocks = (arena.len_words() >> BLOCK_SHIFT) as u32;
        let limit = max_heap_bytes.div_ceil(BLOCK_BYTES).max(1);
        let usable_end = u64::from(total_blocks).min(limit.saturating_add(1)) as u32;
        let metas = vec![BlockMeta::new(BlockUse::Reserved)];
        Self {
            metas,
            total_blocks,
            usable_end,
            empty_count: usable_end.saturating_sub(1),
            first_empty_hint: 1,
            classes: std::array::from_fn(|_| ClassBlocks::default()),
            large: Vec::new(),
        }
    }

    /// Returns the metadata of block `b`.
    #[inline]
    pub(super) fn meta(&self, b: u32) -> Option<&BlockMeta> {
        self.metas.get(b as usize)
    }

    /// Returns the metadata of block `b` for modification.
    #[inline]
    pub(super) fn meta_mut(&mut self, b: u32) -> Option<&mut BlockMeta> {
        self.metas.get_mut(b as usize)
    }

    /// Takes the lowest-index empty block from the pool (first fit), keeping
    /// touched arena pages packed at the front of the address space.
    pub(super) fn take_block(&mut self, usage: BlockUse) -> Option<u32> {
        if self.empty_count == 0 {
            return None;
        }
        let start = self.first_empty_hint.max(1);
        for b in start..self.usable_end {
            if self.is_empty_block(b) {
                self.first_empty_hint = b.saturating_add(1);
                self.claim(b, usage);
                return Some(b);
            }
        }
        None
    }

    /// Takes `count` contiguous empty blocks (first fit). Returns the first block.
    pub(super) fn take_run(&mut self, count: u32) -> Option<u32> {
        if count == 0 || self.empty_count < count {
            return None;
        }
        let mut start = 1u32;
        while start.checked_add(count)? <= self.usable_end {
            let mut len = 0;
            while len < count && self.is_empty_block(start + len) {
                len += 1;
            }
            if len == count {
                self.claim(start, BlockUse::LargeHead(count));
                for b in start + 1..start + count {
                    self.claim(b, BlockUse::LargeTail);
                }
                return Some(start);
            }
            start += len + 1;
        }
        None
    }

    /// Returns `count` blocks starting at `start` to the empty pool.
    pub(super) fn release_run(&mut self, start: u32, count: u32) {
        let mut released_any = false;
        for b in start..start.saturating_add(count) {
            if let Some(meta) = self.meta_mut(b)
                && !matches!(meta.usage, BlockUse::Empty | BlockUse::Reserved)
            {
                *meta = BlockMeta::new(BlockUse::Empty);
                self.empty_count += 1;
                released_any = true;
            }
        }
        if released_any && start >= 1 {
            self.first_empty_hint = self.first_empty_hint.min(start);
        }
    }

    fn is_empty_block(&self, b: u32) -> bool {
        if b == 0 || b >= self.usable_end {
            return false;
        }
        self.meta(b).is_none_or(|m| m.usage == BlockUse::Empty)
    }

    fn claim(&mut self, b: u32, usage: BlockUse) {
        if b == 0 || b >= self.usable_end {
            return;
        }
        let idx = b as usize;
        if idx >= self.metas.len() {
            self.metas
                .resize_with(idx + 1, || BlockMeta::new(BlockUse::Empty));
        }
        if let Some(meta) = self.metas.get_mut(idx) {
            *meta = BlockMeta::new(usage);
            self.empty_count -= 1;
        }
    }

    /// Returns `true` if `cell` is the header offset of an allocated cell.
    ///
    /// Exact: offsets inside a cell, past the arena or in a block without
    /// cells have no start bit. A freed cell reads state `Free`. The check
    /// costs one metadata bit test and one header read.
    #[inline]
    pub(super) fn is_allocated(&self, arena: &Arena, cell: u32) -> bool {
        self.meta(block_of(cell))
            .is_some_and(|m| m.is_start(cell & (BLOCK_WORDS - 1)))
            && arena.state_bits(cell) != CellState::Free.bits()
    }

    /// Returns `true` if the last collection found the allocated `cell` dead and
    /// its block is still unswept. Applies the test of the sweeper.
    #[inline]
    pub(super) fn is_pending_dead(&self, arena: &Arena, cell: u32) -> bool {
        self.meta(block_of(cell)).is_some_and(|m| match m.sweep {
            SweepState::Swept => false,
            SweepState::PendingMinor => arena.state_bits(cell) == CellState::New.bits(),
            SweepState::PendingFull => !m.is_marked(cell & (BLOCK_WORDS - 1)),
        })
    }

    /// Returns `true` if `cell` is the header offset of an allocated cell that the last
    /// collection did not find dead.
    ///
    /// Performs a single metadata lookup and checks the start bit before touching `arena`.
    #[inline]
    pub(super) fn is_live(&self, arena: &Arena, cell: u32) -> bool {
        let rel = cell & (BLOCK_WORDS - 1);
        let Some(m) = self.meta(block_of(cell)) else {
            return false;
        };
        if !m.is_start(rel) {
            return false;
        }
        let state = arena.state_bits(cell);
        if state == CellState::Free.bits() {
            return false;
        }
        match m.sweep {
            SweepState::Swept => true,
            SweepState::PendingMinor => state != CellState::New.bits(),
            SweepState::PendingFull => m.is_marked(rel),
        }
    }

    /// Returns the location and size of the allocated cell at `cell`.
    pub(super) fn cell_info(&self, arena: &Arena, cell: u32) -> Option<CellInfo> {
        let block = block_of(cell);
        let rel = cell & (BLOCK_WORDS - 1);
        let meta = self.meta(block)?;
        if !meta.is_start(rel) || arena.state_bits(cell) == CellState::Free.bits() {
            return None;
        }
        let bytes = match meta.usage {
            BlockUse::Small(c) => SizeClass::from_index(c)?.bytes(),
            BlockUse::LargeHead(n) => u64::from(n) * BLOCK_BYTES,
            BlockUse::Reserved | BlockUse::Empty | BlockUse::LargeTail => return None,
        };
        Some(CellInfo { block, rel, bytes })
    }

    /// Finds the live cell containing `word_offset` (0-based 8-byte word index in `arena`).
    ///
    /// Supports both exact header offsets and interior pointers inside small or large cells.
    pub(super) fn find_cell_containing(&self, arena: &Arena, word_offset: u32) -> Option<u32> {
        let block = block_of(word_offset);
        let rel = word_offset & (BLOCK_WORDS - 1);
        let meta = self.meta(block)?;
        let cell = match meta.usage {
            BlockUse::Small(c) => {
                let size_words = (SizeClass::from_index(c)?.bytes() / 8) as u32;
                let start = (rel / size_words) * size_words;
                if !meta.is_start(start) {
                    return None;
                }
                block * BLOCK_WORDS + start
            }
            BlockUse::LargeHead(_) => {
                if !meta.is_start(0) {
                    return None;
                }
                block * BLOCK_WORDS
            }
            BlockUse::LargeTail => {
                let mut b = block.checked_sub(1)?;
                loop {
                    let m = self.meta(b)?;
                    match m.usage {
                        BlockUse::LargeTail => b = b.checked_sub(1)?,
                        BlockUse::LargeHead(_) => {
                            if !m.is_start(0) {
                                return None;
                            }
                            break b * BLOCK_WORDS;
                        }
                        BlockUse::Reserved | BlockUse::Empty | BlockUse::Small(_) => {
                            return None;
                        }
                    }
                }
            }
            BlockUse::Reserved | BlockUse::Empty => return None,
        };
        if arena.state_bits(cell) != CellState::Free.bits() && !self.is_pending_dead(arena, cell) {
            Some(cell)
        } else {
            None
        }
    }

    /// Returns `true` if the full-GC mark bit of `cell` is set.
    pub(super) fn is_marked(&self, arena: &Arena, cell: u32) -> bool {
        self.cell_info(arena, cell)
            .and_then(|info| self.meta(info.block).map(|m| m.is_marked(info.rel)))
            .unwrap_or(false)
    }

    /// Clears mark bits of every block that holds cells.
    pub(super) fn clear_all_marks(&mut self) {
        for meta in &mut self.metas {
            if matches!(meta.usage, BlockUse::Small(_) | BlockUse::LargeHead(_)) {
                meta.clear_marks();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::error::GcError;

    fn space(blocks: u64) -> Result<(Arena, Space), GcError> {
        let bytes = blocks * BLOCK_BYTES;
        let arena = Arena::new(bytes)?;
        let space = Space::new(&arena, bytes);
        Ok((arena, space))
    }

    #[test]
    fn usable_blocks_follow_limit() -> Result<(), GcError> {
        // 5 blocks of limit in an 8-block arena: block 0 reserved, 1..=5 usable.
        let (_, s) = space(5)?;
        assert_eq!(s.total_blocks, 8);
        assert_eq!(s.metas.len(), 1);
        assert_eq!(s.usable_end, 6);
        assert_eq!(s.empty_count, 5);
        assert_eq!(s.metas[0].usage, BlockUse::Reserved);
        assert!(!s.is_empty_block(6));
        // A power-of-two limit loses one block to the null cell.
        let (_, s) = space(8)?;
        assert_eq!(s.usable_end, 8);
        assert_eq!(s.empty_count, 7);
        Ok(())
    }

    #[test]
    fn single_blocks_next_fit_and_release() -> Result<(), GcError> {
        let (_, mut s) = space(5)?;
        assert_eq!(s.take_block(BlockUse::Small(0)), Some(1));
        assert_eq!(s.take_block(BlockUse::Small(0)), Some(2));
        assert_eq!(s.take_block(BlockUse::Small(1)), Some(3));
        assert_eq!(s.take_block(BlockUse::Small(1)), Some(4));
        assert_eq!(s.take_block(BlockUse::Small(1)), Some(5));
        assert_eq!(s.take_block(BlockUse::Small(1)), None);
        s.release_run(2, 1);
        assert_eq!(s.empty_count, 1);
        assert_eq!(s.take_block(BlockUse::Small(2)), Some(2));
        assert_eq!(s.metas[2].usage, BlockUse::Small(2));
        // Releasing twice counts once.
        s.release_run(3, 1);
        s.release_run(3, 1);
        assert_eq!(s.empty_count, 1);
        Ok(())
    }

    #[test]
    fn contiguous_runs() -> Result<(), GcError> {
        let (_, mut s) = space(6)?;
        assert_eq!(s.take_block(BlockUse::Small(0)), Some(1));
        assert_eq!(s.take_block(BlockUse::Small(0)), Some(2));
        assert_eq!(s.take_block(BlockUse::Small(0)), Some(3));
        s.release_run(2, 1);
        // Blocks 2, 4, 5, 6 are empty. A 3-run must skip the hole at 2.
        assert_eq!(s.take_run(3), Some(4));
        assert_eq!(s.metas[4].usage, BlockUse::LargeHead(3));
        assert_eq!(s.metas[5].usage, BlockUse::LargeTail);
        assert_eq!(s.metas[6].usage, BlockUse::LargeTail);
        assert_eq!(s.take_run(2), None);
        assert_eq!(s.take_run(1), Some(2));
        s.release_run(4, 3);
        assert_eq!(s.empty_count, 3);
        assert_eq!(s.take_run(3), Some(4));
        assert_eq!(s.take_run(0), None);
        Ok(())
    }

    #[test]
    fn fragmentation_blocks_large_runs() -> Result<(), GcError> {
        let (_, mut s) = space(5)?;
        for _ in 0..5 {
            assert!(s.take_block(BlockUse::Small(0)).is_some());
        }
        s.release_run(1, 1);
        s.release_run(3, 1);
        s.release_run(5, 1);
        assert_eq!(s.empty_count, 3);
        assert_eq!(s.take_run(2), None);
        Ok(())
    }
}
