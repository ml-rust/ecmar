//! Block constants and per-block metadata (§5.1).

/// Words per block (16 KiB).
pub const BLOCK_WORDS: u32 = 2048;
/// `log2(BLOCK_WORDS)`. A block index is `offset >> BLOCK_SHIFT`.
pub const BLOCK_SHIFT: u32 = 11;
/// Bytes per block.
pub const BLOCK_BYTES: u64 = BLOCK_WORDS as u64 * 8;

/// Words per mark granule. Every cell starts on a granule boundary.
const GRANULE_WORDS: u32 = 2;
/// Granules per block.
const GRANULES: u32 = BLOCK_WORDS / GRANULE_WORDS;
/// `u64` words in one block's mark bitmap.
const MARK_WORDS: usize = (GRANULES / 64) as usize;

/// What a block holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockUse {
    /// Never allocated from: block 0 (the null cell) and blocks past the heap limit.
    Reserved,
    /// In the empty-block pool.
    Empty,
    /// Cells of one size class (index into the size class table).
    Small(u8),
    /// First block of a large cell spanning `blocks` blocks.
    LargeHead(u32),
    /// A later block of a large cell.
    LargeTail,
}

/// Pending sweep work for a small block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepState {
    /// No dead cells wait for reclamation.
    Swept,
    /// After a minor GC: cells still `New` are dead.
    PendingMinor,
    /// After a full GC: cells without a mark bit are dead.
    PendingFull,
}

/// Metadata for one block.
#[derive(Debug, Clone)]
pub struct BlockMeta {
    /// What the block holds.
    pub(super) usage: BlockUse,
    /// One mark bit per 2-word granule, used by full GC.
    pub(super) marks: [u64; MARK_WORDS],
    /// One bit per 2-word granule that is the header position of a cell.
    ///
    /// Set when the block is claimed for cells and reset with the metadata
    /// when the block returns to the pool.
    starts: [u64; MARK_WORDS],
    /// Pending sweep work.
    pub(super) sweep: SweepState,
    /// A free run was handed out since the last GC.
    pub(super) has_new: bool,
    /// Free cells counted by the last sweep.
    pub(super) free_cells: u16,
    /// Next cell index the free-run scan looks at.
    pub(super) scan: u16,
}

impl BlockMeta {
    /// Returns metadata for a block with the given use.
    pub(super) const fn new(usage: BlockUse) -> Self {
        Self {
            usage,
            marks: [0; MARK_WORDS],
            starts: [0; MARK_WORDS],
            sweep: SweepState::Swept,
            has_new: false,
            free_cells: 0,
            scan: 0,
        }
    }

    /// Returns what the block holds.
    pub fn usage(&self) -> BlockUse {
        self.usage
    }

    /// Returns the pending sweep state.
    pub fn sweep_state(&self) -> SweepState {
        self.sweep
    }

    /// Returns the free-cell count of the last sweep.
    pub fn free_cells(&self) -> u16 {
        self.free_cells
    }

    /// Clears every mark bit.
    pub(super) fn clear_marks(&mut self) {
        self.marks = [0; MARK_WORDS];
    }

    /// Records block-relative word `rel` as a cell header position.
    pub(super) fn set_start(&mut self, rel: u32) {
        let g = (rel & (BLOCK_WORDS - 1)) / GRANULE_WORDS;
        self.starts[(g / 64) as usize] |= 1u64 << (g % 64);
    }

    /// Returns `true` if block-relative word `rel` is a cell header position.
    #[inline]
    pub(super) fn is_start(&self, rel: u32) -> bool {
        let g = (rel & (BLOCK_WORDS - 1)) / GRANULE_WORDS;
        rel.is_multiple_of(GRANULE_WORDS)
            && self.starts[(g / 64) as usize] & (1u64 << (g % 64)) != 0
    }

    /// Returns the mark bit for the cell at block-relative word `rel`.
    pub(super) fn is_marked(&self, rel: u32) -> bool {
        let g = (rel & (BLOCK_WORDS - 1)) / GRANULE_WORDS;
        self.marks[(g / 64) as usize] & (1u64 << (g % 64)) != 0
    }

    /// Returns the mark bit for block-relative granule `g = rel / GRANULE_WORDS`.
    #[inline]
    pub(super) fn is_granule_marked(&self, g: usize) -> bool {
        self.marks
            .get(g >> 6)
            .is_some_and(|&word| word & (1u64 << (g & 63)) != 0)
    }

    /// Sets the mark bit for block-relative word `rel`. Returns `true` if it was clear.
    pub(super) fn set_mark(&mut self, rel: u32) -> bool {
        let g = (rel & (BLOCK_WORDS - 1)) / GRANULE_WORDS;
        let word = &mut self.marks[(g / 64) as usize];
        let bit = 1u64 << (g % 64);
        let was_clear = *word & bit == 0;
        *word |= bit;
        was_clear
    }
}

/// Returns the block index of a word offset.
pub const fn block_of(offset: u32) -> u32 {
    offset >> BLOCK_SHIFT
}

/// Returns the first word offset of a block.
pub const fn block_start(block: u32) -> u32 {
    block << BLOCK_SHIFT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_bits_per_granule() {
        let mut meta = BlockMeta::new(BlockUse::Small(0));
        assert!(!meta.is_marked(0));
        assert!(meta.set_mark(0));
        assert!(!meta.set_mark(0));
        assert!(meta.is_marked(0));
        assert!(!meta.is_marked(2));
        assert!(meta.set_mark(2046));
        assert!(meta.is_marked(2046));
        assert!(meta.set_mark(130));
        assert!(meta.is_marked(130));
        assert!(!meta.is_marked(128));
        meta.clear_marks();
        assert!(!meta.is_marked(0));
        assert!(!meta.is_marked(2046));
        assert!(!meta.is_marked(130));
    }

    #[test]
    fn block_math() {
        assert_eq!(block_of(0), 0);
        assert_eq!(block_of(2047), 0);
        assert_eq!(block_of(2048), 1);
        assert_eq!(block_start(3), 6144);
        assert_eq!(BLOCK_BYTES, 16 * 1024);
        assert_eq!(1u32 << BLOCK_SHIFT, BLOCK_WORDS);
    }
}
