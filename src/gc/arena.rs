//! Masked word arena (§3.1).
//!
//! One `Box<[u64]>` with a power-of-two length. It never grows or moves.
//! A handle is the `u32` word offset of a cell header. Offset 0 is the null
//! cell. Every access masks the index, so a corrupt handle stays inside the
//! arena.

use super::block::BLOCK_WORDS;
use super::error::GcError;
use super::header::{CellState, word0_state_bits, word0_with_state};

/// Largest arena length in words (2³² words = 32 GiB).
pub const MAX_ARENA_WORDS: u64 = 1 << 32;

/// Smallest arena length in words: the reserved block plus one usable block.
pub const MIN_ARENA_WORDS: u64 = 2 * BLOCK_WORDS as u64;

/// Fixed-size word arena.
pub struct Arena {
    words: Box<[u64]>,
    mask: u32,
}

impl std::fmt::Debug for Arena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena")
            .field("len_words", &self.len_words())
            .field("mask", &self.mask)
            .finish()
    }
}

/// Returns the arena length in words for a heap limit.
///
/// The length is `max_heap_bytes / 8` rounded up to a power of two, at least
/// [`MIN_ARENA_WORDS`].
pub fn arena_words_for(max_heap_bytes: u64) -> Result<u64, GcError> {
    let words = max_heap_bytes.div_ceil(8).max(MIN_ARENA_WORDS);
    let rounded = words
        .checked_next_power_of_two()
        .filter(|&w| w <= MAX_ARENA_WORDS)
        .ok_or(GcError::ArenaTooLarge {
            requested_bytes: max_heap_bytes,
        })?;
    Ok(rounded)
}

impl Arena {
    /// Allocates a zeroed arena sized for `max_heap_bytes`.
    ///
    /// The zeroed allocation comes from `calloc`, so pages commit on first touch.
    pub fn new(max_heap_bytes: u64) -> Result<Self, GcError> {
        let words = arena_words_for(max_heap_bytes)?;
        let len = usize::try_from(words).map_err(|_| GcError::ArenaTooLarge {
            requested_bytes: max_heap_bytes,
        })?;
        let mask = u32::try_from(words - 1).map_err(|_| GcError::ArenaTooLarge {
            requested_bytes: max_heap_bytes,
        })?;
        Ok(Self {
            words: vec![0u64; len].into_boxed_slice(),
            mask,
        })
    }

    /// Returns the arena length in words.
    #[inline]
    pub fn len_words(&self) -> u64 {
        u64::from(self.mask) + 1
    }

    /// Returns the index mask (`len_words - 1`).
    #[inline]
    pub fn mask(&self) -> u32 {
        self.mask
    }

    /// Returns the arena base address for JIT code.
    ///
    /// The address stays valid for the arena's lifetime because it never moves.
    #[inline]
    pub fn base_ptr(&self) -> *const u64 {
        self.words.as_ptr()
    }

    /// Returns a mutable arena base address for JIT code.
    ///
    /// The address stays valid for the arena's lifetime because it never moves.
    #[inline]
    pub fn base_ptr_mut(&mut self) -> *mut u64 {
        self.words.as_mut_ptr()
    }

    #[inline]
    fn index(&self, cell: u32, off: u32) -> usize {
        (cell.wrapping_add(off) & self.mask) as usize
    }

    /// Reads word `off` of the cell at `cell`.
    #[inline]
    pub fn read(&self, cell: u32, off: u32) -> u64 {
        self.words[self.index(cell, off)]
    }

    /// Reads the low 32 bits of word `off` as a handle.
    #[inline]
    pub fn read_handle(&self, cell: u32, off: u32) -> u32 {
        self.read(cell, off) as u32
    }

    /// Writes word `off` of the cell at `cell` without a write barrier.
    #[inline]
    pub(super) fn write(&mut self, cell: u32, off: u32, bits: u64) {
        let i = self.index(cell, off);
        self.words[i] = bits;
    }

    /// Returns a contiguous slice of `len` words starting at word `off` of `cell`.
    #[inline]
    pub fn slice(&self, cell: u32, off: u32, len: u32) -> &[u64] {
        let start = self.index(cell, off);
        let end = start.saturating_add(len as usize).min(self.words.len());
        &self.words[start..end]
    }

    /// Returns a mutable contiguous slice of `len` words starting at word `off` of `cell`.
    #[inline]
    pub fn slice_mut(&mut self, cell: u32, off: u32, len: u32) -> &mut [u64] {
        let start = self.index(cell, off);
        let end = start.saturating_add(len as usize).min(self.words.len());
        &mut self.words[start..end]
    }

    /// Zeroes `count` words starting at word `off` of `cell`.
    pub(super) fn zero(&mut self, cell: u32, off: u32, count: u32) {
        for k in 0..count {
            self.write(cell, off.wrapping_add(k), 0);
        }
    }

    /// Returns the raw state byte of the cell header.
    #[inline]
    pub fn state_bits(&self, cell: u32) -> u8 {
        word0_state_bits(self.read(cell, 0))
    }

    /// Returns the GC state of the cell, or `None` for an unknown byte.
    #[inline]
    pub fn state(&self, cell: u32) -> Option<CellState> {
        CellState::from_bits(self.state_bits(cell))
    }

    /// Sets the GC state of the cell.
    #[inline]
    pub(super) fn set_state(&mut self, cell: u32, state: CellState) {
        let w0 = self.read(cell, 0);
        self.write(cell, 0, word0_with_state(w0, state));
    }

    /// Advises the OS that the backing pages of `count_blocks` empty blocks
    /// starting at `start_block` are no longer needed and may be discarded.
    ///
    /// Rounds the start address up and the end address down to the OS page size
    /// so no byte outside the released blocks is ever touched.
    #[cfg(all(unix, feature = "jit"))]
    #[cfg_attr(feature = "gc-poison", allow(dead_code))]
    pub(super) fn release_blocks_to_os(&mut self, start_block: u32, count_blocks: u32) {
        if count_blocks == 0 {
            return;
        }
        let start_word = u64::from(start_block) * u64::from(BLOCK_WORDS);
        let end_word = start_word.saturating_add(u64::from(count_blocks) * u64::from(BLOCK_WORDS));
        if end_word > self.len_words() {
            return;
        }
        let page_size = os_page_size();
        let base = self.words.as_mut_ptr() as usize;
        let byte_start = base.saturating_add((start_word * 8) as usize);
        let byte_end = base.saturating_add((end_word * 8) as usize);
        let aligned_start = byte_start.saturating_add(page_size - 1) & !(page_size - 1);
        let aligned_end = byte_end & !(page_size - 1);
        if aligned_end <= aligned_start {
            return;
        }
        // SAFETY: `[aligned_start, aligned_end)` lies strictly within the
        // heap-allocated `self.words` buffer, is OS page-aligned on both ends,
        // and covers only blocks that the collector has fully released to Empty.
        // `MADV_DONTNEED` resets anonymous pages to zero on next access without
        // unmapping or invalidating `self.words`.
        #[allow(unsafe_code)]
        unsafe {
            let _ = libc::madvise(
                aligned_start as *mut libc::c_void,
                aligned_end - aligned_start,
                libc::MADV_DONTNEED,
            );
        }
    }

    /// No-op on non-Unix targets or builds without `libc` (`jit` feature).
    #[cfg(not(all(unix, feature = "jit")))]
    #[cfg_attr(feature = "gc-poison", allow(dead_code))]
    #[inline]
    pub(super) fn release_blocks_to_os(&mut self, _start_block: u32, _count_blocks: u32) {}
}

#[cfg(all(unix, feature = "jit"))]
#[cfg_attr(feature = "gc-poison", allow(dead_code))]
fn os_page_size() -> usize {
    static PAGE_SIZE: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is async-signal-safe and has no preconditions.
        #[allow(unsafe_code)]
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if ps > 0 && (ps as usize).is_power_of_two() {
            ps as usize
        } else {
            4096
        }
    });
    *PAGE_SIZE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_rounds_up_to_power_of_two() -> Result<(), GcError> {
        assert_eq!(arena_words_for(0)?, MIN_ARENA_WORDS);
        assert_eq!(arena_words_for(16 * 1024 * 1024)?, 2 * 1024 * 1024);
        assert_eq!(arena_words_for(16 * 1024 * 1024 + 1)?, 4 * 1024 * 1024);
        assert_eq!(arena_words_for(20 * 1024 * 1024)?, 4 * 1024 * 1024);
        assert_eq!(arena_words_for(32 << 30)?, MAX_ARENA_WORDS);
        assert!(matches!(
            arena_words_for((32 << 30) + 1),
            Err(GcError::ArenaTooLarge { .. })
        ));
        Ok(())
    }

    #[test]
    fn masked_access_stays_inside() -> Result<(), GcError> {
        let mut arena = Arena::new(64 * 1024)?;
        assert_eq!(arena.len_words(), 8192);
        assert_eq!(arena.mask(), 8191);
        arena.write(10, 2, 77);
        assert_eq!(arena.read(12, 0), 77);
        // A handle past the end wraps onto the same word.
        assert_eq!(arena.read(10 + 8192, 2), 77);
        assert_eq!(arena.read(u32::MAX, 13), 77);
        assert_eq!(arena.read_handle(12, 0), 77);
        arena.zero(10, 2, 1);
        assert_eq!(arena.read(12, 0), 0);
        assert!(!arena.base_ptr().is_null());
        Ok(())
    }

    #[test]
    fn state_byte_access() -> Result<(), GcError> {
        let mut arena = Arena::new(0)?;
        assert_eq!(arena.state(100), Some(CellState::Free));
        arena.write(100, 0, 0xabcd);
        arena.set_state(100, CellState::Old);
        assert_eq!(arena.state(100), Some(CellState::Old));
        assert_eq!(arena.read(100, 0) & 0xffff, 0xabcd);
        Ok(())
    }
}
