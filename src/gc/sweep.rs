//! Sweeping: lazy for small blocks, eager for large cells.
//!
//! After a minor GC, a small cell still in state `New` is dead. After a full
//! GC, a cell without a mark bit is dead. The sweeper calls
//! [`GcHost::cell_freed`] for each dead cell that the host asks about
//! ([`GcHost::needs_free_callback`]) and clears its header.

use super::arena::Arena;
#[cfg(any(feature = "ic-check", feature = "gc-poison"))]
use super::block::BLOCK_WORDS;
use super::block::{BlockUse, SweepState, block_start};
use super::collector::Gc;
#[cfg(feature = "gc-poison")]
use super::header::KIND_SHIFT;
use super::header::{CellState, HEADER_WORDS, word0_flags, word0_kind, word0_state_bits};
use super::policy::Collection;
use super::size_class::SizeClass;
use super::stats::GcStats;
use super::trace::GcHost;

/// Number of newly emptied 16 KiB blocks kept warm (2 MiB) instead of calling `MADV_DONTNEED`.
#[cfg(not(feature = "gc-poison"))]
const WARM_EMPTY_RESERVE_BLOCKS: u32 = 128;

/// Poison pattern written to freed cell payload words under `ic-check` or `gc-poison`.
#[cfg(any(feature = "ic-check", feature = "gc-poison"))]
const POISON_WORD: u64 = 0xDEAD_BEEF_DEAD_C0DE;

/// Reports the dead cell at `cell` if the host needs it, then clears its header.
#[inline]
fn release_cell<H: GcHost + ?Sized>(
    arena: &mut Arena,
    stats: &mut GcStats,
    host: &mut H,
    cell: u32,
    word0: u64,
    #[cfg(any(feature = "ic-check", feature = "gc-poison"))] words: u32,
) {
    let kind = word0_kind(word0);
    let flags = word0_flags(word0);
    if host.needs_free_callback(kind, flags) {
        let payload_word = arena.read(cell, HEADER_WORDS);
        host.cell_freed(cell, kind, flags, payload_word);
    }
    #[cfg(feature = "gc-poison")]
    arena.write(cell, 0, u64::from(kind) << KIND_SHIFT);
    #[cfg(not(feature = "gc-poison"))]
    {
        arena.write(cell, 0, 0);
        arena.write(cell, 1, 0);
    }
    #[cfg(any(feature = "ic-check", feature = "gc-poison"))]
    for off in 1..words.min(4096) {
        arena.write(cell, off, POISON_WORD);
    }
    stats.cells_freed += 1;
}

impl Gc {
    /// Sweeps small block `b` if it has pending sweep work.
    ///
    /// A block left with no live cell returns to the empty pool.
    pub(super) fn sweep_block<H: GcHost + ?Sized>(&mut self, host: &mut H, b: u32) {
        let Some(meta) = self.space.metas.get(b as usize) else {
            return;
        };
        let BlockUse::Small(ci) = meta.usage else {
            return;
        };
        let mode = meta.sweep;
        if mode == SweepState::Swept {
            return;
        }
        let Some(class) = SizeClass::from_index(ci) else {
            return;
        };
        let w = class.words();
        let cells = class.cells_per_block();
        let start = block_start(b);
        let mut free = 0u32;
        match mode {
            SweepState::PendingMinor => {
                let mut cell = start;
                for _ in 0..cells {
                    let word0 = self.arena.read(cell, 0);
                    let state = word0_state_bits(word0);
                    if state == CellState::Free.bits() {
                        free += 1;
                    } else if state == CellState::New.bits() {
                        release_cell(
                            &mut self.arena,
                            &mut self.stats,
                            host,
                            cell,
                            word0,
                            #[cfg(any(feature = "ic-check", feature = "gc-poison"))]
                            w,
                        );
                        free += 1;
                    }
                    cell += w;
                }
            }
            SweepState::PendingFull => {
                let dg = (w / 2) as usize;
                let mut g = 0usize;
                let mut cell = start;
                for _ in 0..cells {
                    let word0 = self.arena.read(cell, 0);
                    if word0_state_bits(word0) == CellState::Free.bits() {
                        free += 1;
                    } else if !meta.is_granule_marked(g) {
                        release_cell(
                            &mut self.arena,
                            &mut self.stats,
                            host,
                            cell,
                            word0,
                            #[cfg(any(feature = "ic-check", feature = "gc-poison"))]
                            w,
                        );
                        free += 1;
                    }
                    cell += w;
                    g += dg;
                }
            }
            SweepState::Swept => {}
        }
        if free == cells {
            self.space.release_run(b, 1);
            if mode == SweepState::PendingFull {
                self.pending_os_release.push((b, 1));
            }
        } else if let Some(meta) = self.space.meta_mut(b) {
            meta.sweep = SweepState::Swept;
            meta.free_cells = free as u16;
            meta.scan = 0;
        }
    }

    /// Sweeps every small block with pending work and drops released blocks
    /// from the class lists.
    ///
    /// Each collection runs this first, so it starts from an exact heap.
    pub fn finish_sweeping<H: GcHost + ?Sized>(&mut self, host: &mut H) {
        let mut pending = std::mem::take(&mut self.pending_sweep);
        if pending.is_empty() {
            self.pending_sweep = pending;
            return;
        }
        for &b in &pending {
            let needs_sweep = self.space.meta(b).is_some_and(|m| {
                matches!(m.usage, BlockUse::Small(_)) && m.sweep != SweepState::Swept
            });
            if needs_sweep {
                self.sweep_block(host, b);
            }
        }
        pending.clear();
        self.pending_sweep = pending;
        let metas = &self.space.metas;
        for (ci, list) in self.space.classes.iter_mut().enumerate() {
            list.blocks.retain(|&b| {
                metas
                    .get(b as usize)
                    .is_some_and(|m| m.usage == BlockUse::Small(ci as u8))
            });
            list.next = 0;
        }
        self.flush_os_release();
    }

    /// Coalesces newly emptied full-GC blocks into contiguous runs, keeps
    /// [`WARM_EMPTY_RESERVE_BLOCKS`] untouched for upcoming allocations, and
    /// releases each remaining run with one `madvise` call.
    pub(super) fn flush_os_release(&mut self) {
        if self.pending_os_release.is_empty() {
            return;
        }
        #[cfg(feature = "gc-poison")]
        {
            self.pending_os_release.clear();
        }
        #[cfg(not(feature = "gc-poison"))]
        {
            let mut ranges = std::mem::take(&mut self.pending_os_release);
            ranges.sort_unstable_by_key(|&(start, _)| start);
            let mut skip = WARM_EMPTY_RESERVE_BLOCKS;
            let mut run_start = 0u32;
            let mut run_len = 0u32;
            for &(start, count) in &ranges {
                let end = start.saturating_add(count);
                for b in start..end {
                    let is_empty = self
                        .space
                        .meta(b)
                        .is_some_and(|m| m.usage == BlockUse::Empty);
                    if !is_empty {
                        if run_len > 0 {
                            self.arena.release_blocks_to_os(run_start, run_len);
                            run_len = 0;
                        }
                        continue;
                    }
                    if run_len > 0 && b < run_start.saturating_add(run_len) {
                        continue;
                    }
                    if skip > 0 {
                        skip -= 1;
                        continue;
                    }
                    if run_len == 0 {
                        run_start = b;
                        run_len = 1;
                    } else if b == run_start.saturating_add(run_len) {
                        run_len += 1;
                    } else {
                        self.arena.release_blocks_to_os(run_start, run_len);
                        run_start = b;
                        run_len = 1;
                    }
                }
            }
            if run_len > 0 {
                self.arena.release_blocks_to_os(run_start, run_len);
            }
            ranges.clear();
            self.pending_os_release = ranges;
        }
    }

    /// Frees dead large cells at the end of a collection.
    pub(super) fn sweep_large<H: GcHost + ?Sized>(&mut self, host: &mut H, collection: Collection) {
        let mut i = 0;
        while let Some(&b) = self.space.large.get(i) {
            let cell = block_start(b);
            let Some(meta) = self.space.meta(b) else {
                self.space.large.swap_remove(i);
                continue;
            };
            let BlockUse::LargeHead(blocks) = meta.usage else {
                self.space.large.swap_remove(i);
                continue;
            };
            let word0 = self.arena.read(cell, 0);
            let dead = match collection {
                Collection::Minor => word0_state_bits(word0) == CellState::New.bits(),
                Collection::Full => !meta.is_marked(0),
            };
            if dead {
                release_cell(
                    &mut self.arena,
                    &mut self.stats,
                    host,
                    cell,
                    word0,
                    #[cfg(any(feature = "ic-check", feature = "gc-poison"))]
                    blocks.saturating_mul(BLOCK_WORDS),
                );
                self.space.release_run(b, blocks);
                if collection == Collection::Full {
                    self.pending_os_release.push((b, blocks));
                }
                self.space.large.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if collection == Collection::Full {
            self.flush_os_release();
        }
    }
}
