//! Test host with node, value, weak and ephemeron cells.

use super::arena::Arena;
use super::block::BLOCK_BYTES;
use super::collector::{CellInit, Gc, GcConfig};
use super::error::GcError;
use super::header::{CellFlags, word0_shape};
use super::policy::Collection;
use super::trace::{GcHost, Tracer, WeakSweep, WeakView};

/// `shape` = slot count. Words 2.. hold raw `u32` handles.
pub const KIND_NODE: u8 = 1;
/// `shape` = slot count. Words 2.. hold NaN-boxed values.
pub const KIND_VALUES: u8 = 2;
/// Word 2 holds a weak target handle.
pub const KIND_WEAK: u8 = 3;
/// Word 2 holds a key handle, word 3 a value handle (ephemeron).
pub const KIND_EPHEMERON: u8 = 4;

/// Host that records frees, traces and weak clears.
#[derive(Debug, Default)]
pub struct TestHost {
    pub roots: Vec<u32>,
    pub freed: Vec<(u32, u8)>,
    pub traced: Vec<u32>,
    pub weak_cells: Vec<u32>,
    pub ephemerons: Vec<u32>,
    pub cleared: Vec<u32>,
}

impl GcHost for TestHost {
    fn trace_roots(&mut self, _arena: &Arena, tracer: &mut Tracer<'_>) {
        for &r in &self.roots {
            tracer.edge(r);
        }
    }

    fn trace_cell(&mut self, arena: &Arena, cell: u32, kind: u8, tracer: &mut Tracer<'_>) {
        self.traced.push(cell);
        let minor = tracer.collection() == Collection::Minor;
        match kind {
            KIND_NODE => {
                let n = word0_shape(arena.read(cell, 0));
                for i in 0..n {
                    tracer.edge(arena.read_handle(cell, 2 + i));
                }
            }
            KIND_VALUES => {
                let n = word0_shape(arena.read(cell, 0));
                tracer.values(arena, cell, 2, n);
            }
            KIND_WEAK if minor => tracer.edge(arena.read_handle(cell, 2)),
            KIND_EPHEMERON if minor => {
                tracer.edge(arena.read_handle(cell, 2));
                tracer.edge(arena.read_handle(cell, 3));
            }
            _ => {}
        }
    }

    fn trace_ephemerons(&mut self, weak: &WeakView<'_>, tracer: &mut Tracer<'_>) {
        for &e in &self.ephemerons {
            let key = weak.arena().read_handle(e, 2);
            let value = weak.arena().read_handle(e, 3);
            if weak.is_live(e) && weak.is_live(key) && !weak.is_live(value) {
                tracer.edge(value);
            }
        }
    }

    fn sweep_weak(&mut self, weak: &mut WeakSweep<'_>) {
        for &w in &self.weak_cells {
            let target = weak.arena().read_handle(w, 2);
            if weak.is_live(w) && target != 0 && !weak.is_live(target) {
                weak.clear_word(w, 2, 0);
                self.cleared.push(w);
            }
        }
        for &e in &self.ephemerons {
            let key = weak.arena().read_handle(e, 2);
            if weak.is_live(e) && key != 0 && !weak.is_live(key) {
                weak.clear_word(e, 2, 0);
                weak.clear_word(e, 3, 0);
                self.cleared.push(e);
            }
        }
    }

    fn cell_freed(&mut self, cell: u32, kind: u8, _flags: CellFlags, _payload_word: u64) {
        self.freed.push((cell, kind));
        self.weak_cells.retain(|&w| w != cell);
        self.ephemerons.retain(|&e| e != cell);
    }
}

/// Returns an init for a node cell with `slots` handle slots.
pub fn node(slots: u32) -> CellInit {
    CellInit::new(KIND_NODE).with_shape(slots)
}

/// Returns a collector whose heap limit is `blocks` blocks.
///
/// Usable blocks: `blocks`, or `blocks - 1` when `blocks` is a power of two.
pub fn gc_with_blocks(blocks: u64) -> Result<Gc, GcError> {
    Gc::new(GcConfig::new(blocks * BLOCK_BYTES))
}
