//! Shared helpers for integration tests.

use ecmar::gc::{Arena, BLOCK_BYTES, CellInit, Gc, GcConfig, GcError, GcHost, Tracer};

/// Kind byte of a graph node. `shape` = slot count, words 2.. hold raw handles.
pub const KIND_NODE: u8 = 1;

/// Host over graph-node cells. Records every freed cell.
#[derive(Debug, Default)]
pub struct GraphHost {
    /// Root handles reported to the collector.
    pub roots: Vec<u32>,
    /// Cells the sweeper freed, in order.
    pub freed: Vec<u32>,
}

impl GcHost for GraphHost {
    fn trace_roots(&mut self, _arena: &Arena, tracer: &mut Tracer<'_>) {
        for &r in &self.roots {
            tracer.edge(r);
        }
    }

    fn trace_cell(&mut self, arena: &Arena, cell: u32, kind: u8, tracer: &mut Tracer<'_>) {
        if kind == KIND_NODE {
            let slots = arena.read(cell, 0) as u32;
            for k in 0..slots {
                tracer.edge(arena.read_handle(cell, 2 + k));
            }
        }
    }

    fn cell_freed(
        &mut self,
        cell: u32,
        _kind: u8,
        _flags: ecmar::gc::CellFlags,
        _payload_word: u64,
    ) {
        self.freed.push(cell);
    }
}

/// Returns an init for a node with `slots` handle slots.
pub fn node(slots: u32) -> CellInit {
    CellInit::new(KIND_NODE).with_shape(slots)
}

/// Returns a collector whose heap limit is `blocks` blocks.
pub fn gc_with_blocks(blocks: u64) -> Result<Gc, GcError> {
    Gc::new(GcConfig::new(blocks * BLOCK_BYTES))
}

/// Deterministic xorshift64* generator.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// Creates a generator. A zero seed is replaced by a fixed constant.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    /// Returns the next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Returns a value in `0..n`. Returns 0 when `n` is 0.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}
