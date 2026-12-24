//! Host interface: roots, per-kind child enumeration, weak processing and payload drop.

use super::arena::Arena;
use super::header::CellFlags;
use super::policy::Collection;
use super::space::Space;
use super::value_bits::value_handle;

/// Collects outgoing edges reported by the host.
///
/// The collector marks every reported handle after the host callback returns.
#[derive(Debug)]
pub struct Tracer<'a> {
    pending: &'a mut Vec<u32>,
    collection: Collection,
}

impl<'a> Tracer<'a> {
    /// Creates a tracer that appends edges to `pending`.
    pub(super) fn new(pending: &'a mut Vec<u32>, collection: Collection) -> Self {
        Self {
            pending,
            collection,
        }
    }

    /// Returns the running collection kind.
    ///
    /// During a minor GC the host traces weak targets as strong edges.
    #[inline]
    pub fn collection(&self) -> Collection {
        self.collection
    }

    /// Reports a raw `u32` handle edge. Handle 0 is ignored.
    #[inline]
    pub fn edge(&mut self, cell: u32) {
        if cell != 0 {
            self.pending.push(cell);
        }
    }

    /// Reports an edge if `bits` is a NaN-boxed handle value.
    #[inline]
    pub fn value(&mut self, bits: u64) {
        if let Some(cell) = value_handle(bits) {
            self.pending.push(cell);
        }
    }

    /// Reports every NaN-boxed handle in words `start..start + count` of `cell`.
    pub fn values(&mut self, arena: &Arena, cell: u32, start: u32, count: u32) {
        for k in 0..count {
            self.value(arena.read(cell, start.wrapping_add(k)));
        }
    }
}

/// Read access to full-GC mark state, for ephemeron tracing.
#[derive(Debug)]
pub struct WeakView<'a> {
    arena: &'a Arena,
    space: &'a Space,
}

impl<'a> WeakView<'a> {
    /// Creates a view over the arena and the mark bits.
    pub(super) fn new(arena: &'a Arena, space: &'a Space) -> Self {
        Self { arena, space }
    }

    /// Returns the arena.
    pub fn arena(&self) -> &Arena {
        self.arena
    }

    /// Returns `true` if `cell` is marked in the running full GC.
    pub fn is_live(&self, cell: u32) -> bool {
        self.space.is_marked(self.arena, cell)
    }
}

/// Write access for clearing weak fields after full-GC marking.
#[derive(Debug)]
pub struct WeakSweep<'a> {
    arena: &'a mut Arena,
    space: &'a Space,
}

impl<'a> WeakSweep<'a> {
    /// Creates a sweep view over the arena and the mark bits.
    pub(super) fn new(arena: &'a mut Arena, space: &'a Space) -> Self {
        Self { arena, space }
    }

    /// Returns the arena.
    pub fn arena(&self) -> &Arena {
        self.arena
    }

    /// Returns `true` if `cell` survives this full GC.
    pub fn is_live(&self, cell: u32) -> bool {
        self.space.is_marked(self.arena, cell)
    }

    /// Writes word `off` of `cell` without a write barrier.
    ///
    /// Use it only to clear a dead weak target. Never store a handle with it.
    pub fn clear_word(&mut self, cell: u32, off: u32, bits: u64) {
        if value_handle(bits).is_none() {
            self.arena.write(cell, off, bits);
        }
    }
}

/// Services the heap layer supplies to the collector.
///
/// Callbacks receive the arena read-only. They cannot reenter the collector.
pub trait GcHost {
    /// Reports every root handle (§6.4) through `tracer`.
    fn trace_roots(&mut self, arena: &Arena, tracer: &mut Tracer<'_>);

    /// Reports the children of `cell`, including side-table payload children.
    ///
    /// For weak edges, check [`Tracer::collection`]: a minor GC needs them
    /// strong, a full GC skips them and handles them in
    /// [`GcHost::trace_ephemerons`] and [`GcHost::sweep_weak`].
    fn trace_cell(&mut self, arena: &Arena, cell: u32, kind: u8, tracer: &mut Tracer<'_>);

    /// Full GC only: reports values of ephemeron entries whose keys are live.
    ///
    /// The collector repeats this call until it marks no new cell.
    fn trace_ephemerons(&mut self, weak: &WeakView<'_>, tracer: &mut Tracer<'_>) {
        let _ = (weak, tracer);
    }

    /// Full GC only: clears weak references to dead cells and queues finalizers.
    ///
    /// Runs after marking and before any cell is freed.
    fn sweep_weak(&mut self, weak: &mut WeakSweep<'_>) {
        let _ = weak;
    }

    /// Returns `false` when freeing a cell with this header needs no
    /// [`GcHost::cell_freed`] call, because it owns nothing outside the arena.
    #[inline]
    fn needs_free_callback(&self, kind: u8, flags: CellFlags) -> bool {
        let _ = (kind, flags);
        true
    }

    /// Called when the sweeper frees `cell`. Drop its side-table payload here.
    ///
    /// Small cells are swept lazily, so this can run inside a later allocation.
    fn cell_freed(&mut self, cell: u32, kind: u8, flags: CellFlags, payload_word: u64) {
        let _ = (cell, kind, flags, payload_word);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::error::GcError;
    use crate::gc::value_bits::VALUE_HANDLE_TAG;

    #[test]
    fn tracer_filters_null_and_non_handles() -> Result<(), GcError> {
        let mut pending = Vec::new();
        let mut arena = Arena::new(0)?;
        arena.write(64, 2, VALUE_HANDLE_TAG | 4096);
        arena.write(64, 3, 1.5f64.to_bits());
        arena.write(64, 4, VALUE_HANDLE_TAG | (1 << 32) | 4100);
        let mut t = Tracer::new(&mut pending, Collection::Full);
        assert_eq!(t.collection(), Collection::Full);
        t.edge(0);
        t.edge(9);
        t.value(VALUE_HANDLE_TAG);
        t.values(&arena, 64, 2, 3);
        assert_eq!(pending, vec![9, 4096, 4100]);
        Ok(())
    }
}
