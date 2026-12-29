//! Write barrier and barriered stores (§5.4).
//!
//! Only an `Old` destination that receives a handle takes the slow path. The
//! slow path moves the cell to `Remembered` and pushes it on the remembered
//! set. Every handle store into a cell must go through these functions.

use super::collector::Gc;
use super::header::{CellState, STATE_SHIFT, word1_with_proto, word1_with_storage};
use super::value_bits::is_handle_value;

impl Gc {
    /// Records that a handle was stored into `owner`.
    ///
    /// Side-table payload stores (Map entries, Promise reactions) call this
    /// explicitly after storing a handle.
    #[inline]
    pub fn barrier(&mut self, owner: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        if (self.arena.read(owner, 0) >> STATE_SHIFT) as u8 == CellState::Old.bits() {
            self.barrier_slow(owner);
        }
    }

    /// Slow path: `Old` to `Remembered`. JIT helpers call this after their inline state test.
    pub fn barrier_slow(&mut self, owner: u32) {
        if self.arena.state(owner) == Some(CellState::Old) {
            self.arena.set_state(owner, CellState::Remembered);
            self.remembered.push(owner);
            self.stats.barrier_slow_paths += 1;
        }
    }

    /// Stores a NaN-boxed value into word `off` of `owner`.
    ///
    /// Non-handle values skip the barrier with one tag test.
    #[inline]
    pub fn write_value(&mut self, owner: u32, off: u32, bits: u64) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        self.arena.write(owner, off, bits);
        if is_handle_value(bits) {
            #[cfg(feature = "gc-poison")]
            self.assert_live(bits as u32);
            self.barrier(owner);
        }
    }

    /// Stores a raw `u32` handle into word `off` of `owner`.
    ///
    /// Handle 0 (null) skips the barrier.
    #[inline]
    pub fn write_handle(&mut self, owner: u32, off: u32, handle: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        self.arena.write(owner, off, u64::from(handle));
        if handle != 0 {
            #[cfg(feature = "gc-poison")]
            self.assert_live(handle);
            self.barrier(owner);
        }
    }

    /// Stores a word that holds no reference into word `off` of `owner`.
    ///
    /// Use it for numbers, lengths and packed scalars. Never store a handle with it.
    #[inline]
    pub fn write_raw(&mut self, owner: u32, off: u32, bits: u64) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        self.arena.write(owner, off, bits);
    }

    /// Sets the proto handle of `owner`.
    pub fn set_proto(&mut self, owner: u32, proto: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        let w1 = self.arena.read(owner, 1);
        self.arena.write(owner, 1, word1_with_proto(w1, proto));
        if proto != 0 {
            self.barrier(owner);
        }
    }

    /// Sets the proto field of `owner` to a non-handle sentinel without running the write barrier.
    pub fn set_proto_raw(&mut self, owner: u32, proto: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        let w1 = self.arena.read(owner, 1);
        self.arena.write(owner, 1, word1_with_proto(w1, proto));
    }

    /// Sets the out-of-line storage handle of `owner`.
    pub fn set_storage(&mut self, owner: u32, storage: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        let w1 = self.arena.read(owner, 1);
        self.arena.write(owner, 1, word1_with_storage(w1, storage));
        if storage != 0 {
            self.barrier(owner);
        }
    }

    /// Sets the storage field of `owner` to a non-handle scalar without running the write barrier.
    #[inline]
    pub fn set_storage_raw(&mut self, owner: u32, storage: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(owner);
        let w1 = self.arena.read(owner, 1);
        self.arena.write(owner, 1, word1_with_storage(w1, storage));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::policy::Collection;
    use crate::gc::test_host::{TestHost, gc_with_blocks, node};
    use crate::gc::value_bits::VALUE_HANDLE_TAG;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Returns a collector with one rooted `Old` node of 4 slots and one `New` node.
    fn old_and_new() -> Result<(Gc, TestHost, u32, u32), Box<dyn std::error::Error>> {
        let mut gc = gc_with_blocks(4)?;
        let mut host = TestHost::default();
        let old = gc.alloc(&mut host, 6, node(4))?;
        host.roots.push(old);
        gc.collect(&mut host, Collection::Minor);
        let young = gc.alloc(&mut host, 6, node(4))?;
        host.roots.push(young);
        Ok((gc, host, old, young))
    }

    #[test]
    fn non_handle_store_skips_barrier() -> TestResult {
        let (mut gc, _, old, _) = old_and_new()?;
        assert_eq!(gc.state(old), Some(CellState::Old));
        gc.write_value(old, 2, 2.5f64.to_bits());
        gc.write_raw(old, 3, 99);
        gc.write_handle(old, 4, 0);
        gc.set_proto(old, 0);
        gc.set_storage(old, 0);
        assert_eq!(gc.state(old), Some(CellState::Old));
        assert!(gc.remembered().is_empty());
        assert_eq!(gc.read(old, 2), 2.5f64.to_bits());
        assert_eq!(gc.read(old, 3), 99);
        Ok(())
    }

    #[test]
    fn store_into_new_cell_skips_barrier() -> TestResult {
        let (mut gc, _, old, young) = old_and_new()?;
        gc.write_handle(young, 2, old);
        gc.write_value(young, 3, VALUE_HANDLE_TAG | u64::from(old));
        gc.set_proto(young, old);
        assert_eq!(gc.state(young), Some(CellState::New));
        assert!(gc.remembered().is_empty());
        Ok(())
    }

    #[test]
    fn old_to_young_store_remembers_once() -> TestResult {
        let (mut gc, _, old, young) = old_and_new()?;
        gc.write_handle(old, 2, young);
        assert_eq!(gc.state(old), Some(CellState::Remembered));
        assert_eq!(gc.remembered(), &[old]);
        gc.write_value(old, 3, VALUE_HANDLE_TAG | u64::from(young));
        gc.write_handle(old, 4, young);
        assert_eq!(gc.remembered(), &[old]);
        assert_eq!(gc.stats().barrier_slow_paths, 1);
        assert_eq!(gc.read_handle(old, 2), young);
        Ok(())
    }

    #[test]
    fn every_store_kind_runs_the_barrier() -> TestResult {
        let stores: [fn(&mut Gc, u32, u32); 5] = [
            |gc, o, y| gc.write_handle(o, 2, y),
            |gc, o, y| gc.write_value(o, 2, VALUE_HANDLE_TAG | u64::from(y)),
            |gc, o, y| gc.set_proto(o, y),
            |gc, o, y| gc.set_storage(o, y),
            |gc, o, _| gc.barrier(o),
        ];
        for store in stores {
            let (mut gc, _, old, young) = old_and_new()?;
            store(&mut gc, old, young);
            assert_eq!(gc.state(old), Some(CellState::Remembered));
            assert_eq!(gc.remembered(), &[old]);
        }
        Ok(())
    }

    #[test]
    fn proto_and_storage_round_trip() -> TestResult {
        let (mut gc, _, old, young) = old_and_new()?;
        gc.set_proto(old, young);
        gc.set_storage(old, young + 6);
        assert_eq!(gc.proto(old), young);
        assert_eq!(gc.storage(old), young + 6);
        gc.set_proto(old, 0);
        assert_eq!(gc.proto(old), 0);
        assert_eq!(gc.storage(old), young + 6);
        Ok(())
    }

    #[test]
    fn slow_path_ignores_non_old_cells() -> TestResult {
        let (mut gc, _, old, young) = old_and_new()?;
        gc.barrier_slow(young);
        assert_eq!(gc.state(young), Some(CellState::New));
        gc.barrier(old);
        gc.barrier_slow(old);
        assert_eq!(gc.remembered(), &[old]);
        Ok(())
    }
}
