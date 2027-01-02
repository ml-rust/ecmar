//! The collector object: arena, block space, allocation cursors, remembered set and policy.

use super::arena::Arena;
use super::block::BlockMeta;
use super::error::GcError;
use super::header::{
    CellFlags, CellState, Header, word0_flags, word0_kind, word0_shape, word0_with_flags,
    word0_with_shape, word1_proto, word1_storage,
};
use super::policy::{DEFAULT_NURSERY_BYTES, GcPolicy};
use super::size_class::{NUM_SIZE_CLASSES, SizeClass};
use super::space::Space;
use super::stats::GcStats;

/// Collector construction parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GcConfig {
    /// Heap limit in bytes. Sizes the arena and caps usable blocks.
    pub max_heap_bytes: u64,
    /// Requested nursery budget in bytes, clamped to `max_heap_bytes / 8`.
    pub nursery_bytes: u64,
    /// Run a full GC at every collecting allocation.
    pub gc_stress: bool,
    /// Number of stress checks between stress GCs when `gc_stress` is `true` (default: `1`).
    ///
    /// Values `< 1` are treated as `1`, preserving the default behavior of triggering a stress GC
    /// on every qualifying check.
    pub gc_stress_interval: u32,
}

impl GcConfig {
    /// Returns a config with the default 1 MiB nursery and stress mode off.
    pub const fn new(max_heap_bytes: u64) -> Self {
        Self {
            max_heap_bytes,
            nursery_bytes: DEFAULT_NURSERY_BYTES,
            gc_stress: false,
            gc_stress_interval: 1,
        }
    }
}

/// Header fields of a new cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CellInit {
    /// Cell kind byte.
    pub kind: u8,
    /// Shape id or kind-specific tag.
    pub shape: u32,
    /// Initial flags.
    pub flags: CellFlags,
    /// Proto handle (0 = null).
    pub proto: u32,
}

impl CellInit {
    /// Returns an init with only the kind set.
    pub const fn new(kind: u8) -> Self {
        Self {
            kind,
            shape: 0,
            flags: CellFlags::NONE,
            proto: 0,
        }
    }

    /// Returns `self` with the shape set.
    pub const fn with_shape(mut self, shape: u32) -> Self {
        self.shape = shape;
        self
    }

    /// Returns `self` with the flags set.
    pub const fn with_flags(mut self, flags: CellFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Returns `self` with the proto handle set.
    pub const fn with_proto(mut self, proto: u32) -> Self {
        self.proto = proto;
        self
    }
}

/// Bump window of one size class: cells are handed out from `cursor` up to `end`.
///
/// JIT code bumps `cursor` inline by the class size while
/// `cursor + words <= end`, through [`Gc::inline_alloc_ptrs`]. Both sides
/// share this window, so no sync step is needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AllocCursor {
    /// Word offset of the next free cell.
    pub cursor: u32,
    /// Word offset one past the current free run.
    pub end: u32,
}

/// Non-moving, size-class, sticky-mark generational collector over a word arena.
#[derive(Debug)]
pub struct Gc {
    pub(super) arena: Arena,
    pub(super) space: Space,
    pub(super) cursors: [AllocCursor; NUM_SIZE_CLASSES],
    pub(super) remembered: Vec<u32>,
    pub(super) gray: Vec<u32>,
    pub(super) pending: Vec<u32>,
    pub(super) pending_sweep: Vec<u32>,
    pub(super) pending_os_release: Vec<(u32, u32)>,
    pub(super) blocks_with_new: Vec<u32>,
    pub(super) policy: GcPolicy,
    pub(super) live_bytes: u64,
    pub(super) allocated_since_gc: u64,
    pub(super) marked_bytes: u64,
    pub(super) newly_marked: u64,
    pub(super) stats: GcStats,
    pub(super) stress: bool,
    pub(super) stress_interval: u32,
    pub(super) stress_counter: std::cell::Cell<u32>,
    #[cfg(any(test, feature = "gc-verify-edges"))]
    pub(super) verify_minor_gc_edges: bool,
}

impl Gc {
    /// Creates a collector with a zeroed arena sized for `config.max_heap_bytes`.
    pub fn new(config: GcConfig) -> Result<Self, GcError> {
        let arena = Arena::new(config.max_heap_bytes)?;
        let space = Space::new(&arena, config.max_heap_bytes);
        Ok(Self {
            arena,
            space,
            cursors: [AllocCursor::default(); NUM_SIZE_CLASSES],
            remembered: Vec::new(),
            gray: Vec::new(),
            pending: Vec::new(),
            pending_sweep: Vec::new(),
            pending_os_release: Vec::new(),
            blocks_with_new: Vec::new(),
            policy: GcPolicy::new(config.max_heap_bytes, config.nursery_bytes),
            live_bytes: 0,
            allocated_since_gc: 0,
            marked_bytes: 0,
            newly_marked: 0,
            stats: GcStats::default(),
            stress: config.gc_stress,
            stress_interval: config.gc_stress_interval.max(1),
            stress_counter: std::cell::Cell::new(0),
            #[cfg(any(test, feature = "gc-verify-edges"))]
            verify_minor_gc_edges: false,
        })
    }

    /// Returns the arena for reads.
    #[inline]
    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    /// Returns the arena base address for JIT code.
    #[inline]
    pub fn base_ptr(&self) -> *const u64 {
        self.arena.base_ptr()
    }

    /// Returns a mutable arena base address for JIT code.
    #[inline]
    pub fn base_ptr_mut(&mut self) -> *mut u64 {
        self.arena.base_ptr_mut()
    }

    /// Returns the arena index mask for JIT code.
    #[inline]
    pub fn mask(&self) -> u32 {
        self.arena.mask()
    }

    /// Returns exact bytes held by allocated cells, counted by size class.
    ///
    /// Dead cells stop counting at the collection that finds them.
    #[inline]
    pub fn live_bytes(&self) -> u64 {
        self.live_bytes
    }

    /// Returns exact bytes held by allocated cells (O(1); same as [`Gc::live_bytes`]).
    #[inline]
    pub fn exact_live_bytes(&self) -> u64 {
        self.live_bytes
    }

    /// Returns the number of usable arena blocks currently backing cells.
    #[inline]
    pub fn arena_used_blocks(&self) -> u32 {
        self.space
            .usable_end
            .saturating_sub(1)
            .saturating_sub(self.space.empty_count)
    }

    /// Returns an exclusive upper bound on valid cell word indices in the backing arena.
    #[inline]
    pub fn arena_used_words(&self) -> u32 {
        (self.space.metas.len() as u32).saturating_mul(super::block::BLOCK_WORDS)
    }

    /// Returns the total number of blocks in the backing arena.
    #[inline]
    pub fn arena_total_blocks(&self) -> u32 {
        self.space.total_blocks
    }

    /// Returns the virtual capacity of the word arena in bytes.
    #[inline]
    pub fn arena_capacity_bytes(&self) -> u64 {
        self.arena.len_words() * 8
    }

    /// Returns the `[start, end)` byte address range of the backing word arena.
    #[inline]
    pub fn arena_byte_range(&self) -> (usize, usize) {
        let base = self.arena.base_ptr() as usize;
        let len_bytes = (self.arena.len_words() as usize).saturating_mul(8);
        (base, base.saturating_add(len_bytes))
    }

    /// Finds the live cell containing byte address `addr` inside the arena, if any.
    #[inline]
    pub fn find_live_cell_for_ptr(&self, addr: usize) -> Option<u32> {
        let (base, end) = self.arena_byte_range();
        if addr < base || addr >= end {
            return None;
        }
        let word_off = ((addr - base) / 8) as u32;
        let cell = self.space.find_cell_containing(&self.arena, word_off)?;
        self.is_live(cell).then_some(cell)
    }

    /// Returns the bytes covered by currently active arena blocks.
    #[inline]
    pub fn arena_used_bytes(&self) -> u64 {
        u64::from(self.arena_used_blocks()) * super::block::BLOCK_BYTES
    }

    /// Returns the capacity of the block metadata table in bytes.
    #[inline]
    pub fn arena_meta_bytes(&self) -> u64 {
        (self.space.metas.capacity() * std::mem::size_of::<BlockMeta>()) as u64
    }

    /// Returns bytes handed out since the last collection.
    #[inline]
    pub fn allocated_since_gc(&self) -> u64 {
        self.allocated_since_gc
    }

    /// Returns the collection policy.
    #[inline]
    pub fn policy(&self) -> &GcPolicy {
        &self.policy
    }

    /// Returns the running counters.
    #[inline]
    pub fn stats(&self) -> &GcStats {
        &self.stats
    }

    /// Returns `true` if stress mode runs a full GC at every collecting allocation.
    #[inline]
    pub fn gc_stress(&self) -> bool {
        self.stress
    }

    /// Turns stress mode on or off.
    pub fn set_gc_stress(&mut self, on: bool) {
        self.stress = on;
    }

    /// Sets the number of stress checks between stress GCs (values `< 1` are clamped to `1`).
    pub fn set_gc_stress_interval(&mut self, interval: u32) {
        self.stress_interval = interval.max(1);
        self.stress_counter.set(0);
    }

    /// Returns `true` when stress mode is enabled and this stress check should trigger a GC.
    ///
    /// Returns `false` when stress mode is disabled or no bytes were allocated since the last GC.
    /// When `stress_interval <= 1`, every qualifying check returns `true`.
    #[inline]
    pub fn should_stress_gc(&self) -> bool {
        if !self.stress || self.allocated_since_gc == 0 {
            return false;
        }
        let interval = self.stress_interval;
        if interval <= 1 {
            return true;
        }
        let next = self.stress_counter.get().wrapping_add(1);
        if next >= interval {
            self.stress_counter.set(0);
            true
        } else {
            self.stress_counter.set(next);
            false
        }
    }

    /// Enables or disables post-minor-GC verification of outgoing edges from live `Old` cells.
    #[cfg(any(test, feature = "gc-verify-edges"))]
    pub fn set_verify_minor_gc_edges(&mut self, enabled: bool) {
        self.verify_minor_gc_edges = enabled;
    }

    /// Verifies that every outgoing edge of every live `Old` cell points to a live, non-`Free`,
    /// non-`New` cell after a minor GC.
    #[cfg(any(test, feature = "gc-verify-edges"))]
    pub fn verify_minor_gc_edges<H: super::trace::GcHost + ?Sized>(&self, host: &mut H) {
        if !self.verify_minor_gc_edges {
            return;
        }
        let mut edges = Vec::new();
        for b in 1..self.space.metas.len() {
            let Some(usage) = self.space.meta(b as u32).map(|m| m.usage) else {
                continue;
            };
            match usage {
                super::block::BlockUse::Small(ci) => {
                    let Some(class) = SizeClass::from_index(ci) else {
                        continue;
                    };
                    let w = class.words();
                    let cells = class.cells_per_block();
                    let start = super::block::block_start(b as u32);
                    for i in 0..cells {
                        let owner = start + i * w;
                        self.verify_cell_edges(host, owner, &mut edges);
                    }
                }
                super::block::BlockUse::LargeHead(_) => {
                    let owner = super::block::block_start(b as u32);
                    self.verify_cell_edges(host, owner, &mut edges);
                }
                super::block::BlockUse::Reserved
                | super::block::BlockUse::Empty
                | super::block::BlockUse::LargeTail => {}
            }
        }
    }

    #[cfg(any(test, feature = "gc-verify-edges"))]
    fn verify_cell_edges<H: super::trace::GcHost + ?Sized>(
        &self,
        host: &mut H,
        owner: u32,
        edges: &mut Vec<u32>,
    ) {
        use super::header::word0_state_bits;
        use super::policy::Collection;
        use super::trace::Tracer;

        let owner_w0 = self.arena.read(owner, 0);
        let owner_state = word0_state_bits(owner_w0);
        if owner_state != CellState::Old.bits() && owner_state != CellState::Remembered.bits() {
            return;
        }
        let owner_kind = word0_kind(owner_w0);
        edges.clear();
        {
            let mut tracer = Tracer::new(edges, Collection::Minor);
            host.trace_cell(&self.arena, owner, owner_kind, &mut tracer);
        }
        for &target in edges.iter() {
            let info = self.space.cell_info(&self.arena, target);
            assert!(
                info.is_some(),
                "minor GC edge check failed: live Old cell {owner} (kind {owner_kind}) points to Free/invalid cell {target}"
            );
            let target_w0 = self.arena.read(target, 0);
            let target_state = word0_state_bits(target_w0);
            let target_kind = word0_kind(target_w0);
            assert!(
                target_state != CellState::Free.bits(),
                "minor GC edge check failed: live Old cell {owner} (kind {owner_kind}) points to Free cell {target} (kind {target_kind})"
            );
            assert!(
                target_state != CellState::New.bits(),
                "minor GC edge check failed: live Old cell {owner} (kind {owner_kind}) points to dead New cell {target} (kind {target_kind})"
            );
            assert!(
                !self.space.is_pending_dead(&self.arena, target),
                "minor GC edge check failed: live Old cell {owner} (kind {owner_kind}) points to pending-dead cell {target} (kind {target_kind})"
            );
        }
    }

    /// Returns the remembered set: `Old` cells written with a handle since the last GC.
    pub fn remembered(&self) -> &[u32] {
        &self.remembered
    }

    /// Returns the metadata of block `block`.
    pub fn block_meta(&self, block: u32) -> Option<&BlockMeta> {
        self.space.meta(block)
    }

    /// Sets the bytes the program can still allocate, which bounds the nursery.
    pub fn set_heap_budget(&mut self, budget_bytes: u64) {
        self.policy.set_heap_budget(budget_bytes);
    }

    /// Returns `true` if `cell` is allocated and the last collection did not
    /// find it dead.
    ///
    /// Unlike [`Gc::is_allocated`], a dead cell that the lazy sweeper has not
    /// reached yet is not live.
    #[inline]
    pub fn is_live(&self, cell: u32) -> bool {
        self.space.is_live(&self.arena, cell)
    }

    /// Returns `true` if `cell` is the header of an allocated cell.
    ///
    /// A dead cell that the lazy sweeper has not reached yet still counts.
    #[inline]
    pub fn is_allocated(&self, cell: u32) -> bool {
        self.space.is_allocated(&self.arena, cell)
    }

    /// Returns the size of the cell in words (its size class or large run).
    pub fn cell_words(&self, cell: u32) -> Option<u32> {
        self.space
            .cell_info(&self.arena, cell)
            .map(|info| (info.bytes / 8) as u32)
    }

    /// Returns the decoded header of `cell`.
    pub fn header(&self, cell: u32) -> Option<Header> {
        Header::decode(self.arena.read(cell, 0), self.arena.read(cell, 1))
    }

    /// Returns the GC state of `cell`.
    #[inline]
    pub fn state(&self, cell: u32) -> Option<CellState> {
        self.arena.state(cell)
    }

    /// Panics if `cell` is non-zero and its header state is `Free`.
    #[cfg(feature = "gc-poison")]
    #[inline]
    #[allow(clippy::panic)]
    pub(super) fn assert_live(&self, cell: u32) {
        if cell != 0 {
            let w0 = self.arena.read(cell, 0);
            if super::header::word0_state_bits(w0) == CellState::Free.bits() {
                let kind = word0_kind(w0);
                panic!("use-after-free: read freed GC cell handle={cell} kind={kind}");
            }
        }
    }

    /// Returns the kind byte of `cell`.
    #[inline]
    pub fn kind(&self, cell: u32) -> u8 {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        word0_kind(self.arena.read(cell, 0))
    }

    /// Returns the shape id of `cell`.
    #[inline]
    pub fn shape(&self, cell: u32) -> u32 {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        word0_shape(self.arena.read(cell, 0))
    }

    /// Sets the shape id of `cell`. Shape ids are not handles, so no barrier runs.
    #[inline]
    pub fn set_shape(&mut self, cell: u32, shape: u32) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        let w0 = self.arena.read(cell, 0);
        self.arena.write(cell, 0, word0_with_shape(w0, shape));
    }

    /// Returns the flags of `cell`.
    #[inline]
    pub fn flags(&self, cell: u32) -> CellFlags {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        word0_flags(self.arena.read(cell, 0))
    }

    /// Sets the flags of `cell`.
    #[inline]
    pub fn set_flags(&mut self, cell: u32, flags: CellFlags) {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        let w0 = self.arena.read(cell, 0);
        self.arena.write(cell, 0, word0_with_flags(w0, flags));
    }

    /// Returns the proto handle of `cell`.
    #[inline]
    pub fn proto(&self, cell: u32) -> u32 {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        word1_proto(self.arena.read(cell, 1))
    }

    /// Returns the out-of-line storage handle of `cell`.
    #[inline]
    pub fn storage(&self, cell: u32) -> u32 {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        word1_storage(self.arena.read(cell, 1))
    }

    /// Reads word `off` of `cell`.
    #[inline]
    pub fn read(&self, cell: u32, off: u32) -> u64 {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        self.arena.read(cell, off)
    }

    /// Returns a contiguous slice of `len` words starting at word `off` of `cell`.
    #[inline]
    pub fn slice(&self, cell: u32, off: u32, len: u32) -> &[u64] {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        self.arena.slice(cell, off, len)
    }

    /// Returns a mutable contiguous slice of `len` words starting at word `off` of `cell`.
    #[inline]
    pub fn slice_mut(&mut self, cell: u32, off: u32, len: u32) -> &mut [u64] {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        self.arena.slice_mut(cell, off, len)
    }

    /// Reads the low 32 bits of word `off` of `cell` as a handle.
    #[inline]
    pub fn read_handle(&self, cell: u32, off: u32) -> u32 {
        #[cfg(feature = "gc-poison")]
        self.assert_live(cell);
        self.arena.read_handle(cell, off)
    }

    /// Returns the bump window of `class`.
    #[inline]
    pub fn alloc_cursor(&self, class: SizeClass) -> AllocCursor {
        self.cursors[class.index() as usize]
    }

    /// Returns stable addresses of the state that an inline allocation updates.
    ///
    /// The order is: cursor window array (indexed by class), `live_bytes`,
    /// `allocated_since_gc`, stress flag. The addresses stay valid while `self`
    /// does not move.
    pub fn inline_alloc_ptrs(&mut self) -> (*mut AllocCursor, *mut u64, *mut u64, *const bool) {
        (
            self.cursors.as_mut_ptr(),
            std::ptr::addr_of_mut!(self.live_bytes),
            std::ptr::addr_of_mut!(self.allocated_since_gc),
            std::ptr::addr_of!(self.stress),
        )
    }

    /// Writes back a cursor advanced outside the collector.
    ///
    /// The new cursor must lie in the current window, on a cell boundary.
    /// Returns `false` and changes nothing otherwise.
    pub fn sync_alloc_cursor(&mut self, class: SizeClass, cursor: u32) -> bool {
        let window = &mut self.cursors[class.index() as usize];
        let ok = (window.cursor..=window.end).contains(&cursor)
            && (cursor - window.cursor).is_multiple_of(class.words());
        if ok {
            let bytes = u64::from(cursor - window.cursor) * 8;
            self.live_bytes += bytes;
            self.allocated_since_gc += bytes;
            window.cursor = cursor;
        }
        ok
    }
}
