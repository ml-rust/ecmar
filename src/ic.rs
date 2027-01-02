//! Inline property caches (ICs) accelerating shape-to-slot lookups.

use std::sync::Arc;

use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{GlobalIcEntry, ValidityCell, ValidityCellGuard, invalid_cell_version_ptr};

/// Maximum number of entries cached in polymorphic state before megamorphic fallback.
pub const MAX_POLY_ENTRIES: usize = 8;

/// Cached guard state for a monomorphic `HostCollection` named-property read site.
#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
pub(crate) struct HcNamedIc {
    pub shape: u32,
    pub proto_idx: u32,
    pub override_builtins: bool,
    pub proto_cell: Option<ValidityCellGuard>,
}

/// Cached guard state for a monomorphic `Proxy` `get` trap site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
pub(crate) struct ProxyGetIc {
    /// Expected hidden class of the plain non-dict `handler` object.
    pub handler_shape: u32,
    /// Slot index of the own data property `"get"` on `handler`.
    pub trap_slot: u16,
    /// `FunctionProto` index of the `"get"` trap closure.
    pub trap_proto_id: u32,
    /// Expected hidden class of the plain non-dict, non-frozen `target` object.
    pub target_shape: u32,
    /// Cached interned property key string handle bits (weakly cleared on GC sweep).
    pub key_str_bits: u64,
}

/// Cached `instanceof` lookup entry keyed by receiver shape, direct prototype, and constructor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceofIcEntry {
    /// Expected hidden class of the ordinary non-dict receiver (`HeapKind::Object`).
    pub receiver_shape: ShapeId,
    /// Expected direct prototype handle of the receiver (`None` when `null` proto).
    pub receiver_proto: Option<Handle>,
    /// Weak raw NaN-boxed `JsValue` bits of the constructor handle.
    pub ctor_bits: u64,
    /// Cached `OrdinaryHasInstance` boolean result.
    pub result: bool,
    /// Validity cell for `receiver_proto` (`None` when `receiver_proto` is `None`).
    pub proto_cell: Option<ValidityCellGuard>,
    /// Validity cell for the constructor object (`prototype` / `[Symbol.hasInstance]`).
    pub ctor_cell: Option<ValidityCellGuard>,
}

impl InstanceofIcEntry {
    /// Returns the arena header `word1_proto` value (`0` when `receiver_proto` is `None`).
    #[inline]
    pub const fn receiver_proto_idx(&self) -> u32 {
        match self.receiver_proto {
            Some(h) => h.index(),
            None => 0,
        }
    }
}

/// Inline cache for reading an own data property from a dictionary-mode object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DictReadIc {
    /// Weak raw NaN-boxed `JsValue` bits of the dictionary object handle.
    pub obj_bits: u64,
    /// Raw address of the object's stable `Box<DictProperties>` header.
    /// Valid only while `obj_bits` is alive; cleared in `finish_gc_sweep` when `obj` dies.
    pub dict_ptr: usize,
    /// `DictProperties::version` at which `slot` was validated.
    pub version: u64,
    /// Entry index inside `DictProperties::entries`.
    pub slot: u32,
}

impl DictReadIc {
    /// Empty or GC-cleared dictionary read IC.
    pub const EMPTY: Self = Self {
        obj_bits: 0,
        dict_ptr: 0,
        version: 0,
        slot: 0,
    };

    /// Returns `true` if this IC holds a live cached target.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.dict_ptr != 0
    }

    /// Clears this IC to [`Self::EMPTY`].
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::EMPTY;
    }
}

/// Maximum number of constructor instances sampled to learn `ConstructIc::learned_slot_cap`.
pub const MAX_CONSTRUCT_SAMPLES: u8 = 4;

/// Maximum learned property slot count cached on a [`ConstructIc`].
pub const MAX_CONSTRUCT_SLOT_CAP: usize = 64;

/// Inline cache for a single `OpCode::New` site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstructIc {
    /// Weak raw NaN-boxed `JsValue` bits of the constructor handle (`0` when empty/cleared).
    pub callee_bits: u64,
    /// `FunctionProto` index of the cached constructor.
    pub proto_id: u32,
    /// Weak raw NaN-boxed `JsValue` bits of the constructor's `prototype` object (`0` when empty/cleared).
    pub prototype_bits: u64,
    /// Initial hidden class of newly constructed ordinary instances.
    pub initial_shape: ShapeId,
    /// Learned final property count from the first few constructed instances.
    pub learned_slot_cap: u16,
    /// Number of instances observed for learning `learned_slot_cap`.
    pub samples: u8,
    /// `true` when the cached constructor is a derived class constructor.
    pub is_derived: bool,
    /// Validity cell for the constructor object (`prototype` mutations invalidate this IC).
    pub cell: Option<ValidityCellGuard>,
}

impl ConstructIc {
    /// Empty or GC-cleared construct IC.
    pub const EMPTY: Self = Self {
        callee_bits: 0,
        proto_id: u32::MAX,
        prototype_bits: 0,
        initial_shape: ShapeId::ROOT,
        learned_slot_cap: 0,
        samples: 0,
        is_derived: false,
        cell: None,
    };

    /// Returns `true` if this IC holds a live validated constructor target.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.callee_bits != 0
            && self.prototype_bits != 0
            && self.cell.as_ref().is_some_and(ValidityCellGuard::is_valid)
    }

    /// Returns `true` if this IC has a recorded `proto_id` target (survives reload after GC clears weak handles).
    #[inline]
    pub const fn has_proto_target(&self) -> bool {
        self.proto_id != u32::MAX
    }

    /// Clears weak GC handles while preserving reload-surviving `proto_id`, shape, and slot-cap metadata.
    #[inline]
    pub fn clear_weak_handles(&mut self) {
        self.callee_bits = 0;
        self.prototype_bits = 0;
        self.cell = None;
    }

    /// Returns the cached `prototype_bits` if this IC is valid, matches `callee_bits`,
    /// and has finished sampling `learned_slot_cap`.
    #[inline]
    pub fn settled_prototype_bits(&self, callee_bits: u64) -> Option<u64> {
        if self.is_valid()
            && self.callee_bits == callee_bits
            && self.samples >= MAX_CONSTRUCT_SAMPLES
        {
            Some(self.prototype_bits)
        } else {
            None
        }
    }

    /// Clears this IC to [`Self::EMPTY`].
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::EMPTY;
    }

    /// Returns the arena handle index for the cached constructor.
    #[inline]
    pub fn callee_idx(&self) -> u32 {
        JsValue::from_bits(self.callee_bits)
            .as_handle()
            .map_or(0, Handle::index)
    }

    /// Returns the arena header `word1_proto` index for the cached constructor prototype.
    #[inline]
    pub fn prototype_idx(&self) -> u32 {
        JsValue::from_bits(self.prototype_bits)
            .as_handle()
            .map_or(0, Handle::index)
    }

    /// Records a constructor target. Preserves `learned_slot_cap` when the same target and cell hit.
    /// Returns `true` if the IC target changed.
    pub fn record(
        &mut self,
        callee_bits: u64,
        proto_id: u32,
        prototype_bits: u64,
        initial_shape: ShapeId,
        cell: ValidityCellGuard,
        is_derived: bool,
    ) -> bool {
        if self.callee_bits == callee_bits
            && self.proto_id == proto_id
            && self.prototype_bits == prototype_bits
            && self.initial_shape == initial_shape
            && self.cell.as_ref() == Some(&cell)
            && self.is_derived == is_derived
        {
            return false;
        }
        let same_proto = self.proto_id == proto_id
            && self.initial_shape == initial_shape
            && self.is_derived == is_derived;
        self.callee_bits = callee_bits;
        self.proto_id = proto_id;
        self.prototype_bits = prototype_bits;
        self.initial_shape = initial_shape;
        if !same_proto {
            self.learned_slot_cap = 0;
            self.samples = 0;
        }
        self.is_derived = is_derived;
        self.cell = Some(cell);
        true
    }

    /// Observes a constructed instance's final slot count during warmup.
    /// Returns `true` if `learned_slot_cap` increased.
    pub fn observe_slot_count(&mut self, slot_count: usize) -> bool {
        if !self.is_valid() || self.samples >= MAX_CONSTRUCT_SAMPLES {
            return false;
        }
        self.samples = self.samples.saturating_add(1);
        let capped = slot_count.min(MAX_CONSTRUCT_SLOT_CAP) as u16;
        if capped > self.learned_slot_cap {
            self.learned_slot_cap = capped;
            return true;
        }
        false
    }
}
/// Inline cache for a single `OpCode::Instanceof` site (up to [`MAX_POLY_ENTRIES`] entries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstanceofIc {
    /// Number of valid entries in `entries`.
    pub count: u8,
    /// Cached `(receiver_shape, receiver_proto, ctor_bits) -> result` entries.
    pub entries: [Option<InstanceofIcEntry>; MAX_POLY_ENTRIES],
}

impl InstanceofIc {
    /// Empty or GC-cleared `instanceof` IC.
    pub const EMPTY: Self = Self {
        count: 0,
        entries: [const { None }; MAX_POLY_ENTRIES],
    };

    /// Clears all cached entries.
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::EMPTY;
    }

    /// Records `entry`. Stale entries (whose validity cell changed) are pruned first.
    /// Returns `true` if the IC state changed.
    pub fn record(&mut self, entry: InstanceofIcEntry) -> bool {
        let mut write = 0usize;
        let n = self.count as usize;
        for i in 0..n {
            if let Some(existing) = self.entries[i].take()
                && existing
                    .proto_cell
                    .as_ref()
                    .is_none_or(ValidityCellGuard::is_valid)
                && existing
                    .ctor_cell
                    .as_ref()
                    .is_none_or(ValidityCellGuard::is_valid)
            {
                self.entries[write] = Some(existing);
                write += 1;
            }
        }
        self.count = write as u8;
        for slot in &mut self.entries[..write] {
            if let Some(existing) = slot
                && existing.receiver_shape == entry.receiver_shape
                && existing.receiver_proto == entry.receiver_proto
                && existing.ctor_bits == entry.ctor_bits
            {
                if existing.result == entry.result
                    && existing.proto_cell == entry.proto_cell
                    && existing.ctor_cell == entry.ctor_cell
                {
                    return false;
                }
                *existing = entry;
                return true;
            }
        }
        if write < MAX_POLY_ENTRIES {
            self.entries[write] = Some(entry);
            self.count = (write + 1) as u8;
            return true;
        }
        false
    }
}

/// State of an inline property cache site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcState {
    /// No shape has been observed at this site yet.
    Uninitialized,
    /// Exactly one shape has been observed at this site.
    Monomorphic,
    /// Between two and [`MAX_POLY_ENTRIES`] shapes have been observed.
    Polymorphic,
    /// Too many shapes observed; always fall back to shape-table lookup.
    Megamorphic,
}

/// Cached mapping from hidden-class [`ShapeId`] to fixed object slot offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IcEntry {
    /// Observed shape identifier.
    pub shape: ShapeId,
    /// Cached slot index inside the object's slot vector.
    pub slot: u32,
}

/// Cached prototype-chain property lookup entry for a site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtoIcEntry {
    /// Expected heap kind of the receiver.
    pub receiver_kind: HeapKind,
    /// Expected hidden class of the receiver (relevant for `HeapKind::Object`).
    pub receiver_shape: ShapeId,
    /// Expected direct prototype handle of the receiver (relevant for `HeapKind::Object`).
    pub expected_proto: Option<Handle>,
    /// Shape of the direct prototype for reload-surviving 1-hop data reads (when `holder_handle == expected_proto`).
    pub proto_shape: Option<ShapeId>,
    /// Prototype object handle that holds the cached property.
    pub holder_handle: Handle,
    /// Slot index inside `holder_handle`'s slot vector.
    pub holder_slot: u32,
    /// Getter function to invoke directly on accessor hits, or `None` for plain data slots.
    pub getter: Option<JsValue>,
    /// Prototype id of `getter` when it is an unbound, non-async, non-generator JS function.
    pub getter_proto_id: Option<u32>,
    /// `true` when `getter` captures a lexical `context` (cannot use pure body inlining).
    pub getter_has_context: bool,
    /// Index into `Vm::fast_getters` when `getter` is a `NativeCallable::HostGetterFast`.
    pub fast_getter_id: Option<u32>,
    /// Validity cell protecting `expected_proto`'s chain.
    pub cell: Option<ValidityCellGuard>,
}

impl ProtoIcEntry {
    /// Returns `true` if the entry's validity cell has not changed.
    #[inline]
    pub fn is_cell_valid(&self) -> bool {
        self.cell.as_ref().is_none_or(ValidityCellGuard::is_valid)
    }
}

/// Cached prototype-chain accessor setter entry for a property store site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtoSetterIcEntry {
    /// Expected hidden class of the receiver (`HeapKind::Object`).
    pub receiver_shape: ShapeId,
    /// Expected direct prototype handle of the receiver.
    pub expected_proto: Option<Handle>,
    /// Slot index inside the receiver for private accessor setters (`0` for public proto setters).
    pub holder_slot: u32,
    /// Setter function value to invoke on cache hit.
    pub setter: JsValue,
    /// Prototype id of `setter` when it is an unbound, non-async, non-generator JS function.
    pub setter_proto_id: Option<u32>,
    /// Validity cell protecting `expected_proto`'s chain.
    pub cell: Option<ValidityCellGuard>,
}

impl ProtoSetterIcEntry {
    /// Returns `true` if the entry's validity cell has not changed.
    #[inline]
    pub fn is_cell_valid(&self) -> bool {
        self.cell.as_ref().is_none_or(ValidityCellGuard::is_valid)
    }
}

/// Pointer-stable `#[repr(C)]` live mirror of [`ProtoIcEntry`] read directly by JIT code
/// so fresh `Object.create(proto)` instances update `expected_proto_idx`/`holder_idx` in place
/// without recompiling.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct LiveProtoIc {
    /// Raw address of the validity cell's `u32` version word (points to `INVALID_CELL_VERSION` when empty).
    pub cell_ptr: usize,
    /// Expected version of `*cell_ptr` (`u32::MAX` when empty/cleared).
    pub expected_version: u32,
    /// Expected direct prototype handle index (`FAST_META_NO_PROTO` when `None`).
    pub expected_proto_idx: u32,
    /// Prototype holder handle index.
    pub holder_idx: u32,
    /// Slot index inside `holder_idx` (unused for accessor getters).
    pub holder_slot: u32,
    /// `FunctionProto` ID of pure getter, or `u32::MAX` strictly for plain data slots.
    pub getter_proto_id: u32,
    /// Index into `Vm::fast_getters`, or `u32::MAX` when not a fast host getter.
    pub fast_getter_id: u32,
    /// Expected receiver `ShapeId` (`receiver_shape.0`).
    pub receiver_shape: u32,
    /// NaN-boxed `JsValue` bits of the getter closure (`0` when not a JS getter).
    /// Weakly held: cleared on GC sweep if the closure is collected.
    pub getter_bits: u64,
    /// Keeps the `ValidityCell` alive as long as `cell_ptr` points to it.
    pub cell: Option<Arc<ValidityCell>>,
}

impl PartialEq for LiveProtoIc {
    fn eq(&self, other: &Self) -> bool {
        self.cell_ptr == other.cell_ptr
            && self.expected_version == other.expected_version
            && self.expected_proto_idx == other.expected_proto_idx
            && self.holder_idx == other.holder_idx
            && self.holder_slot == other.holder_slot
            && self.getter_proto_id == other.getter_proto_id
            && self.fast_getter_id == other.fast_getter_id
            && self.receiver_shape == other.receiver_shape
            && self.getter_bits == other.getter_bits
    }
}

impl Eq for LiveProtoIc {}

impl LiveProtoIc {
    /// Returns an empty or GC-cleared prototype IC slot.
    #[inline]
    pub fn empty() -> Self {
        Self {
            cell_ptr: invalid_cell_version_ptr() as usize,
            expected_version: u32::MAX,
            expected_proto_idx: 0,
            holder_idx: 0,
            holder_slot: 0,
            getter_proto_id: u32::MAX,
            fast_getter_id: u32::MAX,
            receiver_shape: 0,
            getter_bits: 0,
            cell: None,
        }
    }

    /// Builds a live mirror from a recorded [`ProtoIcEntry`].
    #[inline]
    pub fn from_entry(entry: &ProtoIcEntry) -> Self {
        if entry.getter.is_some()
            && entry.getter_proto_id.is_none()
            && entry.fast_getter_id.is_none()
        {
            return Self::empty();
        }
        if entry.holder_handle.index() == 0 {
            return Self::empty();
        }
        let Some(guard) = entry.cell.as_ref() else {
            return Self::empty();
        };
        let expected_proto_idx = match entry.expected_proto {
            Some(h) => h.index(),
            None => crate::heap::FAST_META_NO_PROTO,
        };
        let getter_proto_id = entry.getter_proto_id.unwrap_or(u32::MAX);
        let fast_getter_id = entry.fast_getter_id.unwrap_or(u32::MAX);
        let getter_bits = entry.getter.map_or(0, JsValue::to_bits);
        Self {
            cell_ptr: guard.version_ptr() as usize,
            expected_version: guard.version,
            expected_proto_idx,
            holder_idx: entry.holder_handle.index(),
            holder_slot: entry.holder_slot,
            getter_proto_id,
            fast_getter_id,
            receiver_shape: entry.receiver_shape.0,
            getter_bits,
            cell: Some(Arc::clone(&guard.cell)),
        }
    }
}

/// Cached shape-transition entry for adding a new own property (inline or overflow) to an ordinary object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionIcEntry {
    /// Receiver shape before adding the property.
    pub old_shape: ShapeId,
    /// Receiver shape after adding the property.
    pub new_shape: ShapeId,
    /// Slot index written (may be `>= INLINE_PROP_SLOTS` for overflow storage).
    pub slot: u32,
    /// Receiver's immediate `[[Prototype]]` handle (`None` for `null` prototype).
    pub proto: Option<Handle>,
    /// Validity cell protecting `proto`'s chain (`None` when `proto` is `None`).
    pub cell: Option<ValidityCellGuard>,
    /// True when `proto` is a clean non-dict direct child of `Object.prototype` (e.g. a class
    /// prototype), enabling shape sharing across repeated class expression evaluations.
    pub proto_is_obj_proto_child: bool,
}

impl TransitionIcEntry {
    /// Returns `true` if the entry's validity cell has not changed.
    #[inline]
    pub fn is_cell_valid(&self) -> bool {
        self.cell.as_ref().is_none_or(ValidityCellGuard::is_valid)
    }
}

/// Hit/miss counters for an inline cache site or aggregated across a VM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IcStats {
    /// Number of lookups resolved directly from the inline cache.
    pub hits: u64,
    /// Number of lookups that missed the cache.
    pub misses: u64,
}

/// Inline cache attached to a property get/set bytecode instruction.
#[derive(Debug, Clone)]
pub struct PropertyIc {
    state: IcState,
    entries: [IcEntry; MAX_POLY_ENTRIES],
    len: u8,
    proto_entries: [Option<ProtoIcEntry>; MAX_POLY_ENTRIES],
    proto_count: u8,
    setter_entries: [Option<ProtoSetterIcEntry>; MAX_POLY_ENTRIES],
    setter_count: u8,
    transitions: [Option<TransitionIcEntry>; MAX_POLY_ENTRIES],
    transition_count: u8,
}

impl Default for PropertyIc {
    fn default() -> Self {
        Self::new()
    }
}

impl PropertyIc {
    /// Creates an uninitialized inline cache.
    pub const fn new() -> Self {
        const EMPTY: IcEntry = IcEntry {
            shape: ShapeId(0),
            slot: 0,
        };
        Self {
            state: IcState::Uninitialized,
            entries: [EMPTY; MAX_POLY_ENTRIES],
            len: 0,
            proto_entries: [const { None }; MAX_POLY_ENTRIES],
            proto_count: 0,
            setter_entries: [const { None }; MAX_POLY_ENTRIES],
            setter_count: 0,
            transitions: [const { None }; MAX_POLY_ENTRIES],
            transition_count: 0,
        }
    }

    /// Returns the first cached shape-transition entry, if any.
    #[inline]
    pub fn transition_entry(&self) -> Option<&TransitionIcEntry> {
        self.transitions[0].as_ref()
    }

    /// Returns all polymorphic shape-transition cache slots.
    #[inline]
    pub const fn transition_entries(&self) -> &[Option<TransitionIcEntry>; MAX_POLY_ENTRIES] {
        &self.transitions
    }

    /// Returns the total number of cached shape entries across data, proto, setter, and transition slots.
    #[inline]
    pub fn shape_count(&self) -> usize {
        self.len as usize
            + self.proto_count as usize
            + self.setter_count as usize
            + self.transition_count as usize
    }

    /// Returns the number of populated shape-transition cache entries.
    #[inline]
    pub const fn transition_count(&self) -> usize {
        self.transition_count as usize
    }

    /// Looks up a cached shape-transition entry matching shape and prototype with a valid cell.
    #[inline]
    pub fn lookup_transition(
        &self,
        old_shape: ShapeId,
        proto: Option<Handle>,
    ) -> Option<&TransitionIcEntry> {
        let count = self.transition_count as usize;
        for slot in &self.transitions[..count] {
            if let Some(entry) = slot.as_ref()
                && entry.old_shape == old_shape
                && entry.proto == proto
                && entry.is_cell_valid()
            {
                return Some(entry);
            }
        }
        None
    }

    /// Records a shape-transition entry for this site (up to [`MAX_POLY_ENTRIES`]).
    ///
    /// Returns `true` when the cached entries were newly populated or updated.
    #[inline]
    pub fn record_transition(&mut self, entry: TransitionIcEntry) -> bool {
        let mut write = 0usize;
        let count = self.transition_count as usize;
        for i in 0..count {
            if let Some(existing) = self.transitions[i].take()
                && existing.is_cell_valid()
            {
                self.transitions[write] = Some(existing);
                write += 1;
            }
        }
        self.transition_count = write as u8;
        for slot in &mut self.transitions[..write] {
            if let Some(existing) = slot
                && existing.old_shape == entry.old_shape
                && existing.proto == entry.proto
            {
                if *existing == entry {
                    return false;
                }
                *existing = entry;
                return true;
            }
        }
        if write < MAX_POLY_ENTRIES {
            self.transitions[write] = Some(entry);
            self.transition_count = (write + 1) as u8;
            true
        } else {
            self.transitions[MAX_POLY_ENTRIES - 1] = Some(entry);
            true
        }
    }

    /// Clears all cached shape-transition entries for this site.
    #[inline]
    pub fn clear_transitions(&mut self) {
        self.transitions = [const { None }; MAX_POLY_ENTRIES];
        self.transition_count = 0;
    }

    /// Returns the first cached prototype-chain entry, if any.
    #[inline]
    pub fn proto_entry(&self) -> Option<&ProtoIcEntry> {
        self.proto_entries[0].as_ref()
    }

    /// Returns all polymorphic prototype-chain cache slots.
    #[inline]
    pub const fn proto_entries(&self) -> &[Option<ProtoIcEntry>; MAX_POLY_ENTRIES] {
        &self.proto_entries
    }

    /// Returns the number of populated prototype-chain cache entries.
    #[inline]
    pub const fn proto_count(&self) -> usize {
        self.proto_count as usize
    }

    /// Sweeps dead weak handles from prototype-chain entries while preserving
    /// reload-surviving 1-hop `proto_shape` data entries. Returns `true` if any
    /// handle was cleared or entry removed.
    pub fn sweep_proto_handles(&mut self, mut is_live: impl FnMut(Handle) -> bool) -> bool {
        let mut changed = false;
        let mut write = 0usize;
        let count = self.proto_count as usize;
        for i in 0..count {
            let Some(mut entry) = self.proto_entries[i].take() else {
                continue;
            };
            let holder_dead = entry.holder_handle.index() != 0 && !is_live(entry.holder_handle);
            let expected_proto_dead = entry.expected_proto.is_some_and(|h| !is_live(h));
            let getter_dead = entry
                .getter
                .and_then(JsValue::as_handle)
                .is_some_and(|h| !is_live(h));
            if holder_dead || expected_proto_dead || getter_dead {
                changed = true;
                if entry.receiver_kind == HeapKind::Object
                    && entry.proto_shape.is_some()
                    && entry.getter.is_none()
                {
                    entry.expected_proto = None;
                    entry.holder_handle = Handle::new(HeapKind::Object, 0);
                    entry.cell = None;
                    self.proto_entries[write] = Some(entry);
                    write += 1;
                }
            } else {
                self.proto_entries[write] = Some(entry);
                write += 1;
            }
        }
        self.proto_count = write as u8;
        changed
    }

    /// Records a prototype-chain cache entry for this site (up to [`MAX_POLY_ENTRIES`]).
    ///
    /// Returns `true` when the cached entries were newly populated or updated.
    #[inline]
    pub fn record_proto(&mut self, entry: ProtoIcEntry) -> bool {
        let mut write = 0usize;
        let count = self.proto_count as usize;
        for i in 0..count {
            if let Some(existing) = self.proto_entries[i].take()
                && existing.is_cell_valid()
            {
                self.proto_entries[write] = Some(existing);
                write += 1;
            }
        }
        self.proto_count = write as u8;
        for slot in &mut self.proto_entries[..write] {
            if let Some(existing) = slot
                && existing.receiver_kind == entry.receiver_kind
                && existing.receiver_shape == entry.receiver_shape
                && (existing.expected_proto == entry.expected_proto
                    || (existing.expected_proto.is_none()
                        && existing.proto_shape.is_some()
                        && existing.proto_shape == entry.proto_shape))
                && (entry.expected_proto.is_some()
                    || entry.proto_shape.is_some()
                    || (existing.holder_slot == entry.holder_slot
                        && existing.getter_proto_id == entry.getter_proto_id))
            {
                if *existing == entry {
                    return false;
                }
                *existing = entry;
                return true;
            }
        }
        if write < MAX_POLY_ENTRIES {
            self.proto_entries[write] = Some(entry);
            self.proto_count = (write + 1) as u8;
            true
        } else {
            self.proto_entries[MAX_POLY_ENTRIES - 1] = Some(entry);
            true
        }
    }

    /// Clears all cached prototype-chain getter/data and setter entries for this site.
    #[inline]
    pub fn clear_proto(&mut self) {
        self.proto_entries = [const { None }; MAX_POLY_ENTRIES];
        self.proto_count = 0;
        self.setter_entries = [const { None }; MAX_POLY_ENTRIES];
        self.setter_count = 0;
    }

    /// Returns all polymorphic prototype-chain setter cache slots.
    #[inline]
    pub const fn setter_entries(&self) -> &[Option<ProtoSetterIcEntry>; MAX_POLY_ENTRIES] {
        &self.setter_entries
    }

    /// Returns the number of populated prototype-chain setter cache entries.
    #[inline]
    pub const fn setter_count(&self) -> usize {
        self.setter_count as usize
    }

    /// Looks up a cached prototype-chain setter matching receiver shape and prototype with a valid cell.
    #[inline]
    pub fn lookup_proto_setter(
        &self,
        receiver_shape: ShapeId,
        expected_proto: Option<Handle>,
    ) -> Option<&ProtoSetterIcEntry> {
        let count = self.setter_count as usize;
        for slot in &self.setter_entries[..count] {
            if let Some(entry) = slot.as_ref()
                && entry.receiver_shape == receiver_shape
                && entry.expected_proto == expected_proto
                && entry.is_cell_valid()
            {
                return Some(entry);
            }
        }
        None
    }

    /// Records a prototype-chain accessor setter cache entry (up to [`MAX_POLY_ENTRIES`]).
    ///
    /// Returns `true` when the cached entries were newly populated or updated.
    #[inline]
    pub fn record_proto_setter(&mut self, entry: ProtoSetterIcEntry) -> bool {
        let mut write = 0usize;
        let count = self.setter_count as usize;
        for i in 0..count {
            if let Some(existing) = self.setter_entries[i].take()
                && existing.is_cell_valid()
            {
                self.setter_entries[write] = Some(existing);
                write += 1;
            }
        }
        self.setter_count = write as u8;
        for slot in &mut self.setter_entries[..write] {
            if let Some(existing) = slot
                && existing.receiver_shape == entry.receiver_shape
                && existing.expected_proto == entry.expected_proto
                && (entry.expected_proto.is_some()
                    || (existing.holder_slot == entry.holder_slot
                        && existing.setter_proto_id == entry.setter_proto_id))
            {
                if *existing == entry {
                    return false;
                }
                *existing = entry;
                return true;
            }
        }
        if write < MAX_POLY_ENTRIES {
            self.setter_entries[write] = Some(entry);
            self.setter_count = (write + 1) as u8;
            true
        } else {
            false
        }
    }

    /// Clears only the cached prototype-chain setter entries for this site.
    #[inline]
    pub fn clear_proto_setters(&mut self) {
        self.setter_entries = [const { None }; MAX_POLY_ENTRIES];
        self.setter_count = 0;
    }

    /// Returns the current cache state.
    #[inline]
    pub const fn state(&self) -> IcState {
        self.state
    }

    /// Returns the active cached shape-to-slot entries.
    #[inline]
    pub fn entries(&self) -> &[IcEntry] {
        &self.entries[..self.len as usize]
    }

    /// Returns the sole cached entry when this site is in [`IcState::Monomorphic`].
    #[inline]
    pub fn monomorphic_entry(&self) -> Option<IcEntry> {
        if self.state == IcState::Monomorphic && self.len == 1 {
            Some(self.entries[0])
        } else {
            None
        }
    }

    /// Looks up `shape` in this cache.
    #[inline]
    pub fn lookup(&self, shape: ShapeId) -> Option<u32> {
        if self.state == IcState::Megamorphic {
            return None;
        }
        let len = self.len as usize;
        for entry in &self.entries[..len] {
            if entry.shape == shape {
                return Some(entry.slot);
            }
        }
        None
    }

    /// Records a shape-to-slot mapping, advancing the IC state machine as needed.
    ///
    /// Returns `true` when a new monomorphic or polymorphic entry was added.
    pub fn record(&mut self, shape: ShapeId, slot: u32) -> bool {
        if self.state == IcState::Megamorphic {
            return false;
        }
        let len = self.len as usize;
        for entry in &mut self.entries[..len] {
            if entry.shape == shape {
                entry.slot = slot;
                return false;
            }
        }
        match self.state {
            IcState::Uninitialized => {
                self.entries[0] = IcEntry { shape, slot };
                self.len = 1;
                self.state = IcState::Monomorphic;
                true
            }
            IcState::Monomorphic | IcState::Polymorphic => {
                if len < MAX_POLY_ENTRIES {
                    self.entries[len] = IcEntry { shape, slot };
                    self.len = (len + 1) as u8;
                    self.state = IcState::Polymorphic;
                    true
                } else {
                    self.len = 0;
                    self.state = IcState::Megamorphic;
                    false
                }
            }
            IcState::Megamorphic => false,
        }
    }
}

/// Compact 16-byte inline cache slot stored per property access site on `FunctionProto`.
///
/// Cold sites stay [`IcSlot::Empty`] (0 heap bytes). Monomorphic own-property data sites
/// stay inline in [`IcSlot::MonoOwn`] (0 heap bytes). A heap-allocated [`PropertyIc`] box
/// is created only on the first polymorphic, megamorphic, prototype, setter, or transition entry.
#[derive(Debug, Clone, Default)]
pub enum IcSlot {
    /// No feedback recorded yet.
    #[default]
    Empty,
    /// Single own-property data slot cached inline without heap allocation.
    MonoOwn(IcEntry),
    /// Full heap-allocated cache for polymorphic, megamorphic, prototype, setter, or transition feedback.
    Full(Box<PropertyIc>),
}

impl IcSlot {
    /// Returns `true` when this slot holds no feedback.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Returns a reference to the heap-allocated [`PropertyIc`], if promoted.
    #[inline]
    pub fn as_full(&self) -> Option<&PropertyIc> {
        match self {
            Self::Full(ic) => Some(ic),
            Self::Empty | Self::MonoOwn(_) => None,
        }
    }

    /// Promotes this slot to [`IcSlot::Full`] if needed and returns a mutable reference
    /// together with the newly allocated heap bytes (`size_of::<PropertyIc>()` if newly
    /// boxed, otherwise `0`).
    ///
    /// Any existing [`IcSlot::MonoOwn`] entry is preserved in the newly allocated [`PropertyIc`].
    #[inline]
    pub fn as_full_mut_with_delta(&mut self) -> (&mut PropertyIc, usize) {
        let mut delta = 0;
        loop {
            match self {
                Self::Full(ic) => return (ic, delta),
                Self::Empty => {
                    *self = Self::Full(Box::default());
                    delta = std::mem::size_of::<PropertyIc>();
                }
                Self::MonoOwn(entry) => {
                    let mut full = Box::<PropertyIc>::default();
                    full.record(entry.shape, entry.slot);
                    *self = Self::Full(full);
                    delta = std::mem::size_of::<PropertyIc>();
                }
            }
        }
    }

    /// Promotes this slot to [`IcSlot::Full`] if needed and returns a mutable reference.
    ///
    /// Any existing [`IcSlot::MonoOwn`] entry is preserved in the newly allocated [`PropertyIc`].
    #[inline]
    pub fn as_full_mut(&mut self) -> &mut PropertyIc {
        self.as_full_mut_with_delta().0
    }

    /// Returns the current cache state for this slot.
    #[inline]
    pub fn state(&self) -> IcState {
        match self {
            Self::Empty => IcState::Uninitialized,
            Self::MonoOwn(_) => IcState::Monomorphic,
            Self::Full(ic) => ic.state(),
        }
    }

    /// Returns the active cached own-property shape-to-slot entries.
    #[inline]
    pub fn entries(&self) -> &[IcEntry] {
        match self {
            Self::Empty => &[],
            Self::MonoOwn(entry) => std::slice::from_ref(entry),
            Self::Full(ic) => ic.entries(),
        }
    }

    /// Returns the sole cached own-property entry when monomorphic.
    #[inline]
    pub fn monomorphic_entry(&self) -> Option<IcEntry> {
        match self {
            Self::Empty => None,
            Self::MonoOwn(entry) => Some(*entry),
            Self::Full(ic) => ic.monomorphic_entry(),
        }
    }

    /// Looks up `shape` in this slot without allocating.
    #[inline]
    pub fn lookup(&self, shape: ShapeId) -> Option<u32> {
        match self {
            Self::Empty => None,
            Self::MonoOwn(entry) => (entry.shape == shape).then_some(entry.slot),
            Self::Full(ic) => ic.lookup(shape),
        }
    }

    /// Records an own-property shape-to-slot mapping and returns `(changed, added_heap_bytes)`.
    ///
    /// Stays inline for the first shape; promotes to [`IcSlot::Full`] on the second shape.
    #[inline]
    pub fn record_with_delta(&mut self, shape: ShapeId, slot: u32) -> (bool, usize) {
        match self {
            Self::Empty => {
                *self = Self::MonoOwn(IcEntry { shape, slot });
                (true, 0)
            }
            Self::MonoOwn(entry) if entry.shape == shape => {
                entry.slot = slot;
                (false, 0)
            }
            Self::MonoOwn(_) => {
                let (ic, delta) = self.as_full_mut_with_delta();
                (ic.record(shape, slot), delta)
            }
            Self::Full(ic) => (ic.record(shape, slot), 0),
        }
    }

    /// Records an own-property shape-to-slot mapping.
    ///
    /// Stays inline for the first shape; promotes to [`IcSlot::Full`] on the second shape.
    /// Returns `true` when a new monomorphic or polymorphic entry was added.
    #[inline]
    pub fn record(&mut self, shape: ShapeId, slot: u32) -> bool {
        self.record_with_delta(shape, slot).0
    }

    /// Returns the first cached prototype-chain entry, if any.
    #[inline]
    pub fn proto_entry(&self) -> Option<&ProtoIcEntry> {
        self.as_full().and_then(PropertyIc::proto_entry)
    }

    /// Returns the number of populated prototype-chain cache entries.
    #[inline]
    pub fn proto_count(&self) -> usize {
        self.as_full().map_or(0, PropertyIc::proto_count)
    }

    /// Returns the first cached shape-transition entry, if any.
    #[inline]
    pub fn transition_entry(&self) -> Option<&TransitionIcEntry> {
        self.as_full().and_then(PropertyIc::transition_entry)
    }

    /// Looks up a cached shape-transition entry without allocating.
    #[inline]
    pub fn lookup_transition(
        &self,
        old_shape: ShapeId,
        proto: Option<Handle>,
    ) -> Option<&TransitionIcEntry> {
        self.as_full()
            .and_then(|ic| ic.lookup_transition(old_shape, proto))
    }

    /// Looks up a cached prototype-chain setter without allocating.
    #[inline]
    pub fn lookup_proto_setter(
        &self,
        receiver_shape: ShapeId,
        expected_proto: Option<Handle>,
    ) -> Option<&ProtoSetterIcEntry> {
        self.as_full()
            .and_then(|ic| ic.lookup_proto_setter(receiver_shape, expected_proto))
    }

    /// Records a prototype-chain entry, promoting to [`IcSlot::Full`] on demand.
    #[inline]
    pub fn record_proto(&mut self, entry: ProtoIcEntry) -> bool {
        self.as_full_mut().record_proto(entry)
    }

    /// Records a prototype-chain setter entry, promoting to [`IcSlot::Full`] on demand.
    #[inline]
    pub fn record_proto_setter(&mut self, entry: ProtoSetterIcEntry) -> bool {
        self.as_full_mut().record_proto_setter(entry)
    }

    /// Records a shape-transition entry, promoting to [`IcSlot::Full`] on demand,
    /// and returns `(changed, added_heap_bytes)`.
    #[inline]
    pub fn record_transition_with_delta(&mut self, entry: TransitionIcEntry) -> (bool, usize) {
        let (ic, delta) = self.as_full_mut_with_delta();
        (ic.record_transition(entry), delta)
    }

    /// Records a shape-transition entry, promoting to [`IcSlot::Full`] on demand.
    #[inline]
    pub fn record_transition(&mut self, entry: TransitionIcEntry) -> bool {
        self.record_transition_with_delta(entry).0
    }

    /// Clears all cached prototype-chain getter/data and setter entries, if allocated.
    #[inline]
    pub fn clear_proto(&mut self) {
        if let Self::Full(ic) = self {
            ic.clear_proto();
        }
    }

    /// Clears all cached shape-transition entries, if allocated.
    #[inline]
    pub fn clear_transitions(&mut self) {
        if let Self::Full(ic) = self {
            ic.clear_transitions();
        }
    }

    /// Returns heap bytes owned by this slot's boxed [`PropertyIc`] (0 if inline or empty).
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Full(_) => std::mem::size_of::<PropertyIc>(),
            Self::Empty | Self::MonoOwn(_) => 0,
        }
    }
}

/// Identifies hot intrinsic builtins eligible for call-site specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinId {
    /// `Array.prototype.push`
    ArrayPush,
    /// `Array.prototype.pop`
    ArrayPop,
    /// `String.prototype.slice`
    StringSlice,
    /// `String.prototype.charAt`
    StringCharAt,
    /// `String.prototype.charCodeAt`
    StringCharCodeAt,
    /// `Math.abs`
    MathAbs,
    /// `Math.floor`
    MathFloor,
    /// `Math.min`
    MathMin,
    /// `Math.max`
    MathMax,
    /// `Math.sqrt`
    MathSqrt,
    /// `Math.sin`
    MathSin,
    /// `Math.cos`
    MathCos,
    /// `Math.imul`
    MathImul,
    /// `Object.assign`
    ObjectAssign,
    /// `RegExp.prototype.test`
    RegExpTest,
    /// `RegExp.prototype.exec`
    RegExpExec,
    /// `String.prototype.replace`
    StringReplace,
    /// `RegExp.prototype[Symbol.replace]`
    RegExpSymbolReplace,
    /// `RegExp.prototype[Symbol.split]`
    RegExpSymbolSplit,
    /// `Map.prototype.get`
    MapGet,
    /// `Map.prototype.set`
    MapSet,
    /// `Map.prototype.has`
    MapHas,
    /// `Set.prototype.has`
    SetHas,
    /// `Set.prototype.add`
    SetAdd,
    /// `Array.prototype.join`
    ArrayJoin,
    /// `Array.prototype.slice`
    ArraySlice,
    /// `Array.prototype.filter`
    ArrayFilter,
    /// `Array.prototype.map`
    ArrayMap,
    /// `Array.prototype.forEach`
    ArrayForEach,
    /// `Array.prototype.reduce`
    ArrayReduce,
    /// `Array.prototype.some`
    ArraySome,
    /// `Array.prototype.every`
    ArrayEvery,
    /// `Array.prototype.find`
    ArrayFind,
    /// `Array.prototype.findIndex`
    ArrayFindIndex,
    /// `Array.isArray`
    ArrayIsArray,
    /// `Object.prototype.hasOwnProperty`
    ObjectHasOwnProperty,
    /// `String.prototype.indexOf`
    StringIndexOf,
    /// `String.prototype.toLowerCase`
    StringToLowerCase,
    /// `String.prototype.split`
    StringSplit,
    /// `String` constructor
    StringCtor,
    /// `parseInt`
    ParseInt,
    /// `Map` constructor
    MapCtor,
    /// `Array` constructor
    ArrayCtor,
}

/// Number of variants in [`BuiltinId`].
pub const BUILTIN_ID_COUNT: usize = 43;

impl BuiltinId {
    /// Returns the dense table index (`0..BUILTIN_ID_COUNT`) for this intrinsic.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Monomorphic/polymorphic callee target tracked by a [`CallIc`] site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CallTarget {
    /// No callee has been observed at this site yet.
    #[default]
    Uninitialized,
    /// Exactly one JS [`crate::bytecode::FunctionProto`] has been observed.
    JsProto {
        /// Observed prototype identifier.
        proto_id: u32,
    },
    /// Between two and [`MAX_POLY_ENTRIES`] distinct JS function prototypes observed.
    PolyJs {
        /// Observed prototype identifiers (only `targets[..len as usize]` are valid).
        targets: [u32; MAX_POLY_ENTRIES],
        /// Number of valid entries in `targets` (`2..=MAX_POLY_ENTRIES`).
        len: u8,
    },
    /// Exactly one tagged native intrinsic has been observed.
    NativeBuiltin {
        /// Observed intrinsic identifier.
        id: BuiltinId,
    },
    /// Exactly one `this`-receiving host method callable has been observed.
    HostMethod {
        /// Index into `Vm::natives`.
        native_id: u32,
        /// NaN-boxed handle bits of the observed callee.
        callee_bits: u64,
    },
    /// Exactly one V8-style fast host method callable has been observed.
    FastHost {
        /// Index into `Vm::fast_hosts`.
        fast_id: u32,
        /// NaN-boxed handle bits of the observed callee.
        callee_bits: u64,
    },
    /// Exactly one `Function.prototype.bind` wrapper targeting a JS [`crate::bytecode::FunctionProto`].
    BoundFn {
        /// NaN-boxed handle bits of the bound function (`HeapKind::NativeFn`).
        callee_bits: u64,
        /// `proto_id` of the underlying JS function target.
        target_proto_id: u32,
    },
    /// Multiple distinct targets or an untagged callable were observed.
    Polymorphic,
}

/// Cached direct-call metadata for a monomorphic `Function.prototype.bind` call site.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundCallIc {
    /// NaN-boxed handle bits of the bound wrapper (`HeapKind::NativeFn`).
    pub callee_bits: u64,
    /// `proto_id` of the underlying JS function target.
    pub target_proto_id: u32,
    /// NaN-boxed handle bits of the underlying JS function target (`HeapKind::Function`).
    pub target_bits: u64,
    /// Bound `this` argument passed to the target.
    pub bound_this_bits: u64,
    /// Number of inline bound arguments stored in `bound_args` (`0..=4`).
    pub bound_argc: u8,
    /// Inline bound arguments prepended before call-site arguments.
    pub bound_args: [u64; 4],
}

impl BoundCallIc {
    /// Empty or GC-cleared bound-call cache entry.
    pub const EMPTY: Self = Self {
        callee_bits: 0,
        target_proto_id: 0,
        target_bits: 0,
        bound_this_bits: 0,
        bound_argc: 0,
        bound_args: [0; 4],
    };
}

/// Inline call-site feedback tracking the observed callee target and invocation count.
#[derive(Debug, Clone, Copy, Default)]
pub struct CallIc {
    /// Observed target classification at this call site.
    pub target: CallTarget,
    /// Total number of calls recorded at this site (saturating).
    pub call_count: u32,
}

impl CallIc {
    /// Records a call to a JS function with the given `proto_id`.
    ///
    /// Returns `true` when `target` transitioned (caller should bump `ic_epoch`).
    pub fn record_js_proto(&mut self, proto_id: u32) -> bool {
        match self.target {
            CallTarget::Uninitialized => {
                self.target = CallTarget::JsProto { proto_id };
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::JsProto { proto_id: prev } if prev == proto_id => false,
            CallTarget::JsProto { proto_id: prev } => {
                self.target = CallTarget::PolyJs {
                    targets: [prev, proto_id, 0, 0, 0, 0, 0, 0],
                    len: 2,
                };
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::PolyJs { mut targets, len } => {
                let n = len as usize;
                if targets[..n].contains(&proto_id) {
                    return false;
                }
                if n < MAX_POLY_ENTRIES {
                    targets[n] = proto_id;
                    self.target = CallTarget::PolyJs {
                        targets,
                        len: (n + 1) as u8,
                    };
                } else {
                    self.target = CallTarget::Polymorphic;
                }
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::Polymorphic => false,
            _ => {
                self.target = CallTarget::Polymorphic;
                self.call_count = self.call_count.saturating_add(1);
                true
            }
        }
    }

    /// Records a call to a tagged native intrinsic.
    ///
    /// Returns `true` when `target` transitioned (caller should bump `ic_epoch`).
    pub fn record_builtin(&mut self, id: BuiltinId) -> bool {
        match self.target {
            CallTarget::Uninitialized => {
                self.target = CallTarget::NativeBuiltin { id };
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::NativeBuiltin { id: prev } if prev == id => false,
            CallTarget::Polymorphic => false,
            _ => {
                self.target = CallTarget::Polymorphic;
                self.call_count = self.call_count.saturating_add(1);
                true
            }
        }
    }

    /// Records a call to a `this`-receiving host method callable.
    ///
    /// Returns `true` when `target` transitioned (caller should bump `ic_epoch`).
    pub fn record_host_method(&mut self, native_id: u32, callee_bits: u64) -> bool {
        match self.target {
            CallTarget::Uninitialized => {
                self.target = CallTarget::HostMethod {
                    native_id,
                    callee_bits,
                };
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::HostMethod {
                native_id: prev_id,
                callee_bits: prev_bits,
            } if prev_id == native_id && prev_bits == callee_bits => false,
            CallTarget::Polymorphic => false,
            _ => {
                self.target = CallTarget::Polymorphic;
                self.call_count = self.call_count.saturating_add(1);
                true
            }
        }
    }

    /// Records a call to a V8-style fast host method callable.
    ///
    /// Returns `true` when `target` transitioned (caller should bump `ic_epoch`).
    pub fn record_fast_host(&mut self, fast_id: u32, callee_bits: u64) -> bool {
        match self.target {
            CallTarget::Uninitialized => {
                self.target = CallTarget::FastHost {
                    fast_id,
                    callee_bits,
                };
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::FastHost {
                fast_id: prev_id,
                callee_bits: prev_bits,
            } if prev_id == fast_id && prev_bits == callee_bits => false,
            CallTarget::Polymorphic => false,
            _ => {
                self.target = CallTarget::Polymorphic;
                self.call_count = self.call_count.saturating_add(1);
                true
            }
        }
    }

    /// Records a call to a `Function.prototype.bind` wrapper targeting a JS function.
    ///
    /// Returns `true` when `target` transitioned (caller should bump `ic_epoch`).
    pub fn record_bound_fn(&mut self, callee_bits: u64, target_proto_id: u32) -> bool {
        match self.target {
            CallTarget::Uninitialized => {
                self.target = CallTarget::BoundFn {
                    callee_bits,
                    target_proto_id,
                };
                self.call_count = self.call_count.saturating_add(1);
                true
            }
            CallTarget::BoundFn {
                callee_bits: prev_bits,
                target_proto_id: prev_pid,
            } if prev_bits == callee_bits && prev_pid == target_proto_id => false,
            CallTarget::BoundFn {
                callee_bits: prev_bits,
                target_proto_id: prev_pid,
            } if prev_pid == target_proto_id => {
                self.target = CallTarget::BoundFn {
                    callee_bits,
                    target_proto_id,
                };
                prev_bits != callee_bits
            }
            CallTarget::Polymorphic => false,
            _ => {
                self.target = CallTarget::Polymorphic;
                self.call_count = self.call_count.saturating_add(1);
                true
            }
        }
    }

    /// Records a call to an untagged native or non-function callable.
    pub fn record_other(&mut self) -> bool {
        if self.target == CallTarget::Polymorphic {
            false
        } else {
            self.target = CallTarget::Polymorphic;
            self.call_count = self.call_count.saturating_add(1);
            true
        }
    }
}

/// Flat 16-byte cell backing a script-level `let`/`const`/`class` global lexical binding.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlobalLexCell {
    /// Raw NaN-boxed `JsValue` bits of the binding (undefined while uninitialized).
    pub value_bits: u64,
    /// `1` once initialized, `0` while in the Temporal Dead Zone (TDZ).
    pub initialized: u8,
    /// `1` for `const` bindings, `0` for mutable `let`/`class` bindings.
    pub is_const: u8,
    /// Padding to keep `GlobalLexCell` 16 bytes (8-byte aligned).
    pub _pad: [u8; 6],
}

impl GlobalLexCell {
    /// Uninitialized TDZ cell value (`undefined`, `initialized = 0`).
    pub const UNINITIALIZED: Self = Self {
        value_bits: JsValue::undefined().to_bits(),
        initialized: 0,
        is_const: 0,
        _pad: [0; 6],
    };
}

const _: () = assert!(std::mem::size_of::<GlobalLexCell>() == 16);

/// Two-entry MRU slot in the epoch-gated `GetGlobal` inline cache so scripts
/// shared across two realms do not thrash a single entry per bytecode site,
/// plus direct `globalThis` data-property slot caching guarded by `global_struct_epoch`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlobalIcSlot {
    /// Most recently hit `(epoch, value)` pair.
    pub e0: GlobalIcEntry,
    /// Second most recently hit `(epoch, value)` pair.
    pub e1: GlobalIcEntry,
    /// Slot index in the active realm's `global_lex_cells` (`u32::MAX` if not a lex global).
    pub lex_slot: u32,
    /// `1` if the lexical global at `lex_slot` is a `const` binding, `0` otherwise.
    pub lex_is_const: u8,
    /// `1` if `var_cell_ptr` points to a writable own data property, `0` if read-only.
    pub var_writable: u8,
    /// `1` if `var_struct_epoch` caches a known-missing global for `typeof` (`undefined`), `0` otherwise.
    pub missing_typeof: u8,
    /// Padding for 8-byte alignment before `var_cell_ptr`.
    pub _pad: [u8; 1],
    /// Direct pointer to the `u64` value slot on `globalThis` (`null` if none or dict-mode).
    pub var_cell_ptr: *mut u64,
    /// `Vm::global_struct_epoch` under which `var_cell_ptr` / `var_dict_idx` is valid (`0` = invalid).
    pub var_struct_epoch: u64,
    /// Entry index in realm 0 `globalThis`'s `DictProperties::entries` (`u32::MAX` if none).
    pub var_dict_idx: u32,
    /// Shape slot index on realm 0 `globalThis` (`u32::MAX` if dict-mode, lexical, or none).
    pub var_slot_idx: u32,
}

impl GlobalIcSlot {
    /// Empty slot with epochs set to `0`, values set to `undefined`, `lex_slot = u32::MAX`,
    /// and no cached `globalThis` slot pointer or dict index.
    pub const EMPTY: Self = Self {
        e0: GlobalIcEntry {
            epoch: 0,
            value: JsValue::undefined(),
        },
        e1: GlobalIcEntry {
            epoch: 0,
            value: JsValue::undefined(),
        },
        lex_slot: u32::MAX,
        lex_is_const: 0,
        var_writable: 0,
        missing_typeof: 0,
        _pad: [0; 1],
        var_cell_ptr: std::ptr::null_mut(),
        var_struct_epoch: 0,
        var_dict_idx: u32::MAX,
        var_slot_idx: u32::MAX,
    };
}

const _: () = assert!(std::mem::size_of::<GlobalIcSlot>() == 64);
