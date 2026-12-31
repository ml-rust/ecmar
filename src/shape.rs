//! Hidden classes (shapes) and transition trees for fast object property access.
//!
//! A shape fixes each own property's key, slot and attributes. Attribute changes
//! (`defineProperty`, `freeze`, `seal`) move the object to another shape, as in V8.
//!
//! Accessor slots: the shape marks the slot with [`SlotAttrs::ACCESSOR`]. The object
//! slot itself holds `undefined`. The getter/setter pair lives in the object's
//! accessor side table (`JsObject::accessors`), read and written only through
//! `Heap::accessor_pair` / `Heap::set_accessor_pair`. Raw slot readers therefore never
//! see an internal pair value.
//!
//! Shape id bits: the low 24 bits index the shape table. Bits 24..28 summarize the
//! attributes of every slot on the chain (see the `FLAG_*` constants on [`ShapeId`]).
//! Code that only holds a `ShapeId` (fast-meta, ICs, JIT guards) reads them in O(1).

use std::borrow::Cow;
use std::sync::Arc;

use crate::atom::{AtomTable, PropertyKey};
use crate::error::{EcmaError, EcmaResult};
use crate::fxhash::{FxHashMap, fx_map_with_capacity};
use crate::property::{PropertyAttributes, PropertyDescriptor, PropertyKind};

/// Maximum number of hidden classes permitted in a single [`ShapeTable`].
pub const MAX_SHAPES: usize = 65_536;

/// Max property count searched linearly in a [`DescriptorArray`] before building a hash index.
const LINEAR_KEY_THRESHOLD: usize = 8;

/// Max outgoing transitions stored inline on a [`Shape`] before promoting to a hash map.
const INLINE_TRANSITION_CAP: usize = 4;

/// Identifier of a hidden class inside a [`ShapeTable`], with attribute summary bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShapeId(pub u32);

impl ShapeId {
    /// Identifier of the empty root shape.
    pub const ROOT: Self = Self(0);

    /// Mask selecting the shape table index.
    pub const INDEX_MASK: u32 = (1 << 24) - 1;
    /// Some public slot is an accessor.
    pub const FLAG_ACCESSOR: u32 = 1 << 24;
    /// Some public slot is a non-writable data property.
    pub const FLAG_READONLY: u32 = 1 << 25;
    /// Some public slot has attributes other than writable, enumerable, configurable data.
    pub const FLAG_NON_DEFAULT: u32 = 1 << 26;
    /// Some slot holds a private name.
    pub const FLAG_PRIVATE: u32 = 1 << 27;
    /// Some slot is non-enumerable, an accessor, a private name, a symbol key, or an array-index key.
    /// When unset, `enum_keys[i]` maps 1-to-1 to own data slot `i`.
    pub const FLAG_NON_PACKED_ENUM: u32 = 1 << 28;
    /// Some public slot is non-configurable (`[[Configurable]] == false`).
    pub const FLAG_NON_CONFIGURABLE: u32 = 1 << 29;
    /// All summary flag bits.
    pub const FLAG_MASK: u32 = Self::FLAG_ACCESSOR
        | Self::FLAG_READONLY
        | Self::FLAG_NON_DEFAULT
        | Self::FLAG_PRIVATE
        | Self::FLAG_NON_PACKED_ENUM
        | Self::FLAG_NON_CONFIGURABLE;

    /// Returns the shape table index.
    #[inline]
    pub const fn index(self) -> usize {
        (self.0 & Self::INDEX_MASK) as usize
    }

    /// Returns `true` when a public slot is an accessor.
    #[inline]
    pub const fn has_accessor(self) -> bool {
        self.0 & Self::FLAG_ACCESSOR != 0
    }

    /// Returns `true` when a public slot is non-writable data.
    #[inline]
    pub const fn has_readonly(self) -> bool {
        self.0 & Self::FLAG_READONLY != 0
    }

    /// Returns `true` when every public slot is writable, enumerable, configurable data.
    #[inline]
    pub const fn is_plain(self) -> bool {
        self.0 & Self::FLAG_NON_DEFAULT == 0
    }

    /// Returns `true` when some slot holds a private name.
    #[inline]
    pub const fn has_private(self) -> bool {
        self.0 & Self::FLAG_PRIVATE != 0
    }

    /// Returns `true` when every public slot is default data and no private slot exists.
    ///
    /// Shape-copying fast paths (spread, `Object.assign`) require this.
    #[inline]
    pub const fn is_plain_public(self) -> bool {
        self.0 & (Self::FLAG_NON_DEFAULT | Self::FLAG_PRIVATE) == 0
    }

    /// Returns `true` when every own slot is an enumerable string-keyed data property
    /// in insertion order, so `enum_keys[i]` maps 1-to-1 to own data slot `i`.
    #[inline]
    pub const fn is_packed_enum(self) -> bool {
        self.0 & Self::FLAG_NON_PACKED_ENUM == 0
    }

    /// Returns `true` when some public slot is non-configurable.
    #[inline]
    pub const fn has_non_configurable(self) -> bool {
        self.0 & Self::FLAG_NON_CONFIGURABLE != 0
    }
}

/// Per-slot property attributes stored in a shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotAttrs(pub u8);

impl SlotAttrs {
    /// `[[Writable]]` (data slots only).
    pub const WRITABLE: u8 = 1;
    /// `[[Enumerable]]`.
    pub const ENUMERABLE: u8 = 2;
    /// `[[Configurable]]`.
    pub const CONFIGURABLE: u8 = 4;
    /// Accessor slot. The getter/setter pair lives in the object's accessor table.
    pub const ACCESSOR: u8 = 8;

    /// Writable, enumerable, configurable data.
    pub const DEFAULT: Self = Self(Self::WRITABLE | Self::ENUMERABLE | Self::CONFIGURABLE);
    /// Private field: writable data.
    pub const PRIVATE_FIELD: Self = Self(Self::WRITABLE);
    /// Private method: non-writable data.
    pub const PRIVATE_METHOD: Self = Self(0);
    /// Private accessor.
    pub const PRIVATE_ACCESSOR: Self = Self(Self::ACCESSOR);

    /// Builds slot attributes from descriptor attributes.
    #[inline]
    pub const fn from_attributes(attrs: PropertyAttributes, accessor: bool) -> Self {
        let mut bits = 0;
        if attrs.writable && !accessor {
            bits |= Self::WRITABLE;
        }
        if attrs.enumerable {
            bits |= Self::ENUMERABLE;
        }
        if attrs.configurable {
            bits |= Self::CONFIGURABLE;
        }
        if accessor {
            bits |= Self::ACCESSOR;
        }
        Self(bits)
    }

    /// Builds slot attributes from a full descriptor.
    #[inline]
    pub const fn from_descriptor(desc: &PropertyDescriptor) -> Self {
        Self::from_attributes(
            desc.attrs,
            matches!(desc.kind, PropertyKind::Accessor { .. }),
        )
    }

    /// Returns the descriptor attributes. Accessor slots report `writable: false`.
    #[inline]
    pub const fn to_attributes(self) -> PropertyAttributes {
        PropertyAttributes {
            writable: self.writable(),
            enumerable: self.enumerable(),
            configurable: self.configurable(),
        }
    }

    /// Returns `true` for writable data slots.
    #[inline]
    pub const fn writable(self) -> bool {
        self.0 & Self::WRITABLE != 0
    }

    /// Returns `true` for enumerable slots.
    #[inline]
    pub const fn enumerable(self) -> bool {
        self.0 & Self::ENUMERABLE != 0
    }

    /// Returns `true` for configurable slots.
    #[inline]
    pub const fn configurable(self) -> bool {
        self.0 & Self::CONFIGURABLE != 0
    }

    /// Returns `true` for accessor slots.
    #[inline]
    pub const fn is_accessor(self) -> bool {
        self.0 & Self::ACCESSOR != 0
    }

    /// Returns `true` for writable data slots that are not accessors.
    #[inline]
    pub const fn is_writable_data(self) -> bool {
        self.0 & (Self::WRITABLE | Self::ACCESSOR) == Self::WRITABLE
    }

    /// Returns a copy with `[[Configurable]]` cleared, and `[[Writable]]` too when `freeze`.
    #[inline]
    pub const fn sealed(self, freeze: bool) -> Self {
        let mut bits = self.0 & !Self::CONFIGURABLE;
        if freeze && !self.is_accessor() {
            bits &= !Self::WRITABLE;
        }
        Self(bits)
    }
}

impl Default for SlotAttrs {
    #[inline]
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Returns the shape-id summary flags contributed by one slot.
#[inline]
const fn slot_flags(key: PropertyKey, attrs: SlotAttrs) -> u32 {
    if key.is_private() {
        return ShapeId::FLAG_PRIVATE | ShapeId::FLAG_NON_PACKED_ENUM;
    }
    let mut flags = 0;
    if attrs.0 != SlotAttrs::DEFAULT.0 {
        flags |= ShapeId::FLAG_NON_DEFAULT;
    }
    if !attrs.configurable() {
        flags |= ShapeId::FLAG_NON_CONFIGURABLE;
    }
    if attrs.is_accessor() {
        flags |= ShapeId::FLAG_ACCESSOR | ShapeId::FLAG_NON_PACKED_ENUM;
    } else if !attrs.writable() {
        flags |= ShapeId::FLAG_READONLY;
    }
    if !matches!(key, PropertyKey::String(_)) || !attrs.enumerable() {
        flags |= ShapeId::FLAG_NON_PACKED_ENUM;
    }
    flags
}

/// Shared, append-only key and attribute array for a linear chain of shapes.
///
/// Shapes along a single unbranched chain share one `DescriptorArray` and expose
/// only their own prefix `keys[..own_count]`. Branching off a non-tip shape forks
/// a new `DescriptorArray`. Past [`LINEAR_KEY_THRESHOLD`] keys the array keeps a
/// key-to-slot hash index, filtered by `own_count` on lookup.
#[derive(Debug, Clone, Default)]
struct DescriptorArray {
    keys: Vec<PropertyKey>,
    attrs: Vec<SlotAttrs>,
    index: Option<FxHashMap<PropertyKey, u32>>,
}

impl DescriptorArray {
    #[inline]
    fn slot_of(&self, own_count: usize, key: PropertyKey) -> Option<u32> {
        let limit = own_count.min(self.keys.len());
        if limit > LINEAR_KEY_THRESHOLD
            && let Some(map) = &self.index
        {
            return map.get(&key).copied().filter(|&s| (s as usize) < limit);
        }
        self.keys[..limit]
            .iter()
            .position(|k| *k == key)
            .map(|i| i as u32)
    }

    fn push(&mut self, key: PropertyKey, attrs: SlotAttrs) -> u32 {
        let slot = self.keys.len() as u32;
        if let Some(map) = &mut self.index {
            map.insert(key, slot);
        } else if self.keys.len() >= LINEAR_KEY_THRESHOLD {
            let mut map = fx_map_with_capacity(self.keys.len() + 1);
            for (i, existing) in self.keys.iter().enumerate() {
                map.insert(*existing, i as u32);
            }
            map.insert(key, slot);
            self.index = Some(map);
        }
        self.keys.push(key);
        self.attrs.push(attrs);
        slot
    }

    fn fork_with(&self, prefix_len: usize, key: PropertyKey, attrs: SlotAttrs) -> Self {
        let limit = prefix_len.min(self.keys.len());
        let mut fresh = Self {
            keys: Vec::with_capacity(limit + 1),
            attrs: Vec::with_capacity(limit + 1),
            index: None,
        };
        for (k, a) in self.keys[..limit].iter().zip(&self.attrs[..limit]) {
            fresh.push(*k, *a);
        }
        fresh.push(key, attrs);
        fresh
    }
}

/// Transition edge label: the added key and its attributes.
type TransitionKey = (PropertyKey, SlotAttrs);

/// Outgoing transition edges from a [`Shape`].
#[derive(Debug, Clone)]
enum ShapeTransitions {
    /// Linearly scanned inline storage for low-fanout shapes (zero alloc when empty).
    Inline(Vec<(TransitionKey, ShapeId)>),
    /// Hash map storage once fanout exceeds [`INLINE_TRANSITION_CAP`].
    Map(FxHashMap<TransitionKey, ShapeId>),
}

impl Default for ShapeTransitions {
    fn default() -> Self {
        Self::Inline(Vec::new())
    }
}

impl ShapeTransitions {
    #[inline]
    fn get(&self, key: TransitionKey) -> Option<ShapeId> {
        match self {
            Self::Inline(entries) => entries.iter().find(|(k, _)| *k == key).map(|(_, id)| *id),
            Self::Map(map) => map.get(&key).copied(),
        }
    }

    fn insert(&mut self, key: TransitionKey, target: ShapeId) {
        match self {
            Self::Inline(entries) => {
                if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == key) {
                    *existing = target;
                    return;
                }
                if entries.len() < INLINE_TRANSITION_CAP {
                    entries.push((key, target));
                    return;
                }
                let mut map = fx_map_with_capacity(entries.len() + 1);
                for (k, id) in entries.drain(..) {
                    map.insert(k, id);
                }
                map.insert(key, target);
                *self = Self::Map(map);
            }
            Self::Map(map) => {
                map.insert(key, target);
            }
        }
    }
}

/// A single hidden class describing an object's property-to-slot layout.
#[derive(Debug, Clone)]
pub struct Shape {
    id: ShapeId,
    parent: Option<ShapeId>,
    /// Index into [`ShapeTable::descriptors`].
    desc_id: u32,
    /// Number of properties visible to this shape (`desc.keys[..own_count]`).
    own_count: u32,
    /// Whether this shape or any ancestor defines a `"__proto__"` own property.
    has_proto_key: bool,
    /// Cached outgoing transitions keyed by added property key and attributes.
    transitions: ShapeTransitions,
    /// Cached own enumerable keys in ECMAScript order: indices ascending, then strings.
    enum_cache: Option<Arc<[PropertyKey]>>,
}

impl Shape {
    /// Returns this shape's identifier.
    #[inline]
    pub const fn id(&self) -> ShapeId {
        self.id
    }

    /// Returns the parent shape if this shape is not the root.
    #[inline]
    pub const fn parent(&self) -> Option<ShapeId> {
        self.parent
    }

    /// Returns the number of slots required by objects of this shape.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.own_count as usize
    }
}

/// Stores all hidden classes, shared descriptor arrays, transition edges and the
/// realm's atom table.
#[derive(Debug, Clone)]
pub struct ShapeTable {
    shapes: Vec<Shape>,
    descriptors: Vec<DescriptorArray>,
    /// Realm-wide property name intern table.
    pub atoms: AtomTable,
}

impl Default for ShapeTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeTable {
    /// Creates a new shape table containing only the empty root shape.
    pub fn new() -> Self {
        let root = Shape {
            id: ShapeId::ROOT,
            parent: None,
            desc_id: 0,
            own_count: 0,
            has_proto_key: false,
            transitions: ShapeTransitions::default(),
            enum_cache: None,
        };
        Self {
            shapes: vec![root],
            descriptors: vec![DescriptorArray::default()],
            atoms: AtomTable::new(),
        }
    }

    /// Returns the shape with the given identifier.
    #[inline]
    pub fn get(&self, id: ShapeId) -> Option<&Shape> {
        self.shapes.get(id.index())
    }

    #[inline]
    fn desc_of(&self, id: ShapeId) -> Option<(&DescriptorArray, usize)> {
        let shape = self.shapes.get(id.index())?;
        let desc = self.descriptors.get(shape.desc_id as usize)?;
        Some((desc, (shape.own_count as usize).min(desc.keys.len())))
    }

    /// Looks up a property key's slot on a shape.
    #[inline]
    pub fn lookup_key(&self, id: ShapeId, key: PropertyKey) -> Option<u32> {
        let shape = self.shapes.get(id.index())?;
        let desc = self.descriptors.get(shape.desc_id as usize)?;
        desc.slot_of(shape.own_count as usize, key)
    }

    /// Looks up a string-encoded property's slot on a shape.
    #[inline]
    pub fn slot_of(&self, id: ShapeId, key: &str) -> Option<u32> {
        let k = self.atoms.lookup_key(key)?;
        self.lookup_key(id, k)
    }

    /// Looks up a string-encoded property's slot on a shape.
    #[inline]
    pub fn lookup(&self, shape: ShapeId, key: &str) -> Option<u32> {
        self.slot_of(shape, key)
    }

    /// Returns the slot and attributes of `key` on a shape.
    #[inline]
    pub fn find(&self, id: ShapeId, key: PropertyKey) -> Option<(u32, SlotAttrs)> {
        let slot = self.lookup_key(id, key)?;
        Some((slot, self.slot_attrs(id, slot)))
    }

    /// Returns the attributes of `slot`, or [`SlotAttrs::DEFAULT`] when out of range.
    #[inline]
    pub fn slot_attrs(&self, id: ShapeId, slot: u32) -> SlotAttrs {
        self.desc_of(id)
            .and_then(|(d, end)| d.attrs[..end].get(slot as usize).copied())
            .unwrap_or_default()
    }

    /// Returns the key stored at `slot`.
    #[inline]
    pub fn key_at(&self, id: ShapeId, slot: u32) -> Option<PropertyKey> {
        self.desc_of(id)
            .and_then(|(d, end)| d.keys[..end].get(slot as usize).copied())
    }

    /// Returns whether this shape or any ancestor defines a `"__proto__"` property.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn has_proto_key(&self, id: ShapeId) -> bool {
        self.shapes.get(id.index()).is_some_and(|s| s.has_proto_key)
    }

    /// Returns the ordered property keys for a shape as a zero-copy slice.
    ///
    /// The slice includes private keys. Enumeration must skip [`PropertyKey::is_private`].
    #[inline]
    pub fn keys(&self, id: ShapeId) -> &[PropertyKey] {
        self.desc_of(id).map_or(&[][..], |(d, end)| &d.keys[..end])
    }

    /// Returns the per-slot attributes for a shape, parallel to [`ShapeTable::keys`].
    #[inline]
    pub fn attrs(&self, id: ShapeId) -> &[SlotAttrs] {
        self.desc_of(id).map_or(&[][..], |(d, end)| &d.attrs[..end])
    }

    /// Returns the string-encoded form of `key`.
    #[inline]
    pub fn key_name(&self, key: PropertyKey) -> Cow<'_, str> {
        self.atoms.name(key)
    }

    /// Returns whether `id` has at least one enumerable own non-symbol, non-private key.
    #[inline]
    pub fn has_enum_keys(&self, id: ShapeId) -> bool {
        let Some(shape) = self.shapes.get(id.index()) else {
            return false;
        };
        if let Some(cached) = &shape.enum_cache {
            return !cached.is_empty();
        }
        let Some(desc) = self.descriptors.get(shape.desc_id as usize) else {
            return false;
        };
        let end = (shape.own_count as usize).min(desc.keys.len());
        desc.keys[..end]
            .iter()
            .zip(&desc.attrs[..end])
            .any(|(&k, &a)| {
                a.enumerable() && matches!(k, PropertyKey::Index(_) | PropertyKey::String(_))
            })
    }

    /// Returns the cached enumerable own keys of `id` in ECMAScript order:
    /// canonical array-index keys ascending first, then string keys in insertion order.
    /// Excludes non-enumerable, symbol, and private keys.
    #[inline]
    pub fn enum_keys_arc(&mut self, id: ShapeId) -> Arc<[PropertyKey]> {
        if let Some(shape) = self.shapes.get(id.index())
            && let Some(cached) = &shape.enum_cache
        {
            return Arc::clone(cached);
        }
        let cached = self.compute_enum_keys(id);
        if let Some(shape) = self.shapes.get_mut(id.index()) {
            shape.enum_cache = Some(Arc::clone(&cached));
        }
        cached
    }

    fn compute_enum_keys(&self, id: ShapeId) -> Arc<[PropertyKey]> {
        let Some((desc, end)) = self.desc_of(id) else {
            return Arc::from([]);
        };
        if end == 0 {
            return Arc::from([]);
        }
        let mut indices: Vec<u32> = Vec::new();
        let mut strings: Vec<PropertyKey> = Vec::new();
        for (&k, &a) in desc.keys[..end].iter().zip(&desc.attrs[..end]) {
            if !a.enumerable() {
                continue;
            }
            match k {
                PropertyKey::Index(i) => indices.push(i),
                PropertyKey::String(_) => strings.push(k),
                PropertyKey::Symbol(_) | PropertyKey::Private(_) => {}
            }
        }
        if indices.is_empty() {
            return Arc::from(strings);
        }
        indices.sort_unstable();
        let mut out = Vec::with_capacity(indices.len() + strings.len());
        for i in indices {
            out.push(PropertyKey::Index(i));
        }
        out.extend(strings);
        Arc::from(out)
    }

    /// Transitions `shape` by adding a default-attribute `key`.
    ///
    /// Returns `(target_shape_id, slot_offset, is_new_slot)`, or [`EcmaError::OutOfMemory`]
    /// if the table has reached [`MAX_SHAPES`].
    pub fn try_transition(
        &mut self,
        shape: ShapeId,
        key: &str,
    ) -> EcmaResult<(ShapeId, u32, bool)> {
        let k = self.atoms.key(key);
        self.try_transition_key(shape, k, SlotAttrs::DEFAULT)
    }

    /// Transitions `shape` by adding `key` with `attrs`, reusing an existing child shape.
    ///
    /// When `key` already exists the shape is unchanged and `(shape, slot, false)` is
    /// returned regardless of `attrs`. Use [`ShapeTable::try_reconfigure`] to change
    /// attributes of an existing slot.
    pub fn try_transition_key(
        &mut self,
        shape: ShapeId,
        key: PropertyKey,
        attrs: SlotAttrs,
    ) -> EcmaResult<(ShapeId, u32, bool)> {
        let Some(parent) = self.shapes.get(shape.index()) else {
            return Ok((ShapeId::ROOT, 0, false));
        };
        let parent_desc_id = parent.desc_id;
        let parent_own_count = parent.own_count;
        let parent_has_proto_key = parent.has_proto_key;

        if let Some(next) = parent.transitions.get((key, attrs))
            && let Some(next_shape) = self.shapes.get(next.index())
            && let Some(slot) = next_shape.own_count.checked_sub(1)
            && let Some(desc) = self.descriptors.get(next_shape.desc_id as usize)
            && desc.keys.get(slot as usize) == Some(&key)
        {
            return Ok((next, slot, true));
        }

        if let Some(desc) = self.descriptors.get(parent_desc_id as usize)
            && let Some(existing_slot) = desc.slot_of(parent_own_count as usize, key)
        {
            return Ok((shape, existing_slot, false));
        }

        if self.shapes.len() >= MAX_SHAPES {
            return Err(EcmaError::OutOfMemory);
        }

        let desc_idx = parent_desc_id as usize;
        let (child_desc_id, slot) = if let Some(desc) = self.descriptors.get_mut(desc_idx)
            && parent_own_count as usize == desc.keys.len()
        {
            let slot = desc.push(key, attrs);
            (parent_desc_id, slot)
        } else {
            let new_desc_id = self.descriptors.len() as u32;
            let forked = if let Some(desc) = self.descriptors.get(desc_idx) {
                desc.fork_with(parent_own_count as usize, key, attrs)
            } else {
                let mut fresh = DescriptorArray::default();
                fresh.push(key, attrs);
                fresh
            };
            let slot = forked.keys.len().saturating_sub(1) as u32;
            self.descriptors.push(forked);
            (new_desc_id, slot)
        };

        let flags = (shape.0 & ShapeId::FLAG_MASK) | slot_flags(key, attrs);
        let next_id = ShapeId(self.shapes.len() as u32 | flags);
        let is_proto_key =
            matches!(key, PropertyKey::String(a) if self.atoms.str(a) == "__proto__");
        let child = Shape {
            id: next_id,
            parent: Some(shape),
            desc_id: child_desc_id,
            own_count: slot + 1,
            has_proto_key: parent_has_proto_key || is_proto_key,
            transitions: ShapeTransitions::default(),
            enum_cache: None,
        };
        self.shapes.push(child);

        if let Some(parent_mut) = self.shapes.get_mut(shape.index()) {
            parent_mut.transitions.insert((key, attrs), next_id);
        }

        Ok((next_id, slot, true))
    }

    /// Transitions `shape` by adding a default-attribute `key`.
    ///
    /// Returns `(target_shape_id, slot_offset, is_new_slot)`.
    pub fn transition(&mut self, shape: ShapeId, key: &str) -> (ShapeId, u32, bool) {
        self.try_transition(shape, key).unwrap_or((shape, 0, false))
    }

    /// Returns the ancestor of `shape` that owns exactly `depth` slots.
    fn ancestor_at(&self, shape: ShapeId, depth: u32) -> Option<ShapeId> {
        let mut cur = shape;
        loop {
            let s = self.shapes.get(cur.index())?;
            if s.own_count == depth {
                return Some(cur);
            }
            if s.own_count < depth {
                return None;
            }
            cur = s.parent?;
        }
    }

    /// Returns the shape whose slots match `shape` except that each slot's attributes
    /// become `remap(key, old_attrs)`. Slot indices are preserved.
    ///
    /// Rebuilds the chain from the first changed slot through cached transitions.
    /// Returns [`EcmaError::OutOfMemory`] when [`MAX_SHAPES`] is reached.
    pub fn try_reconfigure_with(
        &mut self,
        shape: ShapeId,
        mut remap: impl FnMut(PropertyKey, SlotAttrs) -> SlotAttrs,
    ) -> EcmaResult<ShapeId> {
        let keys: Vec<PropertyKey> = self.keys(shape).to_vec();
        let attrs: Vec<SlotAttrs> = self.attrs(shape).to_vec();
        let mut new_attrs = Vec::with_capacity(attrs.len());
        let mut first_change = None;
        for (i, (k, a)) in keys.iter().zip(&attrs).enumerate() {
            let next = remap(*k, *a);
            if first_change.is_none() && next != *a {
                first_change = Some(i);
            }
            new_attrs.push(next);
        }
        let Some(start) = first_change else {
            return Ok(shape);
        };
        let Some(mut cur) = self.ancestor_at(shape, start as u32) else {
            return Ok(shape);
        };
        for (k, a) in keys.iter().zip(&new_attrs).skip(start) {
            let (next, _, _) = self.try_transition_key(cur, *k, *a)?;
            cur = next;
        }
        Ok(cur)
    }

    /// Returns the shape with `slot`'s attributes replaced by `attrs`.
    ///
    /// Returns [`EcmaError::OutOfMemory`] when [`MAX_SHAPES`] is reached.
    pub fn try_reconfigure(
        &mut self,
        shape: ShapeId,
        slot: u32,
        attrs: SlotAttrs,
    ) -> EcmaResult<ShapeId> {
        let mut i = 0u32;
        self.try_reconfigure_with(shape, |_, old| {
            let out = if i == slot { attrs } else { old };
            i += 1;
            out
        })
    }

    /// Returns the total number of distinct shapes allocated.
    #[inline]
    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    /// Returns `true` if no shapes exist (never true after [`ShapeTable::new`]).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(t: &mut ShapeTable, s: &str) -> PropertyKey {
        t.atoms.key(s)
    }

    #[test]
    fn shared_descriptor_array_linear_and_branching() {
        let mut table = ShapeTable::new();
        let mut chain = Vec::with_capacity(65);
        chain.push(ShapeId::ROOT);

        let mut cur = ShapeId::ROOT;
        for i in 0..64 {
            let key = format!("p{i}");
            let (next, slot, added) = table.transition(cur, &key);
            assert!(added);
            assert_eq!(slot, i as u32);
            cur = next;
            chain.push(cur);
        }

        // (a) Linear 64-property chain shares a single DescriptorArray.
        assert_eq!(table.descriptors.len(), 1);
        assert_eq!(table.keys(cur).len(), 64);

        // (c) Parent shapes never see child properties appended later to the shared array.
        let p16 = chain[16];
        assert_eq!(table.keys(p16).len(), 16);
        assert_eq!(table.slot_of(p16, "p0"), Some(0));
        assert_eq!(table.slot_of(p16, "p15"), Some(15));
        assert_eq!(table.slot_of(p16, "p16"), None);
        assert_eq!(table.slot_of(p16, "p63"), None);

        // Also check parent with >8 vs <=8 threshold boundary.
        let p8 = chain[8];
        assert_eq!(table.keys(p8).len(), 8);
        assert_eq!(table.slot_of(p8, "p7"), Some(7));
        assert_eq!(table.slot_of(p8, "p8"), None);

        // (b) Branching off property 16 forks cleanly without corrupting parent or siblings.
        let (branch_a, slot_a, added_a) = table.transition(p16, "branchA");
        assert!(added_a);
        assert_eq!(slot_a, 16);
        assert_eq!(table.descriptors.len(), 2);

        let (branch_a2, slot_a2, added_a2) = table.transition(branch_a, "branchA2");
        assert!(added_a2);
        assert_eq!(slot_a2, 17);
        // Continuing the forked branch stays on its own DescriptorArray.
        assert_eq!(table.descriptors.len(), 2);

        let (branch_b, slot_b, added_b) = table.transition(p16, "branchB");
        assert!(added_b);
        assert_eq!(slot_b, 16);
        assert_eq!(table.descriptors.len(), 3);

        // Original chain unaffected.
        assert_eq!(table.slot_of(cur, "p16"), Some(16));
        assert_eq!(table.slot_of(cur, "p63"), Some(63));
        assert_eq!(table.slot_of(cur, "branchA"), None);
        assert_eq!(table.slot_of(cur, "branchB"), None);

        // Parent unaffected.
        assert_eq!(table.keys(p16).len(), 16);
        assert_eq!(table.slot_of(p16, "branchA"), None);
        assert_eq!(table.slot_of(p16, "branchB"), None);

        // Siblings isolated and complete.
        assert_eq!(table.keys(branch_a).len(), 17);
        assert_eq!(table.slot_of(branch_a, "p0"), Some(0));
        assert_eq!(table.slot_of(branch_a, "p15"), Some(15));
        assert_eq!(table.slot_of(branch_a, "branchA"), Some(16));
        assert_eq!(table.slot_of(branch_a, "branchA2"), None);
        assert_eq!(table.slot_of(branch_a, "branchB"), None);

        assert_eq!(table.keys(branch_a2).len(), 18);
        assert_eq!(table.slot_of(branch_a2, "branchA2"), Some(17));

        assert_eq!(table.keys(branch_b).len(), 17);
        assert_eq!(table.slot_of(branch_b, "p15"), Some(15));
        assert_eq!(table.slot_of(branch_b, "branchB"), Some(16));
        assert_eq!(table.slot_of(branch_b, "branchA"), None);

        // Re-taking existing transitions returns cached shape id and slot.
        let (re_a, re_slot_a, re_added_a) = table.transition(p16, "branchA");
        assert!(re_added_a);
        assert_eq!(re_a, branch_a);
        assert_eq!(re_slot_a, 16);
        assert_eq!(table.descriptors.len(), 3);
    }

    #[test]
    fn key_index_built_past_threshold() {
        let mut table = ShapeTable::new();
        let mut cur = ShapeId::ROOT;
        for i in 0..LINEAR_KEY_THRESHOLD {
            cur = table.transition(cur, &format!("k{i}")).0;
        }
        assert!(table.descriptors[0].index.is_none());
        cur = table.transition(cur, "extra").0;
        assert!(table.descriptors[0].index.is_some());
        for i in 0..LINEAR_KEY_THRESHOLD {
            assert_eq!(table.slot_of(cur, &format!("k{i}")), Some(i as u32));
        }
        assert_eq!(
            table.slot_of(cur, "extra"),
            Some(LINEAR_KEY_THRESHOLD as u32)
        );
        assert_eq!(table.slot_of(cur, "missing"), None);
        // A forked array past the threshold builds its own index.
        let _tip = table.transition(cur, "more").0;
        let (fork, slot, _) = table.transition(cur, "f");
        assert_eq!(slot, 9);
        assert_eq!(table.descriptors.len(), 2);
        assert_eq!(table.slot_of(fork, "more"), None);
        assert_eq!(table.slot_of(fork, "k3"), Some(3));
        assert!(
            table.descriptors[table.shapes[fork.index()].desc_id as usize]
                .index
                .is_some()
        );
    }

    #[test]
    fn attribute_change_is_a_shape_transition() {
        let mut t = ShapeTable::new();
        let a = key(&mut t, "a");
        let b = key(&mut t, "b");
        let c = key(&mut t, "c");
        let (s1, _, _) = t
            .try_transition_key(ShapeId::ROOT, a, SlotAttrs::DEFAULT)
            .unwrap_or_default();
        let (s2, _, _) = t
            .try_transition_key(s1, b, SlotAttrs::DEFAULT)
            .unwrap_or_default();
        let (s3, _, _) = t
            .try_transition_key(s2, c, SlotAttrs::DEFAULT)
            .unwrap_or_default();
        assert!(s3.is_plain());

        let ro = SlotAttrs(SlotAttrs::ENUMERABLE | SlotAttrs::CONFIGURABLE);
        let r = t.try_reconfigure(s3, 1, ro).unwrap_or(s3);
        assert_ne!(r, s3);
        assert!(!r.is_plain());
        assert!(r.has_readonly());
        assert!(!r.has_accessor());
        // Slot layout is preserved.
        assert_eq!(t.lookup_key(r, a), Some(0));
        assert_eq!(t.lookup_key(r, b), Some(1));
        assert_eq!(t.lookup_key(r, c), Some(2));
        assert_eq!(t.slot_attrs(r, 0), SlotAttrs::DEFAULT);
        assert_eq!(t.slot_attrs(r, 1), ro);
        assert_eq!(t.slot_attrs(r, 2), SlotAttrs::DEFAULT);
        // The original shape keeps its attributes.
        assert_eq!(t.slot_attrs(s3, 1), SlotAttrs::DEFAULT);
        // Same reconfiguration reuses the cached shape.
        assert_eq!(t.try_reconfigure(s3, 1, ro).unwrap_or(s3), r);
        // Same attributes return the same shape.
        assert_eq!(
            t.try_reconfigure(s3, 1, SlotAttrs::DEFAULT).unwrap_or(r),
            s3
        );

        // Freeze all slots.
        let frozen = t
            .try_reconfigure_with(s3, |_, old| old.sealed(true))
            .unwrap_or(s3);
        for slot in 0..3 {
            let attrs = t.slot_attrs(frozen, slot);
            assert!(!attrs.writable());
            assert!(!attrs.configurable());
            assert!(attrs.enumerable());
        }
        assert!(frozen.has_readonly());

        // Accessor slot sets the accessor flag.
        let acc = SlotAttrs::from_attributes(PropertyAttributes::ACCESSOR_DEFAULT, true);
        let d = key(&mut t, "d");
        let (s4, slot, added) = t.try_transition_key(s3, d, acc).unwrap_or_default();
        assert!(added);
        assert_eq!(slot, 3);
        assert!(s4.has_accessor());
        assert!(t.slot_attrs(s4, 3).is_accessor());
        assert!(!t.slot_attrs(s4, 3).writable());
    }

    #[test]
    fn private_keys_are_shape_keys_but_not_public() {
        let mut t = ShapeTable::new();
        let x = key(&mut t, "x");
        let px = t.atoms.private_key("#x\u{0}1");
        let (s1, _, _) = t
            .try_transition_key(ShapeId::ROOT, x, SlotAttrs::DEFAULT)
            .unwrap_or_default();
        let (s2, slot, _) = t
            .try_transition_key(s1, px, SlotAttrs::PRIVATE_FIELD)
            .unwrap_or_default();
        assert_eq!(slot, 1);
        assert!(s2.has_private());
        // Private attrs never mark the public summary.
        assert!(s2.is_plain());
        assert!(!s2.is_plain_public());
        assert_eq!(t.find(s2, px), Some((1, SlotAttrs::PRIVATE_FIELD)));
        // A string key with the same text does not match the private key.
        let sx = t.atoms.key("#x\u{0}1");
        assert_eq!(t.lookup_key(s2, sx), None);
        // Freeze leaves private slots untouched when the remap skips them.
        let frozen = t
            .try_reconfigure_with(s2, |k, a| if k.is_private() { a } else { a.sealed(true) })
            .unwrap_or(s2);
        assert_eq!(t.slot_attrs(frozen, 1), SlotAttrs::PRIVATE_FIELD);
        assert!(!t.slot_attrs(frozen, 0).writable());
    }

    #[test]
    fn shape_id_flags_never_touch_reserved_bits() {
        assert_eq!(ShapeId::FLAG_MASK & ShapeId::INDEX_MASK, 0);
        const { assert!(ShapeId::FLAG_MASK < (1 << 30)) };
        assert!(MAX_SHAPES as u32 <= ShapeId::INDEX_MASK);
    }

    impl Default for ShapeId {
        fn default() -> Self {
            Self::ROOT
        }
    }
}
