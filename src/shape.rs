//! Hidden classes (shapes) and transition trees for fast object property access.

use std::sync::Arc;

use crate::error::{EcmaError, EcmaResult};
use crate::fxhash::{FxHashMap, fx_map_with_capacity};

/// Maximum number of hidden classes permitted in a single [`ShapeTable`].
pub const MAX_SHAPES: usize = 65_536;

/// Max property count searched linearly in a [`DescriptorArray`] before building a hash index.
const LINEAR_KEY_THRESHOLD: usize = 8;

/// Max outgoing transitions stored inline on a [`Shape`] before promoting to a hash map.
const INLINE_TRANSITION_CAP: usize = 4;

/// Identifier of a hidden class inside a [`ShapeTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShapeId(pub u32);

impl ShapeId {
    /// Identifier of the empty root shape.
    pub const ROOT: Self = Self(0);
}

/// Shared, append-only property descriptor array for a linear chain of shapes.
///
/// Shapes along a single unbranched chain share one `DescriptorArray` and expose
/// only their own prefix `keys[..own_count]`. Branching off a non-tip shape forks
/// a new `DescriptorArray`.
#[derive(Debug, Clone, Default)]
struct DescriptorArray {
    keys: Vec<Arc<str>>,
    index: Option<FxHashMap<Arc<str>, u32>>,
}

impl DescriptorArray {
    #[inline]
    fn slot_of(&self, own_count: usize, key: &str) -> Option<u32> {
        let limit = own_count.min(self.keys.len());
        if limit <= LINEAR_KEY_THRESHOLD {
            self.keys[..limit]
                .iter()
                .position(|k| k.as_ref() == key)
                .map(|i| i as u32)
        } else if let Some(map) = &self.index {
            map.get(key).copied().filter(|&s| (s as usize) < limit)
        } else {
            self.keys[..limit]
                .iter()
                .position(|k| k.as_ref() == key)
                .map(|i| i as u32)
        }
    }

    fn push(&mut self, key: Arc<str>) -> u32 {
        let slot = self.keys.len() as u32;
        if let Some(map) = &mut self.index {
            map.insert(Arc::clone(&key), slot);
        } else if self.keys.len() >= LINEAR_KEY_THRESHOLD {
            let mut map = fx_map_with_capacity(self.keys.len() + 1);
            for (i, existing) in self.keys.iter().enumerate() {
                map.insert(Arc::clone(existing), i as u32);
            }
            map.insert(Arc::clone(&key), slot);
            self.index = Some(map);
        }
        self.keys.push(key);
        slot
    }

    fn fork_with(&self, prefix_len: usize, key: Arc<str>) -> Self {
        let limit = prefix_len.min(self.keys.len());
        let new_len = limit + 1;
        let mut keys = Vec::with_capacity(new_len);
        for k in &self.keys[..limit] {
            keys.push(Arc::clone(k));
        }
        keys.push(key);
        let index = if new_len > LINEAR_KEY_THRESHOLD {
            let mut map = fx_map_with_capacity(new_len);
            for (i, k) in keys.iter().enumerate() {
                map.insert(Arc::clone(k), i as u32);
            }
            Some(map)
        } else {
            None
        };
        Self { keys, index }
    }
}

/// Outgoing transition edges from a [`Shape`].
#[derive(Debug, Clone)]
enum ShapeTransitions {
    /// Linearly scanned inline storage for low-fanout shapes (zero alloc when empty).
    Inline(Vec<(Arc<str>, ShapeId)>),
    /// Hash map storage once fanout exceeds [`INLINE_TRANSITION_CAP`].
    Map(FxHashMap<Arc<str>, ShapeId>),
}

impl Default for ShapeTransitions {
    fn default() -> Self {
        Self::Inline(Vec::new())
    }
}

impl ShapeTransitions {
    #[inline]
    fn get(&self, key: &str) -> Option<ShapeId> {
        match self {
            Self::Inline(entries) => entries
                .iter()
                .find(|(k, _)| k.as_ref() == key)
                .map(|(_, id)| *id),
            Self::Map(map) => map.get(key).copied(),
        }
    }

    fn insert(&mut self, key: Arc<str>, target: ShapeId) {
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
    /// Cached outgoing transitions keyed by added property name.
    transitions: ShapeTransitions,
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

/// Stores all hidden classes, shared descriptor arrays, and transition edges for a realm.
#[derive(Debug, Clone)]
pub struct ShapeTable {
    shapes: Vec<Shape>,
    descriptors: Vec<DescriptorArray>,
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
        };
        Self {
            shapes: vec![root],
            descriptors: vec![DescriptorArray::default()],
        }
    }

    /// Returns the shape with the given identifier.
    #[inline]
    pub fn get(&self, id: ShapeId) -> Option<&Shape> {
        self.shapes.get(id.0 as usize)
    }

    /// Looks up a property's slot offset on a shape.
    #[inline]
    pub fn slot_of(&self, id: ShapeId, key: &str) -> Option<u32> {
        let shape = self.shapes.get(id.0 as usize)?;
        let desc = self.descriptors.get(shape.desc_id as usize)?;
        desc.slot_of(shape.own_count as usize, key)
    }

    /// Looks up a property's slot offset on a shape.
    #[inline]
    pub fn lookup(&self, shape: ShapeId, key: &str) -> Option<u32> {
        self.slot_of(shape, key)
    }

    /// Returns whether this shape or any ancestor defines a `"__proto__"` property.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn has_proto_key(&self, id: ShapeId) -> bool {
        self.shapes
            .get(id.0 as usize)
            .is_some_and(|s| s.has_proto_key)
    }

    /// Returns the ordered property names for a shape as a zero-copy slice.
    #[inline]
    pub fn keys(&self, id: ShapeId) -> &[Arc<str>] {
        let Some(shape) = self.shapes.get(id.0 as usize) else {
            return &[];
        };
        let Some(desc) = self.descriptors.get(shape.desc_id as usize) else {
            return &[];
        };
        let end = (shape.own_count as usize).min(desc.keys.len());
        &desc.keys[..end]
    }

    /// Transitions `shape` by adding `key`, reusing an existing child shape if present.
    ///
    /// Returns `(target_shape_id, slot_offset, is_new_slot)`, or [`EcmaError::OutOfMemory`]
    /// if the table has reached [`MAX_SHAPES`].
    pub fn try_transition(
        &mut self,
        shape: ShapeId,
        key: &str,
    ) -> EcmaResult<(ShapeId, u32, bool)> {
        let Some(parent) = self.shapes.get(shape.0 as usize) else {
            return Ok((ShapeId::ROOT, 0, false));
        };
        let parent_desc_id = parent.desc_id;
        let parent_own_count = parent.own_count;
        let parent_has_proto_key = parent.has_proto_key;

        if let Some(next) = parent.transitions.get(key)
            && let Some(next_shape) = self.shapes.get(next.0 as usize)
            && let Some(slot) = next_shape.own_count.checked_sub(1)
            && let Some(desc) = self.descriptors.get(next_shape.desc_id as usize)
            && desc
                .keys
                .get(slot as usize)
                .is_some_and(|k| k.as_ref() == key)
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

        let arc_key: Arc<str> = Arc::from(key);
        let desc_idx = parent_desc_id as usize;
        let (child_desc_id, slot) = if let Some(desc) = self.descriptors.get_mut(desc_idx)
            && parent_own_count as usize == desc.keys.len()
        {
            let slot = desc.push(Arc::clone(&arc_key));
            (parent_desc_id, slot)
        } else {
            let new_desc_id = self.descriptors.len() as u32;
            let forked = if let Some(desc) = self.descriptors.get(desc_idx) {
                desc.fork_with(parent_own_count as usize, Arc::clone(&arc_key))
            } else {
                let mut fresh = DescriptorArray::default();
                fresh.push(Arc::clone(&arc_key));
                fresh
            };
            let slot = forked.keys.len().saturating_sub(1) as u32;
            self.descriptors.push(forked);
            (new_desc_id, slot)
        };

        let next_id = ShapeId(self.shapes.len() as u32);
        let child = Shape {
            id: next_id,
            parent: Some(shape),
            desc_id: child_desc_id,
            own_count: slot + 1,
            has_proto_key: parent_has_proto_key || key == "__proto__",
            transitions: ShapeTransitions::default(),
        };
        self.shapes.push(child);

        if let Some(parent_mut) = self.shapes.get_mut(shape.0 as usize) {
            parent_mut.transitions.insert(arc_key, next_id);
        }

        Ok((next_id, slot, true))
    }

    /// Transitions `shape` by adding `key`, reusing an existing child shape if present.
    ///
    /// Returns `(target_shape_id, slot_offset, is_new_slot)`.
    pub fn transition(&mut self, shape: ShapeId, key: &str) -> (ShapeId, u32, bool) {
        self.try_transition(shape, key).unwrap_or((shape, 0, false))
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
}
