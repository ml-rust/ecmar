//! Hidden classes (shapes) and transition trees for fast object property access.

use crate::error::{EcmaError, EcmaResult};
use crate::fxhash::FxHashMap;

/// Maximum number of hidden classes permitted in a single [`ShapeTable`].
pub const MAX_SHAPES: usize = 65_536;

/// Identifier of a hidden class inside a [`ShapeTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShapeId(pub u32);

impl ShapeId {
    /// Identifier of the empty root shape.
    pub const ROOT: Self = Self(0);
}

/// A single hidden class describing an object's property-to-slot layout.
#[derive(Debug, Clone)]
pub struct Shape {
    id: ShapeId,
    parent: Option<ShapeId>,
    added_key: Option<String>,
    /// Map from property name to fixed slot index.
    slots: FxHashMap<String, u32>,
    /// Ordered list of property names matching insertion order.
    keys: Vec<String>,
    /// Cached outgoing transitions keyed by added property name.
    transitions: FxHashMap<String, ShapeId>,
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

    /// Returns the property name introduced by the transition into this shape.
    #[inline]
    pub fn added_key(&self) -> Option<&str> {
        self.added_key.as_deref()
    }

    /// Looks up the slot offset of a property name.
    #[inline]
    pub fn slot_of(&self, key: &str) -> Option<u32> {
        self.slots.get(key).copied()
    }

    /// Returns the number of slots required by objects of this shape.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.keys.len()
    }

    /// Returns the ordered property names for this shape.
    #[inline]
    pub fn keys(&self) -> &[String] {
        &self.keys
    }
}

/// Stores all hidden classes and their transition edges for a realm.
#[derive(Debug, Clone)]
pub struct ShapeTable {
    shapes: Vec<Shape>,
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
            added_key: None,
            slots: FxHashMap::default(),
            keys: Vec::new(),
            transitions: FxHashMap::default(),
        };
        Self { shapes: vec![root] }
    }

    /// Returns the shape with the given identifier.
    #[inline]
    pub fn get(&self, id: ShapeId) -> Option<&Shape> {
        self.shapes.get(id.0 as usize)
    }

    /// Looks up a property's slot offset on a shape.
    #[inline]
    pub fn lookup(&self, shape: ShapeId, key: &str) -> Option<u32> {
        self.get(shape)?.slot_of(key)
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
        if let Some(existing_slot) = self.lookup(shape, key) {
            return Ok((shape, existing_slot, false));
        }

        if let Some(next) = self
            .shapes
            .get(shape.0 as usize)
            .and_then(|s| s.transitions.get(key).copied())
            && let Some(slot) = self.lookup(next, key)
        {
            return Ok((next, slot, true));
        }

        if self.shapes.len() >= MAX_SHAPES {
            return Err(EcmaError::OutOfMemory);
        }

        let Some(parent_shape) = self.shapes.get(shape.0 as usize) else {
            return Ok((ShapeId::ROOT, 0, false));
        };

        let next_id = ShapeId(self.shapes.len() as u32);
        let slot = parent_shape.keys.len() as u32;
        let mut slots = parent_shape.slots.clone();
        slots.insert(key.to_owned(), slot);
        let mut keys = parent_shape.keys.clone();
        keys.push(key.to_owned());

        let child = Shape {
            id: next_id,
            parent: Some(shape),
            added_key: Some(key.to_owned()),
            slots,
            keys,
            transitions: FxHashMap::default(),
        };
        self.shapes.push(child);

        if let Some(parent_mut) = self.shapes.get_mut(shape.0 as usize) {
            parent_mut.transitions.insert(key.to_owned(), next_id);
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
