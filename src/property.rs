//! Property descriptors, attributes, accessors, and opaque host object data.

use std::any::Any;

use crate::value::JsValue;

/// ECMAScript property descriptor attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertyAttributes {
    /// Whether a data property's value can be overwritten.
    pub writable: bool,
    /// Whether the property appears during enumeration (`Object.keys`, spread).
    pub enumerable: bool,
    /// Whether the property descriptor can be redefined.
    pub configurable: bool,
}

impl PropertyAttributes {
    /// Construct property attributes with explicit writable, enumerable, and configurable flags.
    pub const fn new(writable: bool, enumerable: bool, configurable: bool) -> Self {
        Self {
            writable,
            enumerable,
            configurable,
        }
    }

    /// Default attributes for ordinary assigned data properties (`true, true, true`).
    pub const DATA_DEFAULT: Self = Self {
        writable: true,
        enumerable: true,
        configurable: true,
    };

    /// Default attributes for accessor properties defined via host APIs (`false, true, true`).
    pub const ACCESSOR_DEFAULT: Self = Self {
        writable: false,
        enumerable: true,
        configurable: true,
    };

    /// Default attributes for `Object.defineProperty` when fields are omitted (`false, false, false`).
    pub const DEFAULT_DEFINE: Self = Self {
        writable: false,
        enumerable: false,
        configurable: false,
    };
}

impl Default for PropertyAttributes {
    #[inline]
    fn default() -> Self {
        Self::DATA_DEFAULT
    }
}

/// Discriminates between data properties and getter/setter accessor pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyKind {
    /// Ordinary data property whose value is stored in `JsObject::slots`.
    Data,
    /// Accessor property holding optional getter and setter callables.
    Accessor {
        /// Optional getter function invoked with `this = receiver`.
        getter: Option<JsValue>,
        /// Optional setter function invoked with `this = receiver` and the new value.
        setter: Option<JsValue>,
    },
}

/// Getter/setter pair of an accessor property.
///
/// `None` and `Some(undefined)` both mean the half is absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccessorPair {
    /// Optional getter function.
    pub getter: Option<JsValue>,
    /// Optional setter function.
    pub setter: Option<JsValue>,
}

/// Full metadata descriptor for a property slot on a [`JsObject`](crate::heap::JsObject).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertyDescriptor {
    /// Property attributes (`writable`, `enumerable`, `configurable`).
    pub attrs: PropertyAttributes,
    /// Data or accessor kind.
    pub kind: PropertyKind,
}

impl PropertyDescriptor {
    /// Creates a data descriptor with the given attributes.
    #[inline]
    pub const fn data(attrs: PropertyAttributes) -> Self {
        Self {
            attrs,
            kind: PropertyKind::Data,
        }
    }

    /// Creates a default writable, enumerable, configurable data descriptor.
    #[inline]
    pub const fn data_default() -> Self {
        Self::data(PropertyAttributes::DATA_DEFAULT)
    }

    /// Creates an accessor descriptor with optional getter/setter and attributes.
    #[inline]
    pub const fn accessor(
        getter: Option<JsValue>,
        setter: Option<JsValue>,
        attrs: PropertyAttributes,
    ) -> Self {
        Self {
            attrs: PropertyAttributes {
                writable: false,
                enumerable: attrs.enumerable,
                configurable: attrs.configurable,
            },
            kind: PropertyKind::Accessor { getter, setter },
        }
    }

    /// Returns `true` if this descriptor differs from the default data descriptor.
    #[inline]
    pub const fn is_non_default(&self) -> bool {
        !matches!(self.kind, PropertyKind::Data)
            || !self.attrs.writable
            || !self.attrs.enumerable
            || !self.attrs.configurable
    }
}

impl Default for PropertyDescriptor {
    #[inline]
    fn default() -> Self {
        Self::data_default()
    }
}

/// Opaque Rust state attached to a [`JsObject`](crate::heap::JsObject).
///
/// Embedders (for example DOM nodes, Blobs, Events, or Wasm handles) implement
/// this trait to associate typed Rust state with a JavaScript object. Any
/// [`JsValue`] references stored inside the implementation should be reported
/// from [`HostData::trace`] so the mark-sweep GC keeps them live. Rust's
/// [`Drop`] runs automatically when the GC sweeps the owning object.
pub trait HostData: 'static {
    /// Returns a shared reference for downcasting via [`Any`].
    fn as_any(&self) -> &dyn Any;

    /// Returns a mutable reference for downcasting via [`Any`].
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Traces any embedded [`JsValue`] handles so the GC marks them reachable.
    fn trace(&self, _visitor: &mut dyn FnMut(JsValue)) {}
}
