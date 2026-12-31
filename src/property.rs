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

    /// Reports bytecode prototype IDs referenced by this host data so the GC
    /// keeps their metadata (source, line tables, names) alive.
    fn trace_protos(&self, _visitor: &mut dyn FnMut(u32)) {}
}

/// Web IDL legacy platform object interface for indexed and/or named host collections
/// (for example `NodeList`, `HTMLCollection`, `NamedNodeMap`, `DOMStringMap`, `Storage`).
///
/// Attach an implementation to an ordinary object via [`crate::Heap::set_host_collection`],
/// [`crate::Vm::set_host_collection`], or [`crate::Realm::set_host_collection`].
/// Prototype methods and own expando properties continue to work normally.
pub trait HostCollection: HostData {
    /// Returns `true` if this collection supports indexed properties (`0..length`).
    fn supports_indexed(&self) -> bool {
        true
    }

    /// Returns `true` if indexed properties report `writable: true` and accept assignment.
    fn indexed_writable(&self) -> bool {
        false
    }

    /// Returns the current indexed length of the collection.
    fn length(
        &self,
        vm: &mut crate::vm::Vm,
        this: crate::value::Handle,
    ) -> crate::error::EcmaResult<u32>;

    /// Reads the indexed property at `index`, returning `Ok(None)` if out of bounds.
    fn get_index(
        &self,
        vm: &mut crate::vm::Vm,
        this: crate::value::Handle,
        index: u32,
    ) -> crate::error::EcmaResult<Option<crate::value::JsValue>>;

    /// Writes the indexed property at `index`.
    ///
    /// Returns `Ok(None)` when the collection does not support indexed assignment,
    /// `Ok(Some(true))` on success, or `Ok(Some(false))` when the write is rejected.
    fn set_index(
        &self,
        _vm: &mut crate::vm::Vm,
        _this: crate::value::Handle,
        _index: u32,
        _value: crate::value::JsValue,
    ) -> crate::error::EcmaResult<Option<bool>> {
        Ok(None)
    }

    /// Deletes the indexed property at `index`.
    ///
    /// Returns `Ok(None)` when the collection does not support indexed deletion,
    /// `Ok(Some(true))` on success, or `Ok(Some(false))` when deletion is rejected.
    fn delete_index(
        &self,
        _vm: &mut crate::vm::Vm,
        _this: crate::value::Handle,
        _index: u32,
    ) -> crate::error::EcmaResult<Option<bool>> {
        Ok(None)
    }

    /// Returns `true` if this collection supports named properties.
    fn supports_named(&self) -> bool {
        false
    }

    /// Returns `true` if named properties may be present on this collection.
    ///
    /// Indexed-only collections (for example `NodeList`) override this to `false` so
    /// non-index property accesses bypass named lookup completely and use normal
    /// shape/prototype inline caches.
    fn has_named_properties(&self) -> bool {
        true
    }

    /// Returns `true` if named properties report `writable: true` and accept assignment.
    fn named_writable(&self) -> bool {
        false
    }

    /// Returns `true` if named properties report `enumerable: true`.
    ///
    /// Collections with Web IDL `[LegacyUnenumerableNamedProperties]` (for example
    /// `HTMLCollection`, `NamedNodeMap`, and forms) override this to `false`.
    fn named_enumerable(&self) -> bool {
        true
    }

    /// Returns `true` for Web IDL `[LegacyOverrideBuiltIns]` collections (for example
    /// forms, `document`, and `DOMStringMap`), where supported named properties win
    /// over own expando properties and inherited prototype properties.
    fn override_builtins(&self) -> bool {
        false
    }

    /// Returns the supported named property keys in enumeration order.
    fn supported_names(
        &self,
        _vm: &mut crate::vm::Vm,
        _this: crate::value::Handle,
    ) -> crate::error::EcmaResult<Vec<String>> {
        Ok(Vec::new())
    }

    /// Reads the named property `name`, returning `Ok(None)` if absent.
    fn get_named(
        &self,
        _vm: &mut crate::vm::Vm,
        _this: crate::value::Handle,
        _name: &str,
    ) -> crate::error::EcmaResult<Option<crate::value::JsValue>> {
        Ok(None)
    }

    /// Writes the named property `name`.
    ///
    /// Returns `Ok(None)` when the collection does not support named assignment,
    /// `Ok(Some(true))` on success, or `Ok(Some(false))` when the write is rejected.
    fn set_named(
        &self,
        _vm: &mut crate::vm::Vm,
        _this: crate::value::Handle,
        _name: &str,
        _value: crate::value::JsValue,
    ) -> crate::error::EcmaResult<Option<bool>> {
        Ok(None)
    }

    /// Deletes the named property `name`.
    ///
    /// Returns `Ok(None)` when the collection does not support named deletion,
    /// `Ok(Some(true))` on success, or `Ok(Some(false))` when deletion is rejected.
    fn delete_named(
        &self,
        _vm: &mut crate::vm::Vm,
        _this: crate::value::Handle,
        _name: &str,
    ) -> crate::error::EcmaResult<Option<bool>> {
        Ok(None)
    }
}
