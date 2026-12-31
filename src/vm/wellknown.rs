//! Property keys of well-known names, interned once per realm.
//!
//! Hot paths compare these integer keys instead of hashing a name string.

use std::sync::Arc;

use crate::atom::{AtomTable, PropertyKey};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Per-realm [`PropertyKey`]s for names the engine reads on hot paths.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WellKnown {
    pub(crate) next: PropertyKey,
    pub(crate) ret: PropertyKey,
    pub(crate) done: PropertyKey,
    pub(crate) value: PropertyKey,
    pub(crate) values: PropertyKey,
    pub(crate) constructor: PropertyKey,
    pub(crate) then: PropertyKey,
    /// Internal marker of a `yield*` delegation wrapper object.
    pub(crate) iter_inner: PropertyKey,
    /// `%Symbol.iterator%`. `None` until `Symbol` is installed.
    pub(crate) symbol_iterator: Option<PropertyKey>,
    /// `%Symbol.species%`. `None` until `Symbol` is installed.
    pub(crate) symbol_species: Option<PropertyKey>,
    pub(crate) get: PropertyKey,
    set: PropertyKey,
    has: PropertyKey,
    delete_property: PropertyKey,
    apply: PropertyKey,
    construct: PropertyKey,
    define_property: PropertyKey,
    get_own_property_descriptor: PropertyKey,
    get_prototype_of: PropertyKey,
    set_prototype_of: PropertyKey,
    is_extensible: PropertyKey,
    prevent_extensions: PropertyKey,
    own_keys: PropertyKey,
}

impl WellKnown {
    /// Interns every well-known name in `atoms`.
    pub(crate) fn new(atoms: &mut AtomTable) -> Self {
        Self {
            next: atoms.key("next"),
            ret: atoms.key("return"),
            done: atoms.key("done"),
            value: atoms.key("value"),
            values: atoms.key("values"),
            constructor: atoms.key("constructor"),
            then: atoms.key("then"),
            iter_inner: atoms.key("__ecmar_iter_inner"),
            symbol_iterator: None,
            symbol_species: None,
            get: atoms.key("get"),
            set: atoms.key("set"),
            has: atoms.key("has"),
            delete_property: atoms.key("deleteProperty"),
            apply: atoms.key("apply"),
            construct: atoms.key("construct"),
            define_property: atoms.key("defineProperty"),
            get_own_property_descriptor: atoms.key("getOwnPropertyDescriptor"),
            get_prototype_of: atoms.key("getPrototypeOf"),
            set_prototype_of: atoms.key("setPrototypeOf"),
            is_extensible: atoms.key("isExtensible"),
            prevent_extensions: atoms.key("preventExtensions"),
            own_keys: atoms.key("ownKeys"),
        }
    }

    /// Returns the key of a proxy trap name, or `None` for any other name.
    #[inline]
    pub(crate) fn trap(&self, name: &str) -> Option<PropertyKey> {
        Some(match name {
            "get" => self.get,
            "set" => self.set,
            "has" => self.has,
            "deleteProperty" => self.delete_property,
            "apply" => self.apply,
            "construct" => self.construct,
            "defineProperty" => self.define_property,
            "getOwnPropertyDescriptor" => self.get_own_property_descriptor,
            "getPrototypeOf" => self.get_prototype_of,
            "setPrototypeOf" => self.set_prototype_of,
            "isExtensible" => self.is_extensible,
            "preventExtensions" => self.prevent_extensions,
            "ownKeys" => self.own_keys,
            _ => return None,
        })
    }
}

impl Vm {
    /// Returns the string form of `%Symbol.iterator%` without allocating.
    #[inline]
    pub(crate) fn symbol_iterator_name(&self) -> Option<Arc<str>> {
        match self.wk.symbol_iterator? {
            PropertyKey::Symbol(a) | PropertyKey::String(a) => self.shapes.atoms.arc_str(a),
            PropertyKey::Private(_) | PropertyKey::Index(_) => None,
        }
    }

    /// Returns the value of an own data property of a shape-mode ordinary object.
    ///
    /// `None` means the caller must take the generic path. It does not mean the property
    /// is absent.
    #[inline]
    pub(crate) fn own_data_fast(&self, h: Handle, key: PropertyKey) -> Option<JsValue> {
        if h.kind() != HeapKind::Object || self.cur_realm.global_this.as_handle() == Some(h) {
            return None;
        }
        let o = self.heap.obj(h)?;
        if o.is_dict() {
            return None;
        }
        let slot = self.shapes.lookup_key(o.shape(), key)?;
        if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
            return None;
        }
        self.heap.get_object_slot(h, slot)
    }
}
