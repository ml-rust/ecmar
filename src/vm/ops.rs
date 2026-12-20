//! Property access (with inline caches), arithmetic, equality, and `typeof` helpers.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::state::Vm;

impl Vm {
    /// Checks strict equality (`===`), comparing string contents by value.
    pub(crate) fn strict_eq(&self, a: JsValue, b: JsValue) -> bool {
        if let (Some(sa), Some(sb)) = (self.heap.as_str(a), self.heap.as_str(b)) {
            sa == sb
        } else {
            a.strict_eq_non_string(b)
        }
    }

    /// Checks ECMAScript `SameValueZero` equality (like `===`, except `NaN` equals `NaN`).
    pub(crate) fn same_value_zero(&self, a: JsValue, b: JsValue) -> bool {
        if let (Some(na), Some(nb)) = (a.as_number(), b.as_number()) {
            return na == nb || (na.is_nan() && nb.is_nan());
        }
        self.strict_eq(a, b)
    }

    /// Checks abstract equality (`==`).
    pub(crate) fn abstract_eq(&self, a: JsValue, b: JsValue) -> bool {
        if a.is_nullish() && b.is_nullish() {
            return true;
        }
        if a.is_nullish() || b.is_nullish() {
            return false;
        }
        if a.is_number() && b.is_number() {
            return a.strict_eq_non_string(b);
        }
        if let (Some(sa), Some(sb)) = (self.heap.as_str(a), self.heap.as_str(b)) {
            return sa == sb;
        }
        if a.as_bool().is_some() || b.as_bool().is_some() {
            return self.to_number(a) == self.to_number(b);
        }
        if a.is_number() && b.is_string() || a.is_string() && b.is_number() {
            return self.to_number(a) == self.to_number(b);
        }
        a.strict_eq_non_string(b)
    }

    /// Implements ECMAScript `typeof`.
    pub(crate) fn typeof_value(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        let label = if val.is_undefined() {
            "undefined"
        } else if val.is_null() {
            "object"
        } else if val.as_bool().is_some() {
            "boolean"
        } else if val.is_number() {
            "number"
        } else if let Some(h) = val.as_handle() {
            match h.kind() {
                HeapKind::String => "string",
                HeapKind::Function | HeapKind::NativeFn => "function",
                HeapKind::Object
                | HeapKind::Array
                | HeapKind::Promise
                | HeapKind::Map
                | HeapKind::Set => "object",
            }
        } else {
            "undefined"
        };
        self.heap.alloc_string(label)
    }

    /// Reads a named property using the inline cache at `(proto_id, ic_idx)`.
    pub(crate) fn get_prop_ic(
        &mut self,
        obj: JsValue,
        name: &str,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        if obj.is_nullish() {
            return Err(EcmaError::TypeError(format!(
                "Cannot read property '{name}' of null or undefined"
            )));
        }

        let Some(handle) = obj.as_handle() else {
            return Ok(JsValue::undefined());
        };

        match handle.kind() {
            HeapKind::Object => {
                let shape = match self.heap.get(handle) {
                    Some(HeapObject::Object(o)) => o.shape,
                    _ => return Ok(JsValue::undefined()),
                };

                // Fast path: check inline cache for own property slot hit.
                if let Some(slot) = self
                    .protos
                    .get_mut(proto_id as usize)
                    .and_then(|p| p.ics.get_mut(ic_idx as usize))
                    .and_then(|ic| ic.lookup(shape))
                {
                    self.stats.ic_hits += 1;
                    let val = match self.heap.get(handle) {
                        Some(HeapObject::Object(o)) => o.slots.get(slot as usize).copied(),
                        _ => None,
                    };
                    return Ok(val.unwrap_or_else(JsValue::undefined));
                }
                self.stats.ic_misses += 1;

                // Slow path: shape-table lookup, then populate IC on own-property hit.
                if let Some(slot) = self.shapes.lookup(shape, name) {
                    if let Some(ic) = self
                        .protos
                        .get_mut(proto_id as usize)
                        .and_then(|p| p.ics.get_mut(ic_idx as usize))
                    {
                        ic.record(shape, slot);
                    }
                    let val = match self.heap.get(handle) {
                        Some(HeapObject::Object(o)) => o.slots.get(slot as usize).copied(),
                        _ => None,
                    };
                    return Ok(val.unwrap_or_else(JsValue::undefined));
                }

                // Prototype chain walk.
                let proto = match self.heap.get(handle) {
                    Some(HeapObject::Object(o)) => o.proto,
                    _ => None,
                };
                self.get_proto_property(proto.or(self.object_proto), name)
            }
            HeapKind::Array => {
                if name == "length" {
                    let len = match self.heap.get(handle) {
                        Some(HeapObject::Array(a)) => a.len(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                if let Ok(idx) = name.parse::<usize>()
                    && let Some(HeapObject::Array(a)) = self.heap.get(handle)
                {
                    return Ok(a.get(idx).copied().unwrap_or_else(JsValue::undefined));
                }
                self.get_proto_property(self.array_proto, name)
            }
            HeapKind::String => {
                if name == "length" {
                    let len = match self.heap.get(handle) {
                        Some(HeapObject::String(s)) => s.chars().count(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                self.get_proto_property(self.string_proto, name)
            }
            HeapKind::Promise => self.get_proto_property(self.promise_proto, name),
            HeapKind::Map => {
                if name == "size" {
                    let len = match self.heap.get(handle) {
                        Some(HeapObject::Map(m)) => m.entries.len(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                self.get_proto_property(self.map_proto, name)
            }
            HeapKind::Set => {
                if name == "size" {
                    let len = match self.heap.get(handle) {
                        Some(HeapObject::Set(s)) => s.entries.len(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                self.get_proto_property(self.set_proto, name)
            }
            HeapKind::Function => {
                if name == "prototype"
                    && let Some(HeapObject::Function(f)) = self.heap.get(handle)
                    && let Some(proto) = f.prototype
                {
                    return Ok(JsValue::from_handle(proto));
                }
                if let Some(HeapObject::Function(f)) = self.heap.get(handle)
                    && let Some(props) = f.props
                    && let Some(val) = self.heap.get_own_property(props, name, &self.shapes)
                {
                    return Ok(val);
                }
                self.get_proto_property(self.object_proto, name)
            }
            HeapKind::NativeFn => Ok(JsValue::undefined()),
        }
    }

    pub(crate) fn get_proto_property(
        &self,
        mut proto: Option<Handle>,
        name: &str,
    ) -> EcmaResult<JsValue> {
        let mut guard = 0usize;
        while let Some(h) = proto {
            if guard > 64 {
                break;
            }
            guard += 1;
            if let Some(val) = self.heap.get_own_property(h, name, &self.shapes) {
                return Ok(val);
            }
            proto = match self.heap.get(h) {
                Some(HeapObject::Object(o)) => o.proto,
                _ => None,
            };
        }
        Ok(JsValue::undefined())
    }

    /// Writes a named property using the inline cache at `(proto_id, ic_idx)`.
    pub(crate) fn set_prop_ic(
        &mut self,
        obj: JsValue,
        name: &str,
        val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<()> {
        let Some(handle) = obj.as_handle() else {
            return Err(EcmaError::TypeError(format!(
                "Cannot set property '{name}' on primitive"
            )));
        };
        match handle.kind() {
            HeapKind::Object => {
                let shape = match self.heap.get(handle) {
                    Some(HeapObject::Object(o)) => o.shape,
                    _ => return Ok(()),
                };
                if let Some(slot) = self
                    .protos
                    .get_mut(proto_id as usize)
                    .and_then(|p| p.ics.get_mut(ic_idx as usize))
                    .and_then(|ic| ic.lookup(shape))
                {
                    self.stats.ic_hits += 1;
                    if let Some(HeapObject::Object(o)) = self.heap.get_mut(handle)
                        && let Some(cell) = o.slots.get_mut(slot as usize)
                    {
                        *cell = val;
                        return Ok(());
                    }
                }
                self.stats.ic_misses += 1;
                let slot = self
                    .heap
                    .set_property(handle, name, val, &mut self.shapes)?;
                let new_shape = match self.heap.get(handle) {
                    Some(HeapObject::Object(o)) => o.shape,
                    _ => shape,
                };
                if let Some(ic) = self
                    .protos
                    .get_mut(proto_id as usize)
                    .and_then(|p| p.ics.get_mut(ic_idx as usize))
                {
                    ic.record(new_shape, slot);
                }
                Ok(())
            }
            HeapKind::Array => {
                if let Ok(idx) = name.parse::<usize>() {
                    return self.set_array_index(handle, idx, val);
                }
                Ok(())
            }
            HeapKind::Function => {
                if name == "prototype" {
                    if let Some(ph) = val.as_handle()
                        && let Some(HeapObject::Function(f)) = self.heap.get_mut(handle)
                    {
                        f.prototype = Some(ph);
                    }
                    return Ok(());
                }
                let props = match self.heap.get(handle) {
                    Some(HeapObject::Function(f)) => f.props,
                    _ => return Ok(()),
                };
                let props_handle = match props {
                    Some(p) => p,
                    None => {
                        let p = self.heap.alloc_object(self.object_proto)?;
                        if let Some(HeapObject::Function(f)) = self.heap.get_mut(handle) {
                            f.props = Some(p);
                        }
                        p
                    }
                };
                let _ = self
                    .heap
                    .set_property(props_handle, name, val, &mut self.shapes)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn get_index(&mut self, obj: JsValue, key: JsValue) -> EcmaResult<JsValue> {
        let Some(handle) = obj.as_handle() else {
            return Ok(JsValue::undefined());
        };
        match handle.kind() {
            HeapKind::Array => {
                if let Some(num) = key.as_number()
                    && num.is_finite()
                    && num >= 0.0
                    && num.fract() == 0.0
                    && num <= usize::MAX as f64
                    && let Some(HeapObject::Array(a)) = self.heap.get(handle)
                {
                    return Ok(a
                        .get(num as usize)
                        .copied()
                        .unwrap_or_else(JsValue::undefined));
                }
                let name = self.format_value(key);
                if name == "length" {
                    let len = match self.heap.get(handle) {
                        Some(HeapObject::Array(a)) => a.len(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                self.get_proto_property(self.array_proto, &name)
            }
            HeapKind::String => {
                if let Some(num) = key.as_number()
                    && num.is_finite()
                    && num >= 0.0
                    && num.fract() == 0.0
                    && num <= usize::MAX as f64
                    && let Some(HeapObject::String(s)) = self.heap.get(handle)
                    && let Some(ch) = s.chars().nth(num as usize)
                {
                    return self.heap.alloc_string(ch.to_string());
                }
                Ok(JsValue::undefined())
            }
            HeapKind::Object => {
                let name = self.format_value(key);
                if let Some(val) = self.heap.get_own_property(handle, &name, &self.shapes) {
                    return Ok(val);
                }
                let proto = match self.heap.get(handle) {
                    Some(HeapObject::Object(o)) => o.proto,
                    _ => None,
                };
                self.get_proto_property(proto.or(self.object_proto), &name)
            }
            _ => Ok(JsValue::undefined()),
        }
    }

    pub(crate) fn set_index(&mut self, obj: JsValue, key: JsValue, val: JsValue) -> EcmaResult<()> {
        let Some(handle) = obj.as_handle() else {
            return Err(EcmaError::TypeError("Cannot set index on primitive".into()));
        };
        match handle.kind() {
            HeapKind::Array => {
                let idx = self.to_number(key);
                if idx.is_finite() && idx >= 0.0 {
                    self.set_array_index(handle, idx as usize, val)
                } else {
                    Ok(())
                }
            }
            HeapKind::Object => {
                let name = self.format_value(key);
                let _ = self
                    .heap
                    .set_property(handle, &name, val, &mut self.shapes)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn set_array_index(&mut self, handle: Handle, idx: usize, val: JsValue) -> EcmaResult<()> {
        let cur_len = match self.heap.get(handle) {
            Some(HeapObject::Array(a)) => a.len(),
            _ => return Ok(()),
        };
        if idx >= cur_len {
            let grow = (idx + 1 - cur_len).saturating_mul(8);
            self.heap.grow_accounting(grow)?;
        }
        if let Some(HeapObject::Array(a)) = self.heap.get_mut(handle) {
            if idx >= a.len() {
                a.resize(idx + 1, JsValue::undefined());
            }
            if let Some(slot) = a.get_mut(idx) {
                *slot = val;
            }
        }
        Ok(())
    }

    pub(crate) fn own_keys(&self, obj: JsValue) -> Vec<String> {
        let Some(handle) = obj.as_handle() else {
            return Vec::new();
        };
        match self.heap.get(handle) {
            Some(HeapObject::Object(o)) => self
                .shapes
                .get(o.shape)
                .map(|s| s.keys().to_vec())
                .unwrap_or_default(),
            Some(HeapObject::Array(a)) => (0..a.len()).map(|i| i.to_string()).collect(),
            _ => Vec::new(),
        }
    }
}
