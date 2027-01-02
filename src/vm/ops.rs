//! Property access (with inline caches), arithmetic, equality, and `typeof` helpers.

use crate::atom::PropertyKey;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::CellRef;
use crate::property::{PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::RealmId;
use crate::vm::state::{ArrayPropBag, NativeCallable, SYMBOL_KEY_PREFIX, Vm, format_u64_stack};

/// Zero-allocation stack buffer for short property keys (≤ 64 bytes), falling back to `String`.
pub(crate) enum SmallKeyName {
    Stack([u8; 64], u8),
    Heap(String),
}

impl SmallKeyName {
    #[inline]
    pub(crate) fn from_str(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 64 {
            let mut buf = [0u8; 64];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Stack(buf, bytes.len() as u8)
        } else {
            Self::Heap(s.to_owned())
        }
    }

    #[inline]
    pub(crate) fn as_str(&self) -> &str {
        match self {
            Self::Stack(buf, len) => std::str::from_utf8(&buf[..*len as usize]).unwrap_or(""),
            Self::Heap(s) => s.as_str(),
        }
    }
}

/// Hidden key in `array_props` storing logical length for sparse arrays.
/// Uses `SYMBOL_KEY_PREFIX` so `own_keys` skips it automatically.
pub(crate) const SPARSE_LEN_KEY: &str = "\u{0001}__sym_sparse_len";

/// Maximum dense backing vector length allocated eagerly by `new Array(n)` or
/// grown across a gap; sequential writes and dense fills grow past this cap.
pub(crate) const MAX_DENSE_ARRAY_LEN: usize = 65_536;

/// Maximum jump past `elems.len()` that stays dense when growing above `MAX_DENSE_ARRAY_LEN`.
const DENSE_GROW_SLACK: usize = 1024;

/// Result of querying a single own property on any `HeapKind` without walking
/// its prototype chain.
#[derive(Debug, Clone, Copy)]
pub(crate) enum OwnPropLookup {
    /// Own data property with its value and writability.
    Data { value: JsValue, writable: bool },
    /// Own accessor property with optional getter and setter.
    Accessor {
        getter: Option<JsValue>,
        setter: Option<JsValue>,
    },
    /// The handle itself is a `Proxy`; callers must dispatch proxy traps.
    Proxy(Handle),
    /// Virtual `name` property on a `Function` or `NativeFn` (materialized lazily).
    VirtualName,
    /// A `TypedArray` rejected a canonical numeric index (out of bounds, detached, or `-0`).
    /// Per ES2024 §10.4.5.1, lookup must stop without walking the prototype chain.
    StopAbsent,
    /// Property is not an own property on this handle.
    Absent,
}

/// Result of a single prototype-chain lookup for `[[Set]]`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SetPropLookup {
    /// Own writable data property on the receiver.
    OwnDataWritable,
    /// Blocked by an own or inherited non-writable data property, or a virtual
    /// read-only global (`NaN`, `Infinity`, `undefined`).
    ReadOnly,
    /// Own or inherited accessor property (`None` = getter-only accessor).
    Setter(Option<JsValue>),
    /// Receiver lacks the own property and a `Proxy` was found on its prototype chain.
    ProtoProxy(Handle),
    /// Receiver lacks the own property and no prototype entry blocks creation.
    Absent,
}

/// Formats a `usize` into a stack buffer without heap allocation.
fn fmt_usize(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut i = buf.len();
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while n > 0 {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    std::str::from_utf8(&buf[i..]).unwrap_or("0")
}

/// Call handler for Annex B `[[IsHTMLDDA]]` objects (always returns `null`).
fn is_html_dda_call(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(JsValue::null())
}

impl Vm {
    /// Allocates an Annex B `[[IsHTMLDDA]]` exotic object (such as `$262.IsHTMLDDA`).
    pub fn alloc_is_html_dda(&mut self) -> EcmaResult<JsValue> {
        self.alloc_builtin(is_html_dda_call)
    }

    /// Returns `true` if `val` is an Annex B `[[IsHTMLDDA]]` exotic object.
    #[inline]
    pub fn is_html_dda_value(&self, val: JsValue) -> bool {
        let Some(h) = val.as_handle() else {
            return false;
        };
        if h.kind() != HeapKind::NativeFn {
            return false;
        }
        let Some(id) = self.heap.native_fn(h) else {
            return false;
        };
        matches!(
            self.natives.get(id.0 as usize),
            Some(NativeCallable::Builtin(f, _))
                if std::ptr::fn_addr_eq(*f, is_html_dda_call as crate::vm::state::BuiltinFn)
        )
    }
}

/// Parses a canonical ECMAScript array index (`0 <= idx < u32::MAX`, no leading zeros).
#[inline]
fn parse_array_index(name: &str) -> Option<u32> {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 10 {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let idx = name.parse::<u32>().ok()?;
    (idx != u32::MAX).then_some(idx)
}

/// Formats an IEEE-754 `f64` using ECMAScript `Number::toString(10)` rules.
fn format_js_number(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f.is_sign_positive() {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if f == 0.0 {
        return "0".into();
    }
    let abs = f.abs();
    if !(1e-6..1e21).contains(&abs) {
        let s = format!("{f:e}");
        if let Some((mant, exp_str)) = s.split_once('e')
            && let Ok(exp) = exp_str.parse::<i32>()
        {
            return if exp >= 0 {
                format!("{mant}e+{exp}")
            } else {
                format!("{mant}e{exp}")
            };
        }
        return s;
    }
    format!("{f}")
}

/// ES2024 §7.1.21 `CanonicalNumericIndexString`.
pub(crate) fn canonical_numeric_index_string(s: &str) -> Option<f64> {
    if s == "-0" {
        return Some(-0.0);
    }
    let first = s.as_bytes().first().copied()?;
    if !first.is_ascii_digit() && first != b'-' && first != b'N' && first != b'I' {
        return None;
    }
    if s == "NaN" {
        return Some(f64::NAN);
    }
    if s == "Infinity" {
        return Some(f64::INFINITY);
    }
    if s == "-Infinity" {
        return Some(f64::NEG_INFINITY);
    }
    let n = s.parse::<f64>().ok()?;
    if n.is_nan() || n.is_infinite() {
        return None;
    }
    (format_js_number(n) == s).then_some(n)
}

/// Maps a `TypedArrayKind` to the arena header tag stored at cell word 0,
/// or `None` for kinds that share `FAST_META_SLOW`.
#[inline]
const fn typed_array_proto_ic_tag(kind: crate::heap::TypedArrayKind) -> Option<u32> {
    use crate::heap::{
        FAST_META_TA_F32, FAST_META_TA_F64, FAST_META_TA_I16, FAST_META_TA_I32, FAST_META_TA_U8,
        FAST_META_TA_U8C, FAST_META_TA_U16, FAST_META_TA_U32, TypedArrayKind,
    };
    match kind {
        TypedArrayKind::Float32 => Some(FAST_META_TA_F32),
        TypedArrayKind::Float64 => Some(FAST_META_TA_F64),
        TypedArrayKind::Int32 => Some(FAST_META_TA_I32),
        TypedArrayKind::Uint32 => Some(FAST_META_TA_U32),
        TypedArrayKind::Uint8 => Some(FAST_META_TA_U8),
        TypedArrayKind::Uint8Clamped => Some(FAST_META_TA_U8C),
        TypedArrayKind::Int16 => Some(FAST_META_TA_I16),
        TypedArrayKind::Uint16 => Some(FAST_META_TA_U16),
        TypedArrayKind::Int8
        | TypedArrayKind::Float16
        | TypedArrayKind::BigInt64
        | TypedArrayKind::BigUint64 => None,
    }
}

pub(crate) use crate::builtins::typed_array_current_length;

/// Returns `true` if a `TypedArray`'s backing `ArrayBuffer` is immutable.
pub(crate) fn typed_array_is_immutable(heap: &crate::heap::Heap, handle: Handle) -> bool {
    let Some(ta) = heap.typed_array(handle) else {
        return false;
    };
    heap.array_buffer(ta.buffer).is_some_and(|b| b.immutable)
}

/// ES2024 §10.4.5.9 `IsValidIntegerIndex` for a `TypedArray`.
/// Returns `Some(idx)` iff `n` is a non-negative integer (not `-0.0`) strictly less than
/// the typed array's current valid length (returns `None` for detached or out-of-bounds views).
pub(crate) fn typed_array_valid_index(
    heap: &crate::heap::Heap,
    handle: Handle,
    n: f64,
) -> Option<usize> {
    if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n.is_sign_negative() {
        return None;
    }
    let ta = *heap.typed_array(handle)?;
    let cur_len = typed_array_current_length(heap, ta)?;
    if n >= cur_len as f64 {
        return None;
    }
    Some(n as usize)
}

impl Vm {
    /// If `name` is a `CanonicalNumericIndexString`, returns `(numeric_value, is_valid_index)`.
    pub(crate) fn typed_array_numeric_index(
        &self,
        handle: Handle,
        name: &str,
    ) -> Option<(f64, bool)> {
        let n = canonical_numeric_index_string(name)?;
        let valid = typed_array_valid_index(&self.heap, handle, n).is_some();
        Some((n, valid))
    }

    /// Returns `true` if a `TypedArray`'s backing `ArrayBuffer` is immutable.
    pub(crate) fn is_typed_array_immutable(&self, handle: Handle) -> bool {
        typed_array_is_immutable(&self.heap, handle)
    }

    /// ES2024 §10.4.5.10 `IntegerIndexedElementSet(O, index, value)` /
    /// immutable-buffer check for `[[Set]]`.
    /// Returns `Ok(false)` when the backing buffer is immutable (without coercing `val`).
    pub(crate) fn typed_array_element_set(
        &mut self,
        handle: Handle,
        n: f64,
        val: JsValue,
    ) -> EcmaResult<bool> {
        if typed_array_is_immutable(&self.heap, handle) {
            return Ok(false);
        }
        let is_bi = self
            .heap
            .typed_array(handle)
            .is_some_and(|ta| ta.kind.is_bigint());
        if is_bi {
            if let Some(idx) = typed_array_valid_index(&self.heap, handle, n) {
                crate::builtins::write_element_value(self, handle, idx, val)?;
            } else {
                let prim = self.to_primitive_hint(val, "number")?;
                if prim.is_undefined()
                    || prim.is_null()
                    || prim.as_int().is_some()
                    || prim.as_f64().is_some()
                {
                    return Err(EcmaError::TypeError(
                        "Cannot convert value to a BigInt".into(),
                    ));
                }
                if prim
                    .as_handle()
                    .is_some_and(|h| h.kind() == HeapKind::Symbol)
                {
                    return Err(EcmaError::TypeError(
                        "Cannot convert a Symbol value to a BigInt".into(),
                    ));
                }
                let _ = crate::builtins::to_bigint_value(self, prim)?;
            }
            return Ok(true);
        }
        let num = self.to_number_checked(val)?;
        if let Some(idx) = typed_array_valid_index(&self.heap, handle, n) {
            crate::builtins::typed_array_set_num(&mut self.heap, handle, idx, num);
        }
        Ok(true)
    }

    /// Checks whether a `TypedArray` in `start`'s prototype chain intercepts
    /// a canonical numeric index `[[Set]]`.
    ///
    /// Returns:
    /// - `Some(true)` if the `TypedArray` has an invalid index (ES2024 §10.4.5.5
    ///   returns `true` without coercing or writing to the receiver).
    /// - `Some(false)` if the `TypedArray`'s buffer is immutable (returns `false`,
    ///   throwing `TypeError` in strict mode).
    /// - `None` if no `TypedArray` intercepts (proceed with ordinary set on receiver).
    fn check_proto_typed_array_numeric_set_key(
        &self,
        start: Handle,
        key: PropertyKey,
    ) -> Option<bool> {
        let n = match key {
            PropertyKey::Index(i) => i as f64,
            PropertyKey::String(a) => canonical_numeric_index_string(self.shapes.atoms.str(a))?,
            PropertyKey::Symbol(_) | PropertyKey::Private(_) => return None,
        };
        if !matches!(
            self.own_property_of_handle_key(start, key),
            OwnPropLookup::Absent
        ) {
            return None;
        }
        let mut cur = self.direct_proto_of_handle(start);
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > 64 {
                break;
            }
            guard += 1;
            if h.kind() == HeapKind::TypedArray {
                if typed_array_is_immutable(&self.heap, h) {
                    return Some(false);
                }
                if typed_array_valid_index(&self.heap, h, n).is_none() {
                    return Some(true);
                }
                return None;
            }
            if !matches!(
                self.own_property_of_handle_key(h, key),
                OwnPropLookup::Absent
            ) {
                return None;
            }
            cur = self.direct_proto_of_handle(h);
        }
        None
    }
    /// Checks strict equality (`===`), comparing string and BigInt contents by value.
    #[inline]
    pub(crate) fn strict_eq(&self, a: JsValue, b: JsValue) -> bool {
        if let (Some(ia), Some(ib)) = (a.as_int(), b.as_int()) {
            return ia == ib;
        }
        if let (Some(ha), Some(hb)) = (a.as_handle(), b.as_handle())
            && ha.kind() == HeapKind::String
            && hb.kind() == HeapKind::String
        {
            self.heap.string_eq(ha, hb)
        } else if let (Some(ba), Some(bb)) = (self.heap.as_js_bigint(a), self.heap.as_js_bigint(b))
        {
            ba == bb
        } else if let (Some(ha), Some(hb)) = (a.as_handle(), b.as_handle())
            && ha.kind() == HeapKind::Symbol
            && hb.kind() == HeapKind::Symbol
        {
            matches!(
                (self.heap.symbol(ha), self.heap.symbol(hb)),
                (Some(sa), Some(sb)) if sa.id == sb.id
            )
        } else {
            a.strict_eq_non_string(b)
        }
    }

    /// Checks ECMAScript `SameValue(x, y)` equality (like `===`, except `NaN` equals `NaN`
    /// and `+0` does not equal `-0`).
    pub(crate) fn same_value(&self, a: JsValue, b: JsValue) -> bool {
        self.heap.same_value(a, b)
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
            return self.is_html_dda_value(a) || self.is_html_dda_value(b);
        }
        if a.is_number() && b.is_number() {
            return a.strict_eq_non_string(b);
        }
        if let (Some(ha), Some(hb)) = (a.as_handle(), b.as_handle())
            && ha.kind() == HeapKind::String
            && hb.kind() == HeapKind::String
        {
            return self.heap.string_eq(ha, hb);
        }
        if let (Some(ba), Some(bb)) = (self.heap.as_js_bigint(a), self.heap.as_js_bigint(b)) {
            return ba == bb;
        }
        if let Some(ba) = self.heap.as_js_bigint(a) {
            if let Some(nb) = b.as_number() {
                return ba.cmp_f64(nb) == Some(std::cmp::Ordering::Equal);
            }
            if let Some(sb) = self.heap.as_str(b) {
                return crate::bigint::JsBigInt::parse_js_str(&sb).is_some_and(|bb| ba == bb);
            }
            if let Some(bb) = b.as_bool() {
                return ba == crate::bigint::JsBigInt::Small(i128::from(bb));
            }
            return false;
        }
        if let Some(bb) = self.heap.as_js_bigint(b) {
            if let Some(na) = a.as_number() {
                return bb.cmp_f64(na) == Some(std::cmp::Ordering::Equal);
            }
            if let Some(sa) = self.heap.as_str(a) {
                return crate::bigint::JsBigInt::parse_js_str(&sa).is_some_and(|ba| ba == bb);
            }
            if let Some(ba) = a.as_bool() {
                return bb == crate::bigint::JsBigInt::Small(i128::from(ba));
            }
            return false;
        }
        if a.as_bool().is_some() || b.as_bool().is_some() {
            return self.to_number(a) == self.to_number(b);
        }
        if a.is_number() && b.is_string() || a.is_string() && b.is_number() {
            return self.to_number(a) == self.to_number(b);
        }
        a.strict_eq_non_string(b)
    }

    /// Implements ECMAScript `typeof` using cached GC-rooted strings.
    pub(crate) fn typeof_value(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        let (idx, label) = if val.is_undefined() {
            (0usize, "undefined")
        } else if val.is_null() {
            (7, "object")
        } else if val.as_bool().is_some() {
            (1, "boolean")
        } else if val.is_number() {
            (2, "number")
        } else if let Some(h) = val.as_handle() {
            match h.kind() {
                HeapKind::String => (3, "string"),
                HeapKind::Symbol => (4, "symbol"),
                HeapKind::BigInt => (5, "bigint"),
                HeapKind::NativeFn if self.is_html_dda_value(val) => (0, "undefined"),
                HeapKind::Function | HeapKind::NativeFn => (6, "function"),
                HeapKind::Proxy => match self.heap.proxy(h) {
                    Some(px)
                        if px.callable
                            || px.target.as_handle().is_some_and(|th| {
                                matches!(th.kind(), HeapKind::Function | HeapKind::NativeFn)
                            }) =>
                    {
                        (6, "function")
                    }
                    _ => (7, "object"),
                },
                HeapKind::Object
                | HeapKind::Array
                | HeapKind::Promise
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::ArrayBuffer
                | HeapKind::SharedArrayBuffer
                | HeapKind::DataView
                | HeapKind::TypedArray
                | HeapKind::RegExp
                | HeapKind::Generator
                | HeapKind::WeakMap
                | HeapKind::WeakSet
                | HeapKind::WeakRef
                | HeapKind::FinalizationRegistry
                | HeapKind::Iterator
                | HeapKind::Context => (7, "object"),
            }
        } else {
            (0, "undefined")
        };
        if let Some(h) = self.typeof_strings[idx] {
            return Ok(JsValue::from_handle(h));
        }
        let v = self.heap.alloc_string(label)?;
        if let Some(h) = v.as_handle() {
            self.typeof_strings[idx] = Some(h);
        }
        Ok(v)
    }

    /// Populates `self.typeof_strings` if any slot is `None` and returns raw NaN-boxed bits.
    #[cfg(feature = "jit")]
    pub(crate) fn ensure_typeof_bits(&mut self) -> Option<[u64; 8]> {
        const LABELS: [&str; 8] = [
            "undefined",
            "boolean",
            "number",
            "string",
            "symbol",
            "bigint",
            "function",
            "object",
        ];
        let mut bits = [JsValue::undefined().to_bits(); 8];
        for (idx, label) in LABELS.iter().enumerate() {
            let h = if let Some(h) = self.typeof_strings[idx] {
                h
            } else {
                let v = self.heap.alloc_string(*label).ok()?;
                let h = v.as_handle()?;
                self.typeof_strings[idx] = Some(h);
                h
            };
            bits[idx] = JsValue::from_handle(h).to_bits();
        }
        Some(bits)
    }

    #[inline]
    fn match_proto_ic_receiver(&self, entry: &crate::ic::ProtoIcEntry, handle: Handle) -> bool {
        if entry.receiver_kind != handle.kind() || !entry.is_cell_valid() {
            return false;
        }
        match handle.kind() {
            HeapKind::Object => matches!(
                self.heap.obj(handle),
                Some(o)
                    if !o.is_dict()
                        && o.shape() == entry.receiver_shape
                        && o.proto() == entry.expected_proto
            ),
            HeapKind::Array => {
                (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && self.effective_builtin_proto(handle, self.cur_realm.array_proto)
                        == entry.expected_proto
            }
            HeapKind::RegExp => {
                (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && self.effective_builtin_proto(handle, self.cur_realm.regexp_proto)
                        == entry.expected_proto
            }
            HeapKind::DataView => {
                let dv_proto = self
                    .cur_realm
                    .data_view_proto
                    .or(self.cur_realm.object_proto);
                (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && self.effective_builtin_proto(handle, dv_proto) == entry.expected_proto
            }
            HeapKind::TypedArray => {
                let Some(ta) = self.heap.typed_array(handle) else {
                    return false;
                };
                let Some(tag) = typed_array_proto_ic_tag(ta.kind) else {
                    return false;
                };
                if tag != entry.receiver_shape.0 {
                    return false;
                }
                let ta_proto = self
                    .cur_realm
                    .typed_array_protos
                    .get(ta.kind as usize)
                    .copied()
                    .flatten()
                    .or(self.cur_realm.typed_array_proto);
                (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && self.effective_builtin_proto(handle, ta_proto) == entry.expected_proto
            }
            HeapKind::String => self.cur_realm.string_proto == entry.expected_proto,
            HeapKind::Map
            | HeapKind::Set
            | HeapKind::Promise
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer => {
                let default = match handle.kind() {
                    HeapKind::Map => self.cur_realm.map_proto,
                    HeapKind::Set => self.cur_realm.set_proto,
                    HeapKind::Promise => self.cur_realm.promise_proto,
                    HeapKind::WeakMap => self.cur_realm.weak_map_proto,
                    HeapKind::WeakSet => self.cur_realm.weak_set_proto,
                    HeapKind::WeakRef => self.cur_realm.weak_ref_proto,
                    HeapKind::FinalizationRegistry => self.cur_realm.finalization_registry_proto,
                    HeapKind::ArrayBuffer => self
                        .cur_realm
                        .array_buffer_proto
                        .or(self.cur_realm.object_proto),
                    HeapKind::SharedArrayBuffer => self
                        .cur_realm
                        .shared_array_buffer_proto
                        .or(self.cur_realm.object_proto),
                    _ => None,
                };
                (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && self.effective_builtin_proto(handle, default) == entry.expected_proto
            }
            HeapKind::Symbol => {
                self.instance_protos.is_empty()
                    && self.cur_realm.symbol_proto == entry.expected_proto
            }
            HeapKind::Function => {
                if entry.holder_handle.kind() == HeapKind::Function {
                    let Some(f) = self.heap.func(handle) else {
                        return false;
                    };
                    let Some(bag) = f.props() else {
                        return false;
                    };
                    matches!(
                        self.heap.obj(bag),
                        Some(o) if !o.is_dict() && o.shape() == entry.receiver_shape
                    )
                } else {
                    matches!(
                        self.heap.func(handle),
                        Some(f)
                            if f.props().is_none()
                                && !f.has_null_proto()
                                && f.proto()
                                    .or_else(|| self.fn_default_proto(f.is_async(), f.is_generator()))
                                    .or(self.cur_realm.object_proto)
                                    == entry.expected_proto
                    )
                }
            }
            _ => false,
        }
    }

    fn resolve_proto_ic_holder(
        &self,
        mut proto: Option<Handle>,
        name: &str,
        key: Option<PropertyKey>,
    ) -> Option<(Handle, u32, Option<JsValue>)> {
        if matches!(
            name,
            "name" | "length" | "prototype" | "caller" | "arguments"
        ) {
            return None;
        }
        let key = key.or_else(|| self.shapes.atoms.lookup_key(name))?;
        let mut guard = 0usize;
        while let Some(h) = proto {
            if guard > 64 {
                return None;
            }
            guard += 1;
            match self.heap.cell(h) {
                Some(CellRef::Proxy(_)) => return None,
                Some(CellRef::Object(o)) => {
                    if o.is_dict() {
                        return None;
                    }
                    if let Some(slot) = self.shapes.lookup_key(o.shape(), key) {
                        if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
                            return o
                                .accessor(slot)
                                .and_then(|p| p.getter)
                                .map(|g| (h, slot, Some(g)));
                        }
                        return Some((h, slot, None));
                    }
                    proto = o.proto();
                }
                Some(CellRef::Function(f)) => {
                    if let Some(bag) = f.props() {
                        let o = self.heap.obj(bag)?;
                        if o.is_dict() {
                            return None;
                        }
                        if let Some(slot) = self.shapes.lookup_key(o.shape(), key) {
                            if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
                                return o
                                    .accessor(slot)
                                    .and_then(|p| p.getter)
                                    .map(|g| (bag, slot, Some(g)));
                            }
                            return Some((bag, slot, None));
                        }
                    }
                    proto = self.direct_proto_of_handle(h);
                }
                Some(CellRef::NativeFn(id)) => {
                    if let Some(bag) = self.native_props.get(&id.0).copied() {
                        let o = self.heap.obj(bag)?;
                        if o.is_dict() {
                            return None;
                        }
                        if let Some(slot) = self.shapes.lookup_key(o.shape(), key) {
                            if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
                                return o
                                    .accessor(slot)
                                    .and_then(|p| p.getter)
                                    .map(|g| (bag, slot, Some(g)));
                            }
                            return Some((bag, slot, None));
                        }
                    }
                    proto = self.direct_proto_of_handle(h);
                }
                _ => return None,
            }
        }
        None
    }

    #[inline]
    fn find_matching_proto_ic(
        &self,
        handle: Handle,
        proto_id: u32,
        ic_idx: u16,
    ) -> Option<&crate::ic::ProtoIcEntry> {
        let ic = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic(ic_idx as usize))?;
        let count = ic.proto_count();
        if count == 0 {
            return None;
        }
        for slot in &ic.proto_entries()[..count] {
            if let Some(entry) = slot.as_ref()
                && self.match_proto_ic_receiver(entry, handle)
            {
                return Some(entry);
            }
        }
        None
    }

    #[inline]
    fn try_hit_proto_accessor_ic(
        &mut self,
        handle: Handle,
        receiver: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> Option<EcmaResult<JsValue>> {
        let (getter, holder_handle, fast_getter_id) = {
            let entry = self.find_matching_proto_ic(handle, proto_id, ic_idx)?;
            (entry.getter?, entry.holder_handle, entry.fast_getter_id)
        };
        if !self.heap.obj(holder_handle).is_some_and(|h| !h.is_dict()) {
            return None;
        }
        self.stats.ic_hits += 1;
        if let Some(fg_id) = fast_getter_id
            && let Some(spec) = self.fast_getters.get(fg_id as usize)
        {
            let func = spec.func;
            let user_data = spec.user_data;
            let (slots_ptr, slots_len) = self.heap.embedder_slots_raw();
            let mut status: i32 = 0;
            // SAFETY: Caller guaranteed `func` and `user_data` are valid when registering
            // `FastGetterSpec`. `embedder_slots_raw()` returns valid backing storage.
            #[allow(unsafe_code)]
            let bits = unsafe {
                func(
                    user_data,
                    receiver.to_bits(),
                    slots_ptr,
                    slots_len,
                    &mut status,
                )
            };
            if status == 0 {
                return Some(Ok(JsValue::from_bits(bits)));
            }
        }
        #[cfg(feature = "jit")]
        if self.jit_prop_exit_kind == 1 {
            self.stats.jit_exit_getter_public += 1;
            self.jit_prop_exit_kind = 0;
        }
        #[cfg(feature = "jit")]
        let prev_reentry = self.set_jit_reentry_caller("get_prop_getter");
        let res = self.call_compiled_direct(getter, receiver, &[]);
        #[cfg(feature = "jit")]
        self.restore_jit_reentry_caller(prev_reentry);
        Some(res)
    }

    #[inline]
    fn try_load_proto_shape_slot(
        &self,
        handle: Handle,
        proto_id: u32,
        ic_idx: u16,
    ) -> Option<JsValue> {
        if handle.kind() != HeapKind::Object {
            return None;
        }
        let ic = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic(ic_idx as usize))?;
        let count = ic.proto_count();
        let recv = self.heap.obj(handle)?;
        if recv.is_dict() {
            return None;
        }
        let recv_shape = recv.shape();
        let proto_h = recv.proto()?;
        if proto_h.kind() != HeapKind::Object {
            return None;
        }
        let proto_obj = self.heap.obj(proto_h)?;
        if proto_obj.is_dict() {
            return None;
        }
        let proto_shape = proto_obj.shape();
        for slot in &ic.proto_entries()[..count] {
            if let Some(entry) = slot.as_ref()
                && entry.getter.is_none()
                && entry.receiver_kind == HeapKind::Object
                && entry.receiver_shape == recv_shape
                && entry.proto_shape == Some(proto_shape)
            {
                if proto_shape.has_accessor()
                    && self
                        .shapes
                        .slot_attrs(proto_shape, entry.holder_slot)
                        .is_accessor()
                {
                    return None;
                }
                return self.heap.get_object_slot(proto_h, entry.holder_slot);
            }
        }
        None
    }

    #[inline]
    fn try_hit_proto_data_ic(
        &mut self,
        handle: Handle,
        proto_id: u32,
        ic_idx: u16,
    ) -> Option<JsValue> {
        let fast1 = self
            .find_matching_proto_ic(handle, proto_id, ic_idx)
            .and_then(|entry| {
                if entry.getter.is_some() || entry.holder_handle.index() == 0 {
                    return None;
                }
                Some((
                    entry.receiver_kind,
                    entry.receiver_shape,
                    entry.holder_handle,
                    entry.holder_slot,
                ))
            });
        if let Some((receiver_kind, receiver_shape, holder_handle, holder_slot)) = fast1 {
            let val = if receiver_kind == HeapKind::Function
                && holder_handle.kind() == HeapKind::Function
            {
                let bag = self.heap.func(handle)?.props()?;
                let bag_obj = self.heap.obj(bag)?;
                if bag_obj.is_dict() || bag_obj.shape() != receiver_shape {
                    return None;
                }
                if bag_obj.shape().has_accessor()
                    && self
                        .shapes
                        .slot_attrs(bag_obj.shape(), holder_slot)
                        .is_accessor()
                {
                    return None;
                }
                self.heap.get_object_slot(bag, holder_slot)?
            } else {
                match self.heap.obj(holder_handle) {
                    Some(h) if !h.is_dict() => {
                        if h.shape().has_accessor()
                            && self.shapes.slot_attrs(h.shape(), holder_slot).is_accessor()
                        {
                            return None;
                        }
                        self.heap.get_object_slot(holder_handle, holder_slot)?
                    }
                    _ => return None,
                }
            };
            self.stats.ic_hits += 1;
            return Some(val);
        }
        let val = self.try_load_proto_shape_slot(handle, proto_id, ic_idx)?;
        self.stats.ic_hits += 1;
        Some(val)
    }

    fn record_fn_own_bag_ic(
        &mut self,
        handle: Handle,
        bag_shape: crate::shape::ShapeId,
        fn_proto: Option<Handle>,
        slot: u32,
        proto_id: u32,
        ic_idx: u16,
    ) {
        if self.shapes.slot_attrs(bag_shape, slot).is_accessor() {
            return;
        }
        let entry = crate::ic::ProtoIcEntry {
            receiver_kind: HeapKind::Function,
            receiver_shape: bag_shape,
            expected_proto: fn_proto,
            proto_shape: None,
            holder_handle: handle,
            holder_slot: slot,
            getter: None,
            getter_proto_id: None,
            getter_has_context: false,
            fast_getter_id: None,
            cell: self.validity_cell_guard_for(fn_proto),
        };
        let mut ext_delta = 0usize;
        let recorded = if let Some(proto) = self.protos.get_mut(proto_id as usize)
            && let Some((ic, ic_delta)) = proto.ic_mut_with_delta(ic_idx as usize)
        {
            ext_delta += ic_delta;
            if ic.record_proto(entry) {
                ext_delta += proto.ensure_live_proto_ics();
                proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                true
            } else {
                false
            }
        } else {
            false
        };
        if ext_delta > 0 {
            self.add_proto_external_bytes(proto_id as usize, ext_delta);
        }
        if recorded {
            self.mark_proto_ic_young(proto_id);
        }
    }

    fn record_proto_ic(
        &mut self,
        handle: Handle,
        (receiver_shape, expected_proto): (crate::shape::ShapeId, Option<Handle>),
        walk_proto: Option<Handle>,
        name: &str,
        key: Option<PropertyKey>,
        (proto_id, ic_idx): (u32, u16),
    ) {
        let Some((holder_handle, holder_slot, getter)) =
            self.resolve_proto_ic_holder(walk_proto, name, key)
        else {
            return;
        };
        let (getter_proto_id, getter_has_context, fast_getter_id) = match getter
            .and_then(|g| g.as_handle())
            .and_then(|h| self.heap.cell(h))
        {
            Some(CellRef::Function(f))
                if f.bound_this().is_none()
                    && f.bound_new_target().is_none_or(|v| v.is_undefined())
                    && !f.is_async()
                    && !f.is_generator() =>
            {
                (Some(f.proto_id()), f.context().is_some(), None)
            }
            Some(CellRef::NativeFn(id)) => match self.natives.get(id.0 as usize) {
                Some(NativeCallable::HostGetterFast { fast_getter_id, .. }) => {
                    (None, false, Some(*fast_getter_id))
                }
                _ => (None, false, None),
            },
            _ => (None, false, None),
        };
        let proto_shape = if matches!(
            handle.kind(),
            HeapKind::Object
                | HeapKind::Array
                | HeapKind::String
                | HeapKind::RegExp
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::WeakMap
                | HeapKind::WeakSet
        ) && getter.is_none()
            && Some(holder_handle) == expected_proto
        {
            self.heap
                .obj(holder_handle)
                .filter(|o| {
                    !o.is_dict() && !self.shapes.slot_attrs(o.shape(), holder_slot).is_accessor()
                })
                .map(|o| o.shape())
        } else {
            None
        };
        let cell = self.validity_cell_guard_for(expected_proto);
        let entry = crate::ic::ProtoIcEntry {
            receiver_kind: handle.kind(),
            receiver_shape,
            expected_proto,
            proto_shape,
            holder_handle,
            holder_slot,
            getter,
            getter_proto_id,
            getter_has_context,
            fast_getter_id,
            cell,
        };
        let new_live = if entry.receiver_kind == HeapKind::Object {
            crate::ic::LiveProtoIc::from_entry(&entry)
        } else {
            crate::ic::LiveProtoIc::empty()
        };
        let is_obj_plain_getter = entry.receiver_kind == HeapKind::Object;
        let entry_sig = (entry.receiver_kind, entry.getter.is_some());
        let mut recorded_proto_ic = false;
        let mut ext_delta = 0usize;
        if let Some(proto) = self.protos.get_mut(proto_id as usize) {
            let (prev_count, prev_sig) = proto.ic(ic_idx as usize).map_or((0, None), |ic| {
                (
                    ic.proto_count(),
                    ic.proto_entry()
                        .map(|e| (e.receiver_kind, e.getter.is_some())),
                )
            });
            let prev_live_ok = proto.live_proto_ics.get(ic_idx as usize).is_some_and(|p| {
                p.expected_version != u32::MAX
                    && p.getter_proto_id == new_live.getter_proto_id
                    && p.fast_getter_id == new_live.fast_getter_id
            });
            let recorded = if let Some((ic, ic_delta)) = proto.ic_mut_with_delta(ic_idx as usize) {
                ext_delta += ic_delta;
                ic.record_proto(entry)
            } else {
                false
            };
            if recorded {
                ext_delta += proto.ensure_live_proto_ics();
                recorded_proto_ic = true;
                let new_count = proto.ic(ic_idx as usize).map_or(0, |ic| ic.proto_count());
                let in_place_live_update = prev_count == 1
                    && new_count == 1
                    && is_obj_plain_getter
                    && prev_live_ok
                    && new_live.expected_version != u32::MAX
                    && prev_sig == Some(entry_sig);
                let full_live_refresh = prev_count == crate::ic::MAX_POLY_ENTRIES
                    && new_count == crate::ic::MAX_POLY_ENTRIES
                    && is_obj_plain_getter
                    && new_live.expected_version != u32::MAX;
                if let Some(live) = proto.live_proto_ics.get_mut(ic_idx as usize) {
                    *live = new_live;
                }
                if !in_place_live_update && !full_live_refresh {
                    proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                }
            }
        }
        if ext_delta > 0 {
            self.add_proto_external_bytes(proto_id as usize, ext_delta);
        }
        if recorded_proto_ic {
            self.mark_proto_ic_young(proto_id);
        }
    }

    fn record_proto_setter_ic(
        &mut self,
        receiver_shape: crate::shape::ShapeId,
        expected_proto: Option<Handle>,
        setter: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) {
        let setter_proto_id = match setter.as_handle().and_then(|h| self.heap.cell(h)) {
            Some(CellRef::Function(f))
                if f.bound_this().is_none()
                    && f.bound_new_target().is_none_or(|v| v.is_undefined())
                    && !f.is_async()
                    && !f.is_generator() =>
            {
                Some(f.proto_id())
            }
            _ => None,
        };
        let entry = crate::ic::ProtoSetterIcEntry {
            receiver_shape,
            expected_proto,
            holder_slot: 0,
            setter,
            setter_proto_id,
            cell: self.validity_cell_guard_for(expected_proto),
        };
        let mut ext_delta = 0usize;
        let recorded = if let Some(proto) = self.protos.get_mut(proto_id as usize)
            && let Some((ic, ic_delta)) = proto.ic_mut_with_delta(ic_idx as usize)
        {
            ext_delta += ic_delta;
            if ic.record_proto_setter(entry) {
                proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                true
            } else {
                false
            }
        } else {
            false
        };
        if ext_delta > 0 {
            self.add_proto_external_bytes(proto_id as usize, ext_delta);
        }
        if recorded {
            self.mark_proto_ic_young(proto_id);
        }
    }

    /// Attempts a zero-allocation inline cache read for a plain data property on an ordinary object
    /// or its cached prototype chain.
    #[inline]
    pub(crate) fn try_get_prop_ic_fast(
        &mut self,
        obj: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> Option<JsValue> {
        let handle = obj.as_handle()?;
        if handle.kind() == HeapKind::Object {
            if self.heap.is_host_collection(handle) {
                let allow_own_ic = self.heap.host_collection_ref(handle).is_some_and(|c| {
                    !c.supports_indexed() && (!c.supports_named() || !c.has_named_properties())
                });
                if !allow_own_ic {
                    return None;
                }
            }
            let shape = match self.heap.obj(handle) {
                Some(o) if !o.is_dict() => o.shape(),
                _ => return None,
            };
            if let Some(slot) = self
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.ic_slot(ic_idx as usize))
                .and_then(|ic| ic.lookup(shape))
            {
                let val = match self.heap.obj(handle) {
                    Some(o) => {
                        if o.shape().has_accessor()
                            && self.shapes.slot_attrs(o.shape(), slot).is_accessor()
                        {
                            return None;
                        }
                        self.heap.get_object_slot(handle, slot)?
                    }
                    _ => return None,
                };
                self.stats.ic_hits += 1;
                return Some(val);
            }
        }
        // Prototype-chain data-slot fast path.
        if let Some((holder_handle, holder_slot)) = self
            .find_matching_proto_ic(handle, proto_id, ic_idx)
            .and_then(|entry| {
                if entry.getter.is_some() || entry.holder_handle.index() == 0 {
                    return None;
                }
                Some((entry.holder_handle, entry.holder_slot))
            })
        {
            let val = match self.heap.obj(holder_handle) {
                Some(h) if !h.is_dict() => {
                    if h.shape().has_accessor()
                        && self.shapes.slot_attrs(h.shape(), holder_slot).is_accessor()
                    {
                        return None;
                    }
                    self.heap.get_object_slot(holder_handle, holder_slot)?
                }
                _ => return None,
            };
            self.stats.ic_hits += 1;
            return Some(val);
        }
        let val = self.try_load_proto_shape_slot(handle, proto_id, ic_idx)?;
        self.stats.ic_hits += 1;
        Some(val)
    }

    /// Attempts a zero-allocation inline cache write for an existing writable data slot on an ordinary object.
    #[inline]
    pub(crate) fn try_set_prop_ic_fast(
        &mut self,
        obj: JsValue,
        val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> bool {
        let Some(handle) = obj.as_handle() else {
            return false;
        };
        if handle.kind() != HeapKind::Object || self.heap.is_host_collection(handle) {
            return false;
        }
        let (shape, obj_proto, is_prototype) = match self.heap.obj(handle) {
            Some(o) if !o.is_dict() && o.shape().is_plain() && !o.frozen() => {
                (o.shape(), o.proto(), o.is_prototype())
            }
            _ => return false,
        };
        let (slot_opt, tr_opt) = match self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic_slot(ic_idx as usize))
        {
            Some(ic) => {
                let s = ic.lookup(shape);
                let tr = if s.is_none() {
                    ic.lookup_transition(shape, obj_proto)
                        .map(|t| (t.old_shape, t.new_shape, t.slot))
                } else {
                    None
                };
                (s, tr)
            }
            None => return false,
        };
        if let Some(slot) = slot_opt {
            if self.heap.set_object_slot_in_place(handle, slot, val) {
                if is_prototype {
                    self.on_proto_mutated(handle);
                }
                self.stats.ic_hits += 1;
                return true;
            }
            return false;
        }
        if !is_prototype
            && let Some((old_shape, new_shape, slot)) = tr_opt
            && self
                .heap
                .transition_object_slot(handle, old_shape, new_shape, slot, val, obj_proto)
        {
            self.stats.ic_hits += 1;
            return true;
        }
        false
    }

    #[cfg(feature = "jit")]
    fn classify_ic_miss_reason(
        &self,
        proto_id: u32,
        ic_idx: u16,
        is_dict: bool,
        is_accessor: bool,
        is_not_found: bool,
    ) -> &'static str {
        if is_dict {
            return "dict_mode";
        }
        if is_accessor {
            return "accessor";
        }
        let Some(ic) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic_slot(ic_idx as usize))
        else {
            return "uninitialized";
        };
        if ic.state() == crate::ic::IcState::Megamorphic {
            return "megamorphic";
        }
        let has_entries =
            !ic.entries().is_empty() || ic.proto_count() > 0 || ic.transition_entry().is_some();
        if ic.state() == crate::ic::IcState::Uninitialized && !has_entries {
            return "uninitialized";
        }
        let has_stale_cell = ic.proto_entry().is_some_and(|e| !e.is_cell_valid())
            || ic.transition_entry().is_some_and(|e| !e.is_cell_valid());
        if has_stale_cell {
            return "proto_epoch";
        }
        if is_not_found {
            return "not_found";
        }
        if has_entries {
            return "shape_miss";
        }
        "other"
    }

    /// Reads a named property using the inline cache at `(proto_id, ic_idx)`.
    pub(crate) fn get_prop_ic(
        &mut self,
        obj: JsValue,
        name: &str,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        self.get_prop_ic_keyed(obj, name, None, proto_id, ic_idx)
    }

    /// Records an own-property read in `PropertyIc::entries` only when `slot` is a data slot.
    fn record_own_prop_read_ic(
        &mut self,
        shape: crate::shape::ShapeId,
        slot: u32,
        proto_id: u32,
        ic_idx: u16,
    ) {
        if self.shapes.slot_attrs(shape, slot).is_accessor() {
            return;
        }
        let ext_delta = if let Some(proto) = self.protos.get_mut(proto_id as usize)
            && let Some(ic) = proto.ic_slot_mut(ic_idx as usize)
        {
            let (changed, delta) = ic.record_with_delta(shape, slot);
            if changed {
                proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
            }
            delta
        } else {
            0
        };
        if ext_delta > 0 {
            self.add_proto_external_bytes(proto_id as usize, ext_delta);
        }
    }

    /// Records a monomorphic `Proxy` `get` trap IC entry at `(proto_id, ic_idx)` when
    /// handler, trap, and target all satisfy fast-call and §10.5.8 invariant guards.
    #[cfg(feature = "jit")]
    pub(crate) fn maybe_record_proxy_get_ic(
        &mut self,
        proxy_h: Handle,
        key_h: Handle,
        key: Option<PropertyKey>,
        name: &str,
        proto_id: u32,
        ic_idx: u16,
    ) {
        let Some(px) = self.heap.proxy(proxy_h) else {
            return;
        };
        if px.revoked {
            return;
        }
        let (target, handler) = (px.target, px.handler);
        let Some(hh) = handler
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Object && !self.heap.is_host_collection(*h))
        else {
            return;
        };
        let Some(ho) = self.heap.obj(hh) else {
            return;
        };
        if ho.is_dict() || ho.has_host_data() {
            return;
        }
        let handler_shape = ho.shape();
        let get_pk = self.wk.get;
        let Some(trap_slot) = self.shapes.lookup_key(handler_shape, get_pk) else {
            return;
        };
        if (trap_slot as usize) >= crate::heap::INLINE_PROP_SLOTS || trap_slot > u32::from(u16::MAX)
        {
            return;
        }
        if self
            .shapes
            .slot_attrs(handler_shape, trap_slot)
            .is_accessor()
        {
            return;
        }
        let Some(trap_val) = self.heap.get_object_slot(hh, trap_slot) else {
            return;
        };
        let Some(fn_h) = trap_val
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Function)
        else {
            return;
        };
        let Some(fv) = self.heap.func(fn_h) else {
            return;
        };
        if fv.is_async()
            || fv.is_generator()
            || fv.bound_this().is_some()
            || fv.bound_new_target().is_some()
            || fv.captured_with_stack().is_some()
        {
            return;
        }
        let trap_proto_id = fv.proto_id();
        let Some(trap_proto) = self.protos.get(trap_proto_id as usize) else {
            return;
        };
        if trap_proto.is_async || trap_proto.is_generator || trap_proto.param_count > 4 {
            return;
        }
        let Some(th) = target
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Object && !self.heap.is_host_collection(*h))
        else {
            return;
        };
        let Some(to) = self.heap.obj(th) else {
            return;
        };
        if to.is_dict() || to.frozen() || to.has_host_data() {
            return;
        }
        let target_shape = to.shape();
        if let Some(pk) = key.or_else(|| self.shapes.atoms.lookup_key(name))
            && let Some(slot) = self.shapes.lookup_key(target_shape, pk)
        {
            let attrs = self.shapes.slot_attrs(target_shape, slot);
            if !attrs.configurable() && (attrs.is_accessor() || !attrs.writable()) {
                return;
            }
        }
        if let Some(proto) = self.protos.get_mut(proto_id as usize) {
            proto.record_proxy_get_ic(
                ic_idx,
                crate::ic::ProxyGetIc {
                    handler_shape: handler_shape.0,
                    trap_slot: trap_slot as u16,
                    trap_proto_id,
                    target_shape: target_shape.0,
                    key_str_bits: JsValue::from_handle(key_h).to_bits(),
                },
            );
            self.sync_proto_external_bytes(proto_id as usize);
        }
    }

    /// Reads a named property using the inline cache at `(proto_id, ic_idx)`.
    ///
    /// `key` is the pre-resolved key of `name`. With `Some`, own-property lookups
    /// compare atoms only and never hash `name`.
    pub(crate) fn get_prop_ic_keyed(
        &mut self,
        obj: JsValue,
        name: &str,
        key: Option<PropertyKey>,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        if obj.is_nullish() {
            let base = if obj.is_null() { "null" } else { "undefined" };
            return Err(EcmaError::TypeError(format!(
                "Cannot read properties of {base} (reading '{}')",
                self.format_property_key(name)
            )));
        }

        let Some(handle) = obj.as_handle() else {
            #[cfg(feature = "jit")]
            if self.jit_stats_enabled {
                self.record_ic_miss_reason("non_object");
            }
            if obj.is_number() {
                return self.get_proto_property(self.cur_realm.number_proto, obj, name);
            }
            if obj.as_bool().is_some() {
                return self.get_proto_property(self.cur_realm.bool_proto, obj, name);
            }
            return Ok(JsValue::undefined());
        };

        match handle.kind() {
            HeapKind::Object => {
                let key = key.or_else(|| self.shapes.atoms.lookup_key(name));
                let is_host_coll =
                    !Self::is_symbol_key(name) && self.heap.is_host_collection(handle);
                if is_host_coll {
                    let is_override = self.heap.is_host_collection_override(handle);
                    let has_named = is_override
                        && self
                            .heap
                            .host_collection_ref(handle)
                            .is_some_and(|c| c.supports_named() && c.has_named_properties());
                    let needs_early =
                        has_named || name == "length" || parse_array_index(name).is_some();
                    if needs_early
                        && let Some(val) =
                            self.host_collection_get_prop_checked(obj, handle, name, key)?
                    {
                        return Ok(val);
                    }
                }
                if self.heap.obj(handle).is_some_and(|o| o.has_host_data())
                    && let Some(idx) = parse_array_index(name)
                    && let Some(live) = self.read_mapped_arg(handle, idx as usize)
                {
                    return Ok(live);
                }
                let (is_dict, shape, dict_hit) = match self.heap.obj(handle) {
                    Some(o) => {
                        let is_dict = o.is_dict();
                        let hit = if is_dict {
                            o.dict().zip(key).and_then(|(d, k)| {
                                let idx = d.get_index(k)?;
                                let (_, val, desc) = d.get_entry(idx)?;
                                let is_data = !matches!(
                                    desc,
                                    Some(pd) if matches!(pd.kind, PropertyKind::Accessor { .. })
                                );
                                Some((
                                    idx as u32,
                                    val,
                                    is_data,
                                    (d as *const crate::heap::DictProperties) as usize,
                                    d.version,
                                ))
                            })
                        } else {
                            None
                        };
                        (is_dict, o.shape(), hit)
                    }
                    _ => return Ok(JsValue::undefined()),
                };

                if is_dict {
                    self.stats.ic_misses += 1;
                    #[cfg(feature = "jit")]
                    if self.jit_stats_enabled {
                        self.record_ic_miss_reason("dict_mode");
                    }
                    if let Some((slot, val, is_data, dict_ptr, version)) = dict_hit {
                        if is_data {
                            if proto_id != u32::MAX && dict_ptr != 0 {
                                let entry = crate::ic::DictReadIc {
                                    obj_bits: obj.to_bits(),
                                    dict_ptr,
                                    version,
                                    slot,
                                };
                                let (changed, added) = self
                                    .protos
                                    .get_mut(proto_id as usize)
                                    .map_or((false, 0), |p| {
                                        p.record_dict_read_ic(u32::from(ic_idx), entry)
                                    });
                                if added > 0 {
                                    self.add_proto_external_bytes(proto_id as usize, added);
                                }
                                if changed {
                                    self.mark_proto_ic_young(proto_id);
                                }
                            }
                            #[cfg(feature = "ic-check")]
                            self.ic_check_verify_prop(
                                obj,
                                name,
                                val,
                                proto_id,
                                ic_idx,
                                "GetPropIc",
                                "dict_ic",
                            );
                            return Ok(val);
                        }
                        return self.read_object_slot(handle, slot, obj);
                    }
                } else {
                    // Fast path: check inline cache for own property slot hit.
                    if let Some(slot) = self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.ic_slot(ic_idx as usize))
                        .and_then(|ic| ic.lookup(shape))
                    {
                        self.stats.ic_hits += 1;
                        let res = self.read_object_slot(handle, slot, obj);
                        #[cfg(feature = "ic-check")]
                        if let Ok(val) = res {
                            self.ic_check_verify_prop(
                                obj,
                                name,
                                val,
                                proto_id,
                                ic_idx,
                                "GetPropIc",
                                "own_ic",
                            );
                        }
                        return res;
                    }
                    // Fast path: check inline cache for prototype getter hit.
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    // Fast path: check inline cache for prototype data property hit.
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        #[cfg(feature = "ic-check")]
                        self.ic_check_verify_prop(
                            obj,
                            name,
                            val,
                            proto_id,
                            ic_idx,
                            "GetPropIc",
                            "proto_data_ic",
                        );
                        return Ok(val);
                    }
                    self.stats.ic_misses += 1;

                    // Slow path: shape-table lookup, then populate IC on own-property hit.
                    if let Some(slot) = key.and_then(|k| self.shapes.lookup_key(shape, k)) {
                        #[cfg(feature = "jit")]
                        if self.jit_stats_enabled {
                            let is_acc = self.shapes.slot_attrs(shape, slot).is_accessor();
                            let reason = self
                                .classify_ic_miss_reason(proto_id, ic_idx, false, is_acc, false);
                            self.record_ic_miss_reason(reason);
                        }
                        self.record_own_prop_read_ic(shape, slot, proto_id, ic_idx);
                        #[cfg(feature = "jit")]
                        if let Some(PropertyKey::String(atom)) = key
                            && self.realm_of_global_this(handle).is_none()
                        {
                            let allow_writable = self
                                .heap
                                .obj(handle)
                                .is_some_and(|o| !o.frozen() && !o.is_prototype());
                            self.record_mega_prop_own(shape, atom, slot, allow_writable);
                        }
                        return self.read_object_slot(handle, slot, obj);
                    }
                }

                if let Some(gt_realm) = self.realm_of_global_this(handle) {
                    self.ensure_lazy_global_in_realm(gt_realm, name)?;
                    if let Some(&gval) =
                        self.realm_state(gt_realm).and_then(|s| s.globals.get(name))
                    {
                        return Ok(gval);
                    }
                }
                // Prototype chain walk.
                let proto = match self.heap.obj(handle) {
                    Some(o) => o.proto(),
                    _ => None,
                };
                #[cfg(feature = "jit")]
                let pre_ic_reason = if self.jit_stats_enabled && !is_dict {
                    Some(self.classify_ic_miss_reason(proto_id, ic_idx, false, false, false))
                } else {
                    None
                };
                if !is_dict {
                    self.record_proto_ic(
                        handle,
                        (shape, proto),
                        proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                if is_host_coll
                    && self
                        .heap
                        .host_collection_ref(handle)
                        .is_some_and(|c| c.supports_named() && c.has_named_properties())
                    && !match proto {
                        Some(p) => self.find_proto_chain_property(p, name, key, 64)?.0 != 0,
                        None => false,
                    }
                    && let Some(coll) = self.heap.host_collection_rc(handle)
                {
                    if let Some(v) = coll.get_named(self, handle, name)? {
                        return Ok(v);
                    }
                    return Ok(JsValue::undefined());
                }
                let res = self.get_proto_property_keyed(proto, obj, name, key);
                #[cfg(feature = "jit")]
                if !is_dict
                    && !is_host_coll
                    && matches!(&res, Ok(v) if v.is_undefined())
                    && let Some(PropertyKey::String(atom)) = key
                    && self.realm_of_global_this(handle).is_none()
                {
                    let mut chain_clean = true;
                    let mut cur = proto;
                    for _ in 0..64 {
                        let Some(ph) = cur else {
                            break;
                        };
                        if ph.kind() != HeapKind::Object || self.heap.is_host_collection(ph) {
                            chain_clean = false;
                            break;
                        }
                        let Some(po) = self.heap.obj(ph) else {
                            chain_clean = false;
                            break;
                        };
                        cur = po.proto();
                    }
                    if chain_clean && cur.is_none() {
                        let absent_on_proto = match proto {
                            Some(p) => self
                                .find_proto_chain_property(p, name, key, 64)
                                .is_ok_and(|(found, ..)| found == 0),
                            None => true,
                        };
                        if absent_on_proto {
                            let proto_cell = proto.map_or(0, |p| p.index());
                            self.record_mega_prop_chain_absent(shape, atom, proto_cell);
                        }
                    }
                }
                #[cfg(feature = "jit")]
                if let Some(reason) = pre_ic_reason {
                    let final_reason = if matches!(&res, Ok(v) if v.is_undefined())
                        && matches!(reason, "other" | "shape_miss")
                    {
                        "not_found"
                    } else {
                        reason
                    };
                    self.record_ic_miss_reason(final_reason);
                }
                res
            }
            HeapKind::Array => {
                if name == "length" {
                    let len = self.array_logical_len(handle);
                    return Ok(Self::number_to_value(len as f64));
                }
                if let Some(m) = self.get_regexp_match(handle)
                    && let Some(val) = ArrayPropBag::regexp_prop(m.index, m.input, m.groups, name)
                {
                    return Ok(val);
                }
                let entry = if self.array_props_len > 0 {
                    self.array_props.get(&handle).copied()
                } else {
                    None
                };
                if let Some(ArrayPropBag::Obj(bag)) = entry
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if let Some(idx) = parse_array_index(name)
                    && let Some(a) = self.heap.array(handle)
                    && let Some(v) = a.get(idx as usize).copied().filter(|v| !v.is_empty())
                {
                    return Ok(v);
                }
                let arr_proto = self.effective_builtin_proto(handle, self.cur_realm.array_proto);
                if entry.is_none() && arr_proto == self.cur_realm.array_proto {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        #[cfg(feature = "ic-check")]
                        self.ic_check_verify_prop(
                            obj,
                            name,
                            val,
                            proto_id,
                            ic_idx,
                            "GetPropIc",
                            "array_proto_data_ic",
                        );
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.array_proto),
                        self.cur_realm.array_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(arr_proto, obj, name, key)
            }
            HeapKind::String => {
                if name == "length" {
                    let len = self.heap.str_utf16_len(handle).unwrap_or(0);
                    return Ok(JsValue::from_int(len as i32));
                }
                if let Some(idx) = parse_array_index(name) {
                    let idx = idx as usize;
                    match self.heap.string_code_unit_at(handle, idx) {
                        Some(unit) if unit < 128 => {
                            return self.get_or_alloc_ascii_char(unit as u8);
                        }
                        Some(unit) => {
                            return self
                                .heap
                                .alloc_utf16_string(&[unit])
                                .map(JsValue::from_handle);
                        }
                        None => {}
                    }
                }
                if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx) {
                    return res;
                }
                if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                    #[cfg(feature = "ic-check")]
                    self.ic_check_verify_prop(
                        obj,
                        name,
                        val,
                        proto_id,
                        ic_idx,
                        "GetPropIc",
                        "string_proto_data_ic",
                    );
                    return Ok(val);
                }
                self.record_proto_ic(
                    handle,
                    (crate::shape::ShapeId::ROOT, self.cur_realm.string_proto),
                    self.cur_realm.string_proto,
                    name,
                    key,
                    (proto_id, ic_idx),
                );
                self.get_proto_property_keyed(self.cur_realm.string_proto, obj, name, key)
            }
            HeapKind::Promise => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                let eff_proto = self.effective_builtin_proto(handle, self.cur_realm.promise_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && eff_proto == self.cur_realm.promise_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.promise_proto),
                        self.cur_realm.promise_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::Map => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if name == "size" {
                    let len = match self.heap.map(handle) {
                        Some(m) => m.entries.len(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                let eff_proto = self.effective_builtin_proto(handle, self.cur_realm.map_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && eff_proto == self.cur_realm.map_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.map_proto),
                        self.cur_realm.map_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::Set => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if name == "size" {
                    let len = match self.heap.js_set(handle) {
                        Some(s) => s.entries.len(),
                        _ => 0,
                    };
                    return Ok(JsValue::from_int(len as i32));
                }
                let eff_proto = self.effective_builtin_proto(handle, self.cur_realm.set_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && eff_proto == self.cur_realm.set_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.set_proto),
                        self.cur_realm.set_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::Symbol => {
                if name == "description" {
                    let desc = match self.heap.symbol(handle) {
                        Some(sym) => sym.description.clone(),
                        _ => None,
                    };
                    return match desc {
                        Some(s) => self.heap.alloc_string_from_key(&s),
                        None => Ok(JsValue::undefined()),
                    };
                }
                if self.instance_protos.is_empty() {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.symbol_proto),
                        self.cur_realm.symbol_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(self.cur_realm.symbol_proto, obj, name, key)
            }
            HeapKind::ArrayBuffer => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if let Some(b) = self.heap.array_buffer(handle) {
                    if name == "byteLength" {
                        let len = if b.detached { 0 } else { b.data.len() };
                        return Ok(Self::number_to_value(len as f64));
                    }
                    if name == "detached" {
                        return Ok(JsValue::from_bool(b.detached));
                    }
                    if name == "resizable" {
                        return Ok(JsValue::from_bool(b.max_byte_length.is_some()));
                    }
                    if name == "maxByteLength" {
                        let max = if b.detached {
                            0
                        } else {
                            b.max_byte_length.unwrap_or(b.data.len())
                        };
                        return Ok(Self::number_to_value(max as f64));
                    }
                }
                let ab_proto = self
                    .cur_realm
                    .array_buffer_proto
                    .or(self.cur_realm.object_proto);
                let eff_proto = self.effective_builtin_proto(handle, ab_proto);
                if self.instance_protos.is_empty() && own_bag.is_none() && eff_proto == ab_proto {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, ab_proto),
                        ab_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::SharedArrayBuffer => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if name == "byteLength" {
                    let len = match self.heap.shared_buffer(handle) {
                        Some(b) => b.len(),
                        _ => 0,
                    };
                    return Ok(Self::number_to_value(len as f64));
                }
                let sab_proto = self
                    .cur_realm
                    .shared_array_buffer_proto
                    .or(self.cur_realm.object_proto);
                let eff_proto = self.effective_builtin_proto(handle, sab_proto);
                if self.instance_protos.is_empty() && own_bag.is_none() && eff_proto == sab_proto {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, sab_proto),
                        sab_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::DataView => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if let Some(dv) = self.heap.data_view(handle) {
                    let dv = *dv;
                    match name {
                        "buffer" => return Ok(JsValue::from_handle(dv.buffer)),
                        "byteOffset" => {
                            let detached = self
                                .heap
                                .array_buffer(dv.buffer)
                                .is_some_and(|b| b.detached);
                            let buf_len = self.heap.buffer_bytes(dv.buffer).map_or(0, <[u8]>::len);
                            let out_of_bounds = if dv.auto_length {
                                dv.byte_offset > buf_len
                            } else {
                                dv.byte_offset
                                    .checked_add(dv.byte_length)
                                    .is_none_or(|e| e > buf_len)
                            };
                            let off = if detached || out_of_bounds {
                                0
                            } else {
                                dv.byte_offset
                            };
                            return Ok(Self::number_to_value(off as f64));
                        }
                        "byteLength" => {
                            let detached = self
                                .heap
                                .array_buffer(dv.buffer)
                                .is_some_and(|b| b.detached);
                            let buf_len = self.heap.buffer_bytes(dv.buffer).map_or(0, <[u8]>::len);
                            let len = if detached {
                                0
                            } else if dv.auto_length {
                                buf_len.saturating_sub(dv.byte_offset)
                            } else if dv
                                .byte_offset
                                .checked_add(dv.byte_length)
                                .is_none_or(|e| e > buf_len)
                            {
                                0
                            } else {
                                dv.byte_length
                            };
                            return Ok(Self::number_to_value(len as f64));
                        }
                        _ => {}
                    }
                }
                let dv_proto = self
                    .cur_realm
                    .data_view_proto
                    .or(self.cur_realm.object_proto);
                let eff_proto = self.effective_builtin_proto(handle, dv_proto);
                if self.instance_protos.is_empty()
                    && (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && eff_proto == dv_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, dv_proto),
                        dv_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::TypedArray => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if let Some(ta) = self.heap.typed_array(handle) {
                    let ta = *ta;
                    if name == "length" || name == "byteLength" || name == "byteOffset" {
                        let cur_len = typed_array_current_length(&self.heap, ta);
                        let out = if name == "length" {
                            cur_len.unwrap_or(0)
                        } else if name == "byteLength" {
                            cur_len.map_or(0, |l| l * ta.kind.byte_width())
                        } else if cur_len.is_some() {
                            ta.byte_offset
                        } else {
                            0
                        };
                        return Ok(Self::number_to_value(out as f64));
                    }
                    if name == "buffer" {
                        return Ok(JsValue::from_handle(ta.buffer));
                    }
                }
                if let Some(n) = canonical_numeric_index_string(name) {
                    if let Some(idx) = typed_array_valid_index(&self.heap, handle, n) {
                        return Ok(crate::builtins::typed_array_get_mut(
                            &mut self.heap,
                            handle,
                            idx,
                        )
                        .unwrap_or_else(JsValue::undefined));
                    }
                    return Ok(JsValue::undefined());
                }
                let ta_kind = self.heap.typed_array(handle).map(|ta| ta.kind);
                let ta_proto = match ta_kind {
                    Some(kind) => self
                        .cur_realm
                        .typed_array_protos
                        .get(kind as usize)
                        .copied()
                        .flatten()
                        .or(self.cur_realm.typed_array_proto),
                    _ => self.cur_realm.typed_array_proto,
                };
                let eff_proto = self.effective_builtin_proto(handle, ta_proto);
                if self.instance_protos.is_empty()
                    && let Some(kind) = ta_kind
                    && let Some(tag) = typed_array_proto_ic_tag(kind)
                    && (self.array_props_len == 0 || !self.array_props.contains_key(&handle))
                    && eff_proto == ta_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId(tag), ta_proto),
                        ta_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(eff_proto, obj, name, key)
            }
            HeapKind::Proxy => {
                let key_val = if let Some(pk) = key.or_else(|| self.shapes.atoms.lookup_key(name)) {
                    self.get_or_alloc_atom_str(pk)?
                } else {
                    self.heap.alloc_string(name)?
                };
                if let Some(kh) = key_val.as_handle() {
                    #[cfg(feature = "jit")]
                    self.maybe_record_proxy_get_ic(handle, kh, key, name, proto_id, ic_idx);
                    crate::builtins::proxy_get_with_handle(self, handle, kh, obj)
                } else {
                    crate::builtins::proxy_get(self, handle, key_val, obj)
                }
            }
            HeapKind::WeakMap => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                let proto = self.effective_builtin_proto(handle, self.cur_realm.weak_map_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && proto == self.cur_realm.weak_map_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.weak_map_proto),
                        self.cur_realm.weak_map_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(proto, obj, name, key)
            }
            HeapKind::WeakSet => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                let proto = self.effective_builtin_proto(handle, self.cur_realm.weak_set_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && proto == self.cur_realm.weak_set_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.weak_set_proto),
                        self.cur_realm.weak_set_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(proto, obj, name, key)
            }
            HeapKind::WeakRef => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                let proto = self.effective_builtin_proto(handle, self.cur_realm.weak_ref_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && proto == self.cur_realm.weak_ref_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.weak_ref_proto),
                        self.cur_realm.weak_ref_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(proto, obj, name, key)
            }
            HeapKind::FinalizationRegistry => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                let proto = self
                    .effective_builtin_proto(handle, self.cur_realm.finalization_registry_proto);
                if self.instance_protos.is_empty()
                    && own_bag.is_none()
                    && proto == self.cur_realm.finalization_registry_proto
                {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (
                            crate::shape::ShapeId::ROOT,
                            self.cur_realm.finalization_registry_proto,
                        ),
                        self.cur_realm.finalization_registry_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(proto, obj, name, key)
            }
            HeapKind::BigInt => {
                self.ensure_lazy_bigint()?;
                self.get_proto_property(self.cur_realm.bigint_proto, obj, name)
            }
            HeapKind::Iterator => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if (name == "return" || name == "throw")
                    && let Some(inner) = self.heap.iterator(handle).and_then(|it| match it.source {
                        crate::heap::IteratorSource::Record { iter, .. } => Some(iter),
                        _ => None,
                    })
                {
                    let method = self.get_prop_ic(inner, name, u32::MAX, 0)?;
                    if method.is_nullish() || !Self::is_callable_value(method) {
                        return Ok(method);
                    }
                    let id = self.alloc_native(crate::vm::NativeCallable::Bound {
                        target: method,
                        this_arg: inner,
                        bound_args: Vec::new(),
                    })?;
                    let h = self.heap.alloc(crate::HeapObject::NativeFn(id))?;
                    return Ok(JsValue::from_handle(h));
                }
                let proto = crate::builtins::iterator_instance_proto(self, handle);
                self.get_proto_property(proto, obj, name)
            }
            HeapKind::Context => Ok(JsValue::undefined()),
            HeapKind::RegExp => {
                let own_bag = (self.array_props_len > 0)
                    .then(|| self.array_props.get(&handle).copied())
                    .flatten();
                if let Some(ArrayPropBag::Obj(bag)) = own_bag
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                if let Some(re) = self.heap.regexp(handle) {
                    match name {
                        "source" => {
                            if let Some(units) = crate::heap::decode_utf16_key(&re.source) {
                                let escaped = crate::builtins::escape_regexp_pattern_u16(&units);
                                return self
                                    .heap
                                    .alloc_utf16_string_vec(escaped)
                                    .map(JsValue::from_handle);
                            }
                            let s = crate::builtins::escape_regexp_pattern(&re.source);
                            return self.heap.alloc_string(s);
                        }
                        "flags" => {
                            let f = re.flags.clone();
                            let re_proto =
                                self.effective_builtin_proto(handle, self.cur_realm.regexp_proto);
                            if let Some(p) = re_proto
                                && self
                                    .heap
                                    .get_property_descriptor(p, "flags", &self.shapes)
                                    .is_some()
                            {
                                return self.get_proto_property(re_proto, obj, "flags");
                            }
                            return self.heap.alloc_string(f);
                        }
                        "ignoreCase" => return Ok(JsValue::from_bool(re.ignore_case)),
                        "multiline" => return Ok(JsValue::from_bool(re.multiline)),
                        "dotAll" => return Ok(JsValue::from_bool(re.dot_all)),
                        "global" => return Ok(JsValue::from_bool(re.global)),
                        "sticky" => return Ok(JsValue::from_bool(re.sticky)),
                        "lastIndex" => return Ok(Self::number_to_value(re.last_index as f64)),
                        _ => {}
                    }
                }
                let re_proto = self.effective_builtin_proto(handle, self.cur_realm.regexp_proto);
                if own_bag.is_none() && re_proto == self.cur_realm.regexp_proto {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, self.cur_realm.regexp_proto),
                        self.cur_realm.regexp_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_proto_property_keyed(re_proto, obj, name, key)
            }
            HeapKind::Generator => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                    && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                {
                    return Ok(val);
                }
                let is_async = match self.heap.generator(handle) {
                    Some(g) => g.is_async,
                    _ => false,
                };
                let proto = if is_async {
                    self.cur_realm.async_generator_proto
                } else {
                    self.cur_realm.generator_proto
                };
                self.get_proto_property(proto, obj, name)
            }
            HeapKind::Function => {
                if name == "prototype" {
                    let props = match self.heap.func(handle) {
                        Some(f) => f.props(),
                        _ => None,
                    };
                    if let Some(props) = props
                        && let Some(val) =
                            self.read_bag_property_keyed(props, "prototype", key, obj)?
                    {
                        return Ok(val);
                    }
                    if let Some(proto) = self.ensure_fn_prototype(handle)? {
                        return Ok(JsValue::from_handle(proto));
                    }
                    return Ok(JsValue::undefined());
                }
                let (
                    props,
                    fn_proto,
                    fn_has_null_proto,
                    fn_proto_id,
                    is_async,
                    is_generator,
                    has_ctor_proto,
                ) = match self.heap.func(handle) {
                    Some(f) => (
                        f.props(),
                        f.proto(),
                        f.has_null_proto(),
                        f.proto_id(),
                        f.is_async(),
                        f.is_generator(),
                        f.has_lazy_proto() || f.prototype().is_some(),
                    ),
                    _ => return Ok(JsValue::undefined()),
                };
                let is_virtual = name == "name"
                    || name == "length"
                    || ((name == "caller" || name == "arguments")
                        && !is_async
                        && !is_generator
                        && has_ctor_proto);
                if let Some(bag) = props {
                    if !is_virtual
                        && let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx)
                    {
                        return Ok(val);
                    }
                    let bag_lookup = key.or_else(|| self.shapes.atoms.lookup_key(name));
                    let bag_info = self.heap.obj(bag).and_then(|o| {
                        if let Some(dict) = o.dict() {
                            bag_lookup
                                .and_then(|k| dict.get_index(k).map(|i| i as u32))
                                .map(|s| (true, o.shape(), s))
                        } else {
                            bag_lookup
                                .and_then(|k| self.shapes.lookup_key(o.shape(), k))
                                .map(|s| (false, o.shape(), s))
                        }
                    });
                    if let Some((is_dict, bag_shape, slot)) = bag_info {
                        if !is_dict && !is_virtual {
                            self.record_fn_own_bag_ic(
                                handle, bag_shape, fn_proto, slot, proto_id, ic_idx,
                            );
                        }
                        return self.read_object_slot(bag, slot, obj);
                    }
                }
                if (name == "caller" || name == "arguments")
                    && !is_async
                    && !is_generator
                    && has_ctor_proto
                    && let Some(p) = self.protos.get(fn_proto_id as usize)
                    && !p.is_strict
                    && !p.is_arrow
                    && !p.is_async
                    && !p.is_generator
                    && !p.is_class_ctor
                {
                    return Ok(JsValue::null());
                }
                if name == "name"
                    && !props.is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_name", &self.shapes)
                            .is_some()
                    })
                {
                    let fn_name = self
                        .protos
                        .get(fn_proto_id as usize)
                        .and_then(|p| p.name.clone())
                        .unwrap_or_default();
                    return self.heap.alloc_string(fn_name);
                }
                if name == "length"
                    && !props.is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_length", &self.shapes)
                            .is_some()
                    })
                {
                    let param_count = self
                        .protos
                        .get(fn_proto_id as usize)
                        .map_or(0, |p| p.param_count as i32);
                    return Ok(JsValue::from_int(param_count));
                }
                let walk_proto = if fn_has_null_proto {
                    None
                } else {
                    fn_proto
                        .or_else(|| self.fn_default_proto(is_async, is_generator))
                        .or(self.cur_realm.object_proto)
                };
                if walk_proto.is_some() && props.is_none() && !is_virtual {
                    if let Some(res) = self.try_hit_proto_accessor_ic(handle, obj, proto_id, ic_idx)
                    {
                        return res;
                    }
                    if let Some(val) = self.try_hit_proto_data_ic(handle, proto_id, ic_idx) {
                        return Ok(val);
                    }
                    self.record_proto_ic(
                        handle,
                        (crate::shape::ShapeId::ROOT, walk_proto),
                        walk_proto,
                        name,
                        key,
                        (proto_id, ic_idx),
                    );
                }
                self.get_function_proto_property_keyed(walk_proto, obj, name, key)
            }
            HeapKind::NativeFn => {
                if let Some(id) = self.heap.native_fn(handle) {
                    let nid = id.0;
                    if name == "prototype" {
                        if let Some(
                            NativeCallable::HostCtor { prototype, .. }
                            | NativeCallable::BuiltinCtor { prototype, .. },
                        ) = self.natives.get(nid as usize)
                        {
                            return Ok(JsValue::from_handle(*prototype));
                        }
                        if let Some(bag) = self.native_props.get(&nid).copied()
                            && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                        {
                            return Ok(val);
                        }
                        return Ok(JsValue::undefined());
                    }
                    if let Some(bag) = self.native_props.get(&nid).copied()
                        && let Some(val) = self.read_bag_property_keyed(bag, name, key, obj)?
                    {
                        return Ok(val);
                    }
                    if name == "name"
                        && !self.native_props.get(&nid).copied().is_some_and(|p| {
                            self.heap
                                .get_own_property(p, "__ecmar_del_name", &self.shapes)
                                .is_some()
                        })
                        && matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::PromiseResolve { .. }
                                    | NativeCallable::PromiseReject { .. }
                                    | NativeCallable::PromiseAllFulfill { .. }
                                    | NativeCallable::PromiseAllReject { .. }
                            )
                        )
                    {
                        return self.heap.alloc_string("");
                    }
                    if name == "length"
                        && !self.native_props.get(&nid).copied().is_some_and(|p| {
                            self.heap
                                .get_own_property(p, "__ecmar_del_length", &self.shapes)
                                .is_some()
                        })
                    {
                        let len = if matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::PromiseResolve { .. }
                                    | NativeCallable::PromiseReject { .. }
                                    | NativeCallable::PromiseAllFulfill { .. }
                                    | NativeCallable::PromiseAllReject { .. }
                            )
                        ) {
                            1
                        } else {
                            0
                        };
                        return Ok(JsValue::from_int(len));
                    }
                }
                if name == "prototype" {
                    return Ok(JsValue::undefined());
                }
                self.get_function_proto_property_keyed(self.callable_proto(handle), obj, name, key)
            }
        }
    }

    /// Reads a property from an auxiliary property-bag object, invoking any accessor getter.
    fn read_bag_property(
        &mut self,
        bag: Handle,
        name: &str,
        receiver: JsValue,
    ) -> EcmaResult<Option<JsValue>> {
        self.read_bag_property_keyed(bag, name, None, receiver)
    }

    /// Reads a property from an auxiliary property-bag object using a pre-resolved key when given.
    fn read_bag_property_keyed(
        &mut self,
        bag: Handle,
        name: &str,
        key: Option<PropertyKey>,
        receiver: JsValue,
    ) -> EcmaResult<Option<JsValue>> {
        let key = key.or_else(|| self.shapes.atoms.lookup_key(name));
        let slot = match self.heap.obj(bag) {
            Some(o) => {
                if let Some(dict) = o.dict() {
                    key.and_then(|k| dict.get_index(k).map(|i| i as u32))
                } else {
                    key.and_then(|k| self.shapes.lookup_key(o.shape(), k))
                }
            }
            _ => None,
        };
        match slot {
            Some(s) => Ok(Some(self.read_object_slot(bag, s, receiver)?)),
            None => Ok(None),
        }
    }

    /// Reads an own property slot, invoking any accessor getter with `this = receiver`.
    fn read_object_slot(
        &mut self,
        handle: Handle,
        slot: u32,
        receiver: JsValue,
    ) -> EcmaResult<JsValue> {
        let (val, getter) = match self.heap.obj(handle) {
            Some(o) => {
                if let Some(dict) = o.dict() {
                    if let Some((_, v, desc_opt)) = dict.get_entry(slot as usize) {
                        if let Some(desc) = desc_opt
                            && let PropertyKind::Accessor { getter, .. } = desc.kind
                        {
                            (None, Some(getter))
                        } else {
                            (Some(v), None)
                        }
                    } else {
                        (None, None)
                    }
                } else if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
                    let getter = o.accessor(slot).and_then(|p| p.getter);
                    (None, Some(getter))
                } else {
                    (self.heap.get_object_slot(handle, slot), None)
                }
            }
            _ => (None, None),
        };
        if let Some(getter_opt) = getter {
            return match getter_opt {
                Some(g) => {
                    #[cfg(feature = "jit")]
                    if self.jit_prop_exit_kind == 1 {
                        self.stats.jit_exit_getter_public += 1;
                        self.jit_prop_exit_kind = 0;
                    }
                    #[cfg(feature = "jit")]
                    let prev_reentry = self.set_jit_reentry_caller("get_prop_getter");
                    let res = self.call_compiled_direct(g, receiver, &[]);
                    #[cfg(feature = "jit")]
                    self.restore_jit_reentry_caller(prev_reentry);
                    res
                }
                None => Ok(JsValue::undefined()),
            };
        }
        Ok(val.unwrap_or_else(JsValue::undefined))
    }

    /// Returns the default `[[Prototype]]` of a function without an explicit one.
    ///
    /// Only root realm functions leave it out: `make_closure` stores it in the others, so
    /// that the running realm does not matter here or in JIT code.
    #[inline]
    pub(crate) fn fn_default_proto(&self, is_async: bool, is_generator: bool) -> Option<Handle> {
        self.realm_state(RealmId::ROOT)
            .unwrap_or(&self.cur_realm)
            .fn_proto_for(is_async, is_generator)
    }

    /// Parses a canonical non-negative array index from a JS property key `JsValue`.
    #[inline]
    fn mapped_arg_index_from_key(&self, key: JsValue) -> Option<usize> {
        if let Some(i) = key.as_int() {
            return usize::try_from(i).ok();
        }
        if let Some(num) = key.as_number()
            && num.is_finite()
            && num >= 0.0
            && num.fract() == 0.0
            && num < f64::from(u32::MAX)
        {
            return Some(num as usize);
        }
        if let Some(s) = self.heap.as_str(key) {
            return parse_array_index(&s).map(|i| i as usize);
        }
        None
    }

    /// Reads the live mapped parameter value for `arguments[idx]`, if still mapped.
    #[inline]
    fn read_mapped_arg(&self, args_h: Handle, idx: usize) -> Option<JsValue> {
        if !self.heap.obj(args_h).is_some_and(|o| o.has_host_data()) {
            return None;
        }
        let ad = self
            .heap
            .host_data::<crate::builtins::ArgumentsData>(args_h)?;
        let (ctx_val, slot) = ad.get(idx)?;
        let ctx_h = ctx_val.as_handle()?;
        self.heap.context_slot(ctx_h, slot)
    }

    /// Writes `val` to the mapped parameter slot for `arguments[idx]`, if still mapped.
    #[inline]
    pub(crate) fn write_mapped_arg(&mut self, args_h: Handle, idx: usize, val: JsValue) -> bool {
        if !self.heap.obj(args_h).is_some_and(|o| o.has_host_data()) {
            return false;
        }
        let Some((ctx_val, slot)) = self
            .heap
            .host_data::<crate::builtins::ArgumentsData>(args_h)
            .and_then(|ad| ad.get(idx))
        else {
            return false;
        };
        if let Some(ctx_h) = ctx_val.as_handle() {
            self.heap.set_context_slot(ctx_h, slot, val)
        } else {
            false
        }
    }

    /// Removes `idx` from `arguments`'s `[[ParameterMap]]` after deletion.
    #[inline]
    fn unlink_mapped_arg(&mut self, args_h: Handle, idx: usize) {
        if self.heap.obj(args_h).is_some_and(|o| o.has_host_data())
            && let Some(ad) = self
                .heap
                .host_data_mut::<crate::builtins::ArgumentsData>(args_h)
        {
            ad.unlink(idx);
        }
    }

    /// Resolves a `PropertyKey` to a mapped `arguments` index when `has_host_data` is set.
    #[inline]
    pub(crate) fn mapped_arg_index_from_prop_key(&self, key: PropertyKey) -> Option<usize> {
        match key {
            PropertyKey::Index(i) => Some(i as usize),
            PropertyKey::String(a) => {
                parse_array_index(self.shapes.atoms.str(a)).map(|i| i as usize)
            }
            PropertyKey::Symbol(_) | PropertyKey::Private(_) => None,
        }
    }

    /// Looks up an own property on an ordinary `Object` cell without walking its prototype.
    #[inline]
    fn lookup_object_own_prop(&self, h: Handle, key: Option<PropertyKey>) -> OwnPropLookup {
        let Some(o) = self.heap.obj(h) else {
            return OwnPropLookup::Absent;
        };
        let Some(k) = key else {
            return OwnPropLookup::Absent;
        };
        if let Some(dict) = o.dict() {
            if let Some((val, desc_opt)) = dict.get(k) {
                if let Some(desc) = desc_opt
                    && let PropertyKind::Accessor { getter, setter } = desc.kind
                {
                    return OwnPropLookup::Accessor { getter, setter };
                }
                let value = if o.has_host_data()
                    && let Some(idx) = self.mapped_arg_index_from_prop_key(k)
                    && let Some(live) = self.read_mapped_arg(h, idx)
                {
                    live
                } else {
                    val
                };
                let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                return OwnPropLookup::Data { value, writable };
            }
        } else if let Some(slot) = self.shapes.lookup_key(o.shape(), k) {
            let attrs = self.shapes.slot_attrs(o.shape(), slot);
            if attrs.is_accessor() {
                let pair = o.accessor(slot).unwrap_or_default();
                return OwnPropLookup::Accessor {
                    getter: pair.getter,
                    setter: pair.setter,
                };
            }
            let value = if o.has_host_data()
                && let Some(idx) = self.mapped_arg_index_from_prop_key(k)
                && let Some(live) = self.read_mapped_arg(h, idx)
            {
                live
            } else {
                self.heap
                    .get_object_slot(h, slot)
                    .unwrap_or_else(JsValue::undefined)
            };
            return OwnPropLookup::Data {
                value,
                writable: attrs.writable(),
            };
        }
        OwnPropLookup::Absent
    }

    /// Looks up an own property stored in the side-table property bag of a built-in handle.
    #[inline]
    fn lookup_builtin_bag_own_prop(&self, h: Handle, key: Option<PropertyKey>) -> OwnPropLookup {
        if self.array_props_len == 0 {
            return OwnPropLookup::Absent;
        }
        match self.array_props.get(&h).copied() {
            Some(ArrayPropBag::Obj(bag)) => self.lookup_object_own_prop(bag, key),
            None => OwnPropLookup::Absent,
        }
    }

    /// Non-effectful `[[Prototype]]` lookup for any non-`Proxy` heap handle.
    /// Returns `None` for `Proxy`; callers that need proxy traps must use
    /// [`Self::prototype_of_handle`].
    #[inline]
    pub(crate) fn direct_proto_of_handle(&self, h: Handle) -> Option<Handle> {
        if h.kind() == HeapKind::Proxy {
            return None;
        }
        crate::builtins::get_proto_handle(self, h)
    }

    /// Returns `[[GetPrototypeOf]]()` for any heap handle, dispatching the
    /// `getPrototypeOf` trap for `Proxy`.
    pub(crate) fn prototype_of_handle(&mut self, h: Handle) -> EcmaResult<Option<Handle>> {
        if h.kind() == HeapKind::Proxy {
            let proto = crate::builtins::proxy_get_prototype_of(self, h)?;
            return Ok(proto.as_handle());
        }
        if h.kind() == HeapKind::BigInt {
            self.ensure_lazy_bigint()?;
        }
        Ok(self.direct_proto_of_handle(h))
    }

    /// Looks up a single own property on ANY `HeapKind` without walking its prototype chain.
    pub(crate) fn own_property_of_handle(
        &self,
        h: Handle,
        name: &str,
        key: Option<PropertyKey>,
    ) -> OwnPropLookup {
        match h.kind() {
            HeapKind::Object => {
                let res = self.lookup_object_own_prop(h, key);
                if !matches!(res, OwnPropLookup::Absent) {
                    return res;
                }
                if let Some(gt_realm) = self.realm_of_global_this(h)
                    && let Some(&val) = self.realm_state(gt_realm).and_then(|s| s.globals.get(name))
                {
                    let writable = !matches!(name, "NaN" | "Infinity" | "undefined");
                    return OwnPropLookup::Data {
                        value: val,
                        writable,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::Array => {
                if name == "length" {
                    let bag_res = self.lookup_builtin_bag_own_prop(h, key);
                    if !matches!(bag_res, OwnPropLookup::Absent) {
                        return bag_res;
                    }
                    let len = self.array_logical_len(h);
                    return OwnPropLookup::Data {
                        value: Self::number_to_value(len as f64),
                        writable: true,
                    };
                }
                if let Some(m) = self.get_regexp_match(h)
                    && let Some(val) = ArrayPropBag::regexp_prop(m.index, m.input, m.groups, name)
                {
                    let bag_res = self.lookup_builtin_bag_own_prop(h, key);
                    if !matches!(bag_res, OwnPropLookup::Absent) {
                        return bag_res;
                    }
                    return OwnPropLookup::Data {
                        value: val,
                        writable: true,
                    };
                }
                let bag_res = self.lookup_builtin_bag_own_prop(h, key);
                if !matches!(bag_res, OwnPropLookup::Absent) {
                    return bag_res;
                }
                if let Some(idx) = parse_array_index(name)
                    && let Some(a) = self.heap.array(h)
                    && let Some(v) = a.get(idx as usize).copied().filter(|v| !v.is_empty())
                {
                    return OwnPropLookup::Data {
                        value: v,
                        writable: true,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::TypedArray => {
                if let Some(n) = canonical_numeric_index_string(name) {
                    if let Some(idx) = typed_array_valid_index(&self.heap, h, n) {
                        let val = crate::builtins::typed_array_get(&self.heap, h, idx)
                            .unwrap_or_else(JsValue::undefined);
                        return OwnPropLookup::Data {
                            value: val,
                            writable: !typed_array_is_immutable(&self.heap, h),
                        };
                    }
                    return OwnPropLookup::StopAbsent;
                }
                self.lookup_builtin_bag_own_prop(h, key)
            }
            HeapKind::Function => {
                let Some(f) = self.heap.func(h) else {
                    return OwnPropLookup::Absent;
                };
                if let Some(props) = f.props() {
                    let res = self.lookup_object_own_prop(props, key);
                    if !matches!(res, OwnPropLookup::Absent) {
                        return res;
                    }
                }
                if name == "name" {
                    let deleted = f.props().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_name", &self.shapes)
                            .is_some()
                    });
                    if !deleted {
                        return OwnPropLookup::VirtualName;
                    }
                }
                if name == "length" {
                    let deleted = f.props().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_length", &self.shapes)
                            .is_some()
                    });
                    if !deleted {
                        let param_count = self
                            .protos
                            .get(f.proto_id() as usize)
                            .map_or(0, |p| p.param_count as i32);
                        return OwnPropLookup::Data {
                            value: JsValue::from_int(param_count),
                            writable: false,
                        };
                    }
                }
                OwnPropLookup::Absent
            }
            HeapKind::NativeFn => {
                let Some(id) = self.heap.native_fn(h) else {
                    return OwnPropLookup::Absent;
                };
                let nid = id.0;
                if let Some(bag) = self.native_props.get(&nid).copied() {
                    let res = self.lookup_object_own_prop(bag, key);
                    if !matches!(res, OwnPropLookup::Absent) {
                        return res;
                    }
                }
                if name == "name" {
                    let deleted = self.native_props.get(&nid).copied().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_name", &self.shapes)
                            .is_some()
                    });
                    if !deleted
                        && matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::PromiseResolve { .. }
                                    | NativeCallable::PromiseReject { .. }
                                    | NativeCallable::PromiseAllFulfill { .. }
                                    | NativeCallable::PromiseAllReject { .. }
                            )
                        )
                    {
                        return OwnPropLookup::VirtualName;
                    }
                }
                if name == "length" {
                    let deleted = self.native_props.get(&nid).copied().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_length", &self.shapes)
                            .is_some()
                    });
                    if !deleted {
                        let len = if matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::PromiseResolve { .. }
                                    | NativeCallable::PromiseReject { .. }
                                    | NativeCallable::PromiseAllFulfill { .. }
                                    | NativeCallable::PromiseAllReject { .. }
                            )
                        ) {
                            1
                        } else {
                            0
                        };
                        return OwnPropLookup::Data {
                            value: JsValue::from_int(len),
                            writable: false,
                        };
                    }
                }
                OwnPropLookup::Absent
            }
            HeapKind::RegExp => {
                let bag_res = self.lookup_builtin_bag_own_prop(h, key);
                if !matches!(bag_res, OwnPropLookup::Absent) {
                    return bag_res;
                }
                if name == "lastIndex"
                    && let Some(re) = self.heap.regexp(h)
                {
                    return OwnPropLookup::Data {
                        value: Self::number_to_value(re.last_index as f64),
                        writable: true,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::String => {
                if name == "length" {
                    let len = self.heap.str_utf16_len(h).unwrap_or(0);
                    return OwnPropLookup::Data {
                        value: Self::number_to_value(len as f64),
                        writable: false,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::Promise
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::Generator
            | HeapKind::Iterator => self.lookup_builtin_bag_own_prop(h, key),
            HeapKind::Proxy => OwnPropLookup::Proxy(h),
            HeapKind::Symbol | HeapKind::BigInt | HeapKind::Context => OwnPropLookup::Absent,
        }
    }

    /// Walks a prototype chain covering every `HeapKind` (including built-ins,
    /// functions, arrays, typed arrays, and proxies).
    fn get_function_proto_property_keyed(
        &mut self,
        mut proto: Option<Handle>,
        receiver: JsValue,
        name: &str,
        key: Option<PropertyKey>,
    ) -> EcmaResult<JsValue> {
        let key = key.or_else(|| self.shapes.atoms.lookup_key(name));
        let mut guard = 0usize;
        while let Some(h) = proto {
            if guard > 64 {
                break;
            }
            guard += 1;
            if h.kind() == HeapKind::Object
                && let Some(gt_realm) = self.realm_of_global_this(h)
            {
                self.ensure_lazy_global_in_realm(gt_realm, name)?;
            }
            if self.heap.is_host_collection(h)
                && let Some(v) = self.host_collection_get_prop_checked(receiver, h, name, key)?
            {
                return Ok(v);
            }
            match self.own_property_of_handle(h, name, key) {
                OwnPropLookup::Data { value, .. } => return Ok(value),
                OwnPropLookup::Accessor {
                    getter: Some(g), ..
                } => {
                    #[cfg(feature = "jit")]
                    if self.jit_prop_exit_kind == 1 {
                        self.stats.jit_exit_getter_public += 1;
                        self.jit_prop_exit_kind = 0;
                    }
                    return self.call_compiled_direct(g, receiver, &[]);
                }
                OwnPropLookup::Accessor { getter: None, .. } => return Ok(JsValue::undefined()),
                OwnPropLookup::VirtualName => {
                    return match h.kind() {
                        HeapKind::Function => {
                            let fn_name = self
                                .heap
                                .func(h)
                                .and_then(|f| self.protos.get(f.proto_id() as usize))
                                .and_then(|p| p.name.clone())
                                .unwrap_or_default();
                            self.heap.alloc_string(fn_name)
                        }
                        HeapKind::NativeFn => self.heap.alloc_string(""),
                        _ => Ok(JsValue::undefined()),
                    };
                }
                OwnPropLookup::Proxy(ph) => {
                    let key_val =
                        if let Some(pk) = key.or_else(|| self.shapes.atoms.lookup_key(name)) {
                            self.get_or_alloc_atom_str(pk)?
                        } else {
                            self.heap.alloc_string(name)?
                        };
                    return if let Some(kh) = key_val.as_handle() {
                        crate::builtins::proxy_get_with_handle(self, ph, kh, receiver)
                    } else {
                        crate::builtins::proxy_get(self, ph, key_val, receiver)
                    };
                }
                OwnPropLookup::StopAbsent => return Ok(JsValue::undefined()),
                OwnPropLookup::Absent => {
                    proto = self.prototype_of_handle(h)?;
                }
            }
        }
        Ok(JsValue::undefined())
    }

    pub(crate) fn get_proto_property(
        &mut self,
        proto: Option<Handle>,
        receiver: JsValue,
        name: &str,
    ) -> EcmaResult<JsValue> {
        self.get_function_proto_property_keyed(proto, receiver, name, None)
    }

    pub(crate) fn get_proto_property_keyed(
        &mut self,
        proto: Option<Handle>,
        receiver: JsValue,
        name: &str,
        key: Option<PropertyKey>,
    ) -> EcmaResult<JsValue> {
        self.get_function_proto_property_keyed(proto, receiver, name, key)
    }

    /// Finds an own accessor setter on an object handle without walking its prototype.
    fn find_own_accessor_setter(
        &self,
        handle: Handle,
        name: &str,
    ) -> Option<Option<Option<JsValue>>> {
        let o = self.heap.obj(handle)?;
        if let Some(dict) = o.dict() {
            if let Some((_, desc_opt)) = dict.get_str(&self.shapes.atoms, name) {
                if let Some(desc) = desc_opt
                    && let PropertyKind::Accessor { setter, .. } = desc.kind
                {
                    return Some(Some(setter));
                }
                return Some(None);
            }
        } else if let Some(slot) = self.shapes.lookup(o.shape(), name) {
            if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
                let setter = o.accessor(slot).and_then(|p| p.setter);
                return Some(Some(setter));
            }
            return Some(None);
        }
        None
    }

    /// Looks up a single own property on ANY `HeapKind` by [`PropertyKey`] without
    /// walking its prototype chain or converting keys to `&str`.
    pub(crate) fn own_property_of_handle_key(&self, h: Handle, key: PropertyKey) -> OwnPropLookup {
        let str_name = match key {
            PropertyKey::String(a) | PropertyKey::Symbol(a) | PropertyKey::Private(a) => {
                Some(self.shapes.atoms.str(a))
            }
            PropertyKey::Index(_) => None,
        };
        match h.kind() {
            HeapKind::Object => {
                let res = self.lookup_object_own_prop(h, Some(key));
                if !matches!(res, OwnPropLookup::Absent) {
                    return res;
                }
                if let Some(gt_realm) = self.realm_of_global_this(h) {
                    let mut buf = [0u8; 64];
                    let gname = match str_name {
                        Some(s) => s,
                        None => match key {
                            PropertyKey::Index(i) => format_u64_stack(i as u64, &mut buf),
                            _ => return OwnPropLookup::Absent,
                        },
                    };
                    if let Some(&val) = self
                        .realm_state(gt_realm)
                        .and_then(|s| s.globals.get(gname))
                    {
                        let writable = !matches!(gname, "NaN" | "Infinity" | "undefined");
                        return OwnPropLookup::Data {
                            value: val,
                            writable,
                        };
                    }
                }
                OwnPropLookup::Absent
            }
            HeapKind::Array => {
                if str_name == Some("length") {
                    let bag_res = self.lookup_builtin_bag_own_prop(h, Some(key));
                    if !matches!(bag_res, OwnPropLookup::Absent) {
                        return bag_res;
                    }
                    let len = self.array_logical_len(h);
                    return OwnPropLookup::Data {
                        value: Self::number_to_value(len as f64),
                        writable: true,
                    };
                }
                if let Some(name) = str_name
                    && let Some(m) = self.get_regexp_match(h)
                    && let Some(val) = ArrayPropBag::regexp_prop(m.index, m.input, m.groups, name)
                {
                    let bag_res = self.lookup_builtin_bag_own_prop(h, Some(key));
                    if !matches!(bag_res, OwnPropLookup::Absent) {
                        return bag_res;
                    }
                    return OwnPropLookup::Data {
                        value: val,
                        writable: true,
                    };
                }
                let bag_res = self.lookup_builtin_bag_own_prop(h, Some(key));
                if !matches!(bag_res, OwnPropLookup::Absent) {
                    return bag_res;
                }
                if let PropertyKey::Index(idx) = key
                    && let Some(a) = self.heap.array(h)
                    && let Some(v) = a.get(idx as usize).copied().filter(|v| !v.is_empty())
                {
                    return OwnPropLookup::Data {
                        value: v,
                        writable: true,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::TypedArray => {
                let num_idx = match key {
                    PropertyKey::Index(idx) => Some(idx as f64),
                    PropertyKey::String(a) => {
                        canonical_numeric_index_string(self.shapes.atoms.str(a))
                    }
                    PropertyKey::Symbol(_) | PropertyKey::Private(_) => None,
                };
                if let Some(n) = num_idx {
                    if let Some(idx) = typed_array_valid_index(&self.heap, h, n) {
                        let val = crate::builtins::typed_array_get(&self.heap, h, idx)
                            .unwrap_or_else(JsValue::undefined);
                        return OwnPropLookup::Data {
                            value: val,
                            writable: !typed_array_is_immutable(&self.heap, h),
                        };
                    }
                    return OwnPropLookup::StopAbsent;
                }
                self.lookup_builtin_bag_own_prop(h, Some(key))
            }
            HeapKind::Function => {
                let Some(f) = self.heap.func(h) else {
                    return OwnPropLookup::Absent;
                };
                if let Some(props) = f.props() {
                    let res = self.lookup_object_own_prop(props, Some(key));
                    if !matches!(res, OwnPropLookup::Absent) {
                        return res;
                    }
                }
                if str_name == Some("name") {
                    let deleted = f.props().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_name", &self.shapes)
                            .is_some()
                    });
                    if !deleted {
                        return OwnPropLookup::VirtualName;
                    }
                }
                if str_name == Some("length") {
                    let deleted = f.props().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_length", &self.shapes)
                            .is_some()
                    });
                    if !deleted {
                        let param_count = self
                            .protos
                            .get(f.proto_id() as usize)
                            .map_or(0, |p| p.param_count as i32);
                        return OwnPropLookup::Data {
                            value: JsValue::from_int(param_count),
                            writable: false,
                        };
                    }
                }
                OwnPropLookup::Absent
            }
            HeapKind::NativeFn => {
                let Some(id) = self.heap.native_fn(h) else {
                    return OwnPropLookup::Absent;
                };
                let nid = id.0;
                if let Some(bag) = self.native_props.get(&nid).copied() {
                    let res = self.lookup_object_own_prop(bag, Some(key));
                    if !matches!(res, OwnPropLookup::Absent) {
                        return res;
                    }
                }
                if str_name == Some("name") {
                    let deleted = self.native_props.get(&nid).copied().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_name", &self.shapes)
                            .is_some()
                    });
                    if !deleted
                        && matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::PromiseResolve { .. }
                                    | NativeCallable::PromiseReject { .. }
                                    | NativeCallable::PromiseAllFulfill { .. }
                                    | NativeCallable::PromiseAllReject { .. }
                            )
                        )
                    {
                        return OwnPropLookup::VirtualName;
                    }
                }
                if str_name == Some("length") {
                    let deleted = self.native_props.get(&nid).copied().is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_length", &self.shapes)
                            .is_some()
                    });
                    if !deleted {
                        let len = if matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::PromiseResolve { .. }
                                    | NativeCallable::PromiseReject { .. }
                                    | NativeCallable::PromiseAllFulfill { .. }
                                    | NativeCallable::PromiseAllReject { .. }
                            )
                        ) {
                            1
                        } else {
                            0
                        };
                        return OwnPropLookup::Data {
                            value: JsValue::from_int(len),
                            writable: false,
                        };
                    }
                }
                OwnPropLookup::Absent
            }
            HeapKind::RegExp => {
                let bag_res = self.lookup_builtin_bag_own_prop(h, Some(key));
                if !matches!(bag_res, OwnPropLookup::Absent) {
                    return bag_res;
                }
                if str_name == Some("lastIndex")
                    && let Some(re) = self.heap.regexp(h)
                {
                    return OwnPropLookup::Data {
                        value: Self::number_to_value(re.last_index as f64),
                        writable: true,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::String => {
                if str_name == Some("length") {
                    let len = self.heap.str_utf16_len(h).unwrap_or(0);
                    return OwnPropLookup::Data {
                        value: Self::number_to_value(len as f64),
                        writable: false,
                    };
                }
                OwnPropLookup::Absent
            }
            HeapKind::Promise
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::Generator
            | HeapKind::Iterator => self.lookup_builtin_bag_own_prop(h, Some(key)),
            HeapKind::Proxy => OwnPropLookup::Proxy(h),
            HeapKind::Symbol | HeapKind::BigInt | HeapKind::Context => OwnPropLookup::Absent,
        }
    }

    /// Single prototype-chain walk for `[[Set]]`.
    ///
    /// Replaces the separate `find_accessor_setter`, `find_proto_proxy_for_set`,
    /// and `is_non_writable_for_set` walks with one pass over the prototype chain.
    pub(crate) fn lookup_for_set(&self, start: Handle, key: PropertyKey) -> SetPropLookup {
        let is_virtual_ro_global = matches!(
            key,
            PropertyKey::String(a) if matches!(self.shapes.atoms.str(a), "NaN" | "Infinity" | "undefined")
        ) && self.realm_of_global_this(start).is_some();

        match self.own_property_of_handle_key(start, key) {
            OwnPropLookup::Accessor { setter, .. } => return SetPropLookup::Setter(setter),
            OwnPropLookup::Data { writable: true, .. } => {
                if is_virtual_ro_global
                    && self
                        .heap
                        .get_own_property_key(start, key, &self.shapes)
                        .is_none()
                {
                    return SetPropLookup::ReadOnly;
                }
                return SetPropLookup::OwnDataWritable;
            }
            OwnPropLookup::Data {
                writable: false, ..
            } => return SetPropLookup::ReadOnly,
            OwnPropLookup::VirtualName => return SetPropLookup::ReadOnly,
            OwnPropLookup::StopAbsent | OwnPropLookup::Proxy(_) => return SetPropLookup::Absent,
            OwnPropLookup::Absent => {}
        }

        if is_virtual_ro_global {
            return SetPropLookup::ReadOnly;
        }

        let mut cur = self.direct_proto_of_handle(start);
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > 64 {
                break;
            }
            guard += 1;
            match self.own_property_of_handle_key(h, key) {
                OwnPropLookup::Accessor { setter, .. } => return SetPropLookup::Setter(setter),
                OwnPropLookup::Proxy(ph) => return SetPropLookup::ProtoProxy(ph),
                OwnPropLookup::Data {
                    writable: false, ..
                } => return SetPropLookup::ReadOnly,
                OwnPropLookup::Data { writable: true, .. }
                | OwnPropLookup::VirtualName
                | OwnPropLookup::StopAbsent => return SetPropLookup::Absent,
                OwnPropLookup::Absent => cur = self.direct_proto_of_handle(h),
            }
        }
        SetPropLookup::Absent
    }

    pub(super) fn is_current_frame_strict(&self) -> bool {
        self.frames
            .last()
            .and_then(|f| self.protos.get(f.proto_id as usize))
            .is_some_and(|p| p.is_strict)
    }

    #[inline]
    fn sync_global_this_write(&mut self, handle: Handle, name: &str, val: JsValue) {
        let Some(owner) = self.realm_of_global_this(handle) else {
            return;
        };
        let contains = self
            .realm_state(owner)
            .is_some_and(|s| s.globals.contains_key(name));
        if !contains {
            return;
        }
        if matches!(name, "NaN" | "Infinity" | "undefined")
            && self
                .heap
                .get_own_property(handle, name, &self.shapes)
                .is_none()
        {
            return;
        }
        let writable_data = match self
            .heap
            .get_property_descriptor(handle, name, &self.shapes)
        {
            Some((_, desc)) => matches!(desc.kind, PropertyKind::Data) && desc.attrs.writable,
            None => true,
        };
        if writable_data {
            let epoch = self.alloc_global_epoch();
            if let Some(state) = self.realm_state_mut(owner) {
                state.globals.insert(name.to_owned(), val);
                state.global_epoch = epoch;
            }
        }
    }

    fn create_data_property_on_proxy(
        &mut self,
        proxy_h: Handle,
        key_val: JsValue,
        val: JsValue,
        name: &str,
    ) -> EcmaResult<()> {
        let desc_obj = self.heap.alloc_object(self.cur_realm.object_proto)?;
        let attrs = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        let _ = self
            .heap
            .define_property(desc_obj, "value", val, attrs, &mut self.shapes)?;
        let _ = self.heap.define_property(
            desc_obj,
            "writable",
            JsValue::from_bool(true),
            attrs,
            &mut self.shapes,
        )?;
        let _ = self.heap.define_property(
            desc_obj,
            "enumerable",
            JsValue::from_bool(true),
            attrs,
            &mut self.shapes,
        )?;
        let _ = self.heap.define_property(
            desc_obj,
            "configurable",
            JsValue::from_bool(true),
            attrs,
            &mut self.shapes,
        )?;
        let desc_val = JsValue::from_handle(desc_obj);
        let ok = self.with_temp_roots(&[key_val, desc_val], |vm| {
            crate::builtins::proxy_define_property(vm, proxy_h, key_val, desc_val)
        })?;
        if !ok {
            return Err(EcmaError::TypeError(format!(
                "'defineProperty' on proxy: trap returned falsish for property '{}'",
                self.format_property_key(name)
            )));
        }
        Ok(())
    }

    /// Defines an own writable/enumerable/configurable data property (`CreateDataPropertyOrThrow`)
    /// for a computed property key `key`. Never walks the prototype chain or invokes setters.
    pub(crate) fn define_own_index(
        &mut self,
        obj: JsValue,
        key: JsValue,
        val: JsValue,
    ) -> EcmaResult<()> {
        let key = if let Some(kh) = key.as_handle()
            && !matches!(
                kh.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.with_temp_roots(&[obj, val], |vm| vm.to_primitive_hint(key, "string"))?
        } else {
            key
        };
        let Some(handle) = obj.as_handle() else {
            let name = self.to_property_key(key);
            return Err(EcmaError::TypeError(format!(
                "Cannot define property '{}' on primitive",
                self.format_property_key(name)
            )));
        };
        let name = self.to_property_key(key).into_owned();
        match handle.kind() {
            HeapKind::Proxy => self.create_data_property_on_proxy(handle, key, val, &name),
            HeapKind::Object => self.define_own_prop_ic_keyed(obj, &name, None, val, u32::MAX, 0),
            HeapKind::Array => {
                if name == "length" {
                    return self.set_array_length(handle, val);
                }
                if let Some(idx) = parse_array_index(&name) {
                    let idx_usize = idx as usize;
                    if self.array_props_len > 0
                        && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                        && let Some((_, desc)) =
                            self.heap.get_property_descriptor(bag, &name, &self.shapes)
                    {
                        if !desc.attrs.configurable {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot redefine non-configurable property '{name}'"
                            )));
                        }
                        let _ = self.heap.remove_property(bag, &name, &mut self.shapes)?;
                    }
                    let has_own = match self.heap.array(handle) {
                        Some(a) => a.get(idx_usize).is_some_and(|v| !v.is_empty()),
                        _ => return Ok(()),
                    };
                    if !has_own && !self.heap.is_extensible(handle) {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot define property {name}, object is not extensible"
                        )));
                    }
                    self.heap.update_array_elems(handle, |a| {
                        if idx_usize >= a.len() {
                            a.resize(idx_usize + 1, JsValue::empty());
                        }
                        if let Some(slot) = a.get_mut(idx_usize) {
                            *slot = val;
                        }
                    });
                    self.heap.refresh_fast_meta(handle);
                    return Ok(());
                }
                let bag = self.resolve_prop_target(handle)?;
                let desc = crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(true, true, true),
                );
                let _ = self
                    .heap
                    .define_property(bag, &name, val, desc, &mut self.shapes)?;
                if self.heap.is_prototype_cell(handle) || self.heap.is_prototype_cell(bag) {
                    self.on_proto_mutated(handle);
                }
                Ok(())
            }
            _ => {
                let bag = self.resolve_prop_target(handle)?;
                let desc = crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(true, true, true),
                );
                let _ = self
                    .heap
                    .define_property(bag, &name, val, desc, &mut self.shapes)?;
                if self.heap.is_prototype_cell(handle) || self.heap.is_prototype_cell(bag) {
                    self.on_proto_mutated(handle);
                }
                Ok(())
            }
        }
    }

    /// Defines an own writable/enumerable/configurable data property (`CreateDataPropertyOrThrow`)
    /// using the inline cache at `(proto_id, ic_idx)`. Never invokes prototype setters.
    /// `key` is the pre-resolved key of `name`.
    pub(crate) fn define_own_prop_ic_keyed(
        &mut self,
        obj: JsValue,
        name: &str,
        key: Option<PropertyKey>,
        val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<()> {
        let Some(handle) = obj.as_handle() else {
            #[cfg(feature = "jit")]
            if self.jit_stats_enabled {
                self.record_ic_miss_reason("non_object");
            }
            return Err(EcmaError::TypeError(format!(
                "Cannot define property '{}' on primitive",
                self.format_property_key(name)
            )));
        };
        match handle.kind() {
            HeapKind::Object => {
                let is_host_coll = self.heap.is_host_collection(handle);
                let (
                    is_dict,
                    shape,
                    obj_proto,
                    has_descriptors,
                    frozen,
                    is_prototype,
                    pre_transition,
                ) = match self.heap.obj(handle) {
                    Some(o) => {
                        let pre = (!is_host_coll
                            && !o.is_dict()
                            && o.shape().is_plain()
                            && o.extensible()
                            && !o.frozen()
                            && !o.is_prototype())
                        .then_some((o.shape(), o.slot_len()));
                        (
                            o.is_dict(),
                            o.shape(),
                            o.proto(),
                            !o.shape().is_plain(),
                            o.frozen(),
                            o.is_prototype(),
                            pre,
                        )
                    }
                    _ => return Ok(()),
                };
                if !is_host_coll
                    && !is_dict
                    && !has_descriptors
                    && !frozen
                    && let Some(slot) = self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.ic_slot(ic_idx as usize))
                        .and_then(|ic| ic.lookup(shape))
                {
                    self.stats.ic_hits += 1;
                    if self.heap.set_object_slot_in_place(handle, slot, val) {
                        if is_prototype {
                            self.on_proto_mutated(handle);
                        }
                        self.sync_global_this_write(handle, name, val);
                        return Ok(());
                    }
                }
                if pre_transition.is_some()
                    && let Some((old_shape, new_shape, slot)) = self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.ic_slot(ic_idx as usize))
                        .and_then(|ic| ic.lookup_transition(shape, obj_proto))
                        .map(|t| (t.old_shape, t.new_shape, t.slot))
                    && self
                        .heap
                        .transition_object_slot(handle, old_shape, new_shape, slot, val, obj_proto)
                {
                    self.stats.ic_hits += 1;
                    self.sync_global_this_write(handle, name, val);
                    return Ok(());
                }
                self.stats.ic_misses += 1;
                #[cfg(feature = "jit")]
                if self.jit_stats_enabled {
                    let reason =
                        self.classify_ic_miss_reason(proto_id, ic_idx, is_dict, false, false);
                    self.record_ic_miss_reason(reason);
                }
                let desc = crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(true, true, true),
                );
                let key = match key {
                    Some(k) => k,
                    None => self.shapes.atoms.key(name),
                };
                let slot =
                    self.heap
                        .define_property_key(handle, key, val, desc, &mut self.shapes)?;
                self.sync_global_this_write(handle, name, val);
                let (new_shape, new_slot_len, cacheable, bump_proto, still_plain) =
                    match self.heap.obj(handle) {
                        Some(o) => {
                            let plain = !is_host_coll
                                && !o.is_dict()
                                && o.shape().is_plain()
                                && o.extensible()
                                && !o.frozen()
                                && !o.is_prototype();
                            (
                                o.shape(),
                                o.slot_len(),
                                !o.is_dict() && o.shape().is_plain() && !o.frozen(),
                                o.is_prototype(),
                                plain,
                            )
                        }
                        _ => (shape, 0, false, false, false),
                    };
                if bump_proto {
                    self.on_proto_mutated(handle);
                }
                let mut marked_young = false;
                let mut ext_delta = 0usize;
                if cacheable
                    && !bump_proto
                    && let Some(proto) = self.protos.get_mut(proto_id as usize)
                    && let Some(ic) = proto.ic_slot_mut(ic_idx as usize)
                {
                    let (mut changed, d1) = ic.record_with_delta(new_shape, slot);
                    ext_delta += d1;
                    if still_plain
                        && name != "__proto__"
                        && let Some((old_shape, old_slot_len)) = pre_transition
                        && new_shape != old_shape
                        && new_slot_len == old_slot_len + 1
                    {
                        // CreateDataPropertyOrThrow never inspects the prototype chain,
                        // so no prototype validity guard is needed for this transition.
                        let (trans_changed, d2) =
                            ic.record_transition_with_delta(crate::ic::TransitionIcEntry {
                                old_shape,
                                new_shape,
                                slot: old_slot_len,
                                proto: obj_proto,
                                cell: None,
                                proto_is_obj_proto_child: false,
                            });
                        ext_delta += d2;
                        if trans_changed {
                            changed = true;
                            marked_young = obj_proto.is_some();
                        }
                    }
                    if changed {
                        proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                    }
                }
                if ext_delta > 0 {
                    self.add_proto_external_bytes(proto_id as usize, ext_delta);
                }
                if marked_young {
                    self.mark_proto_ic_young(proto_id);
                }
                Ok(())
            }
            HeapKind::Proxy => {
                let key_val = self.heap.alloc_string(name)?;
                self.create_data_property_on_proxy(handle, key_val, val, name)
            }
            _ => {
                let bag = self.resolve_prop_target(handle)?;
                let desc = crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(true, true, true),
                );
                let _ = self
                    .heap
                    .define_property(bag, name, val, desc, &mut self.shapes)?;
                if self.heap.is_prototype_cell(handle) || self.heap.is_prototype_cell(bag) {
                    self.on_proto_mutated(handle);
                }
                Ok(())
            }
        }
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
        self.set_prop_ic_keyed(obj, name, None, val, proto_id, ic_idx)
    }

    /// Keyed form of [`Vm::set_prop_ic`]. `key` is the pre-resolved key of `name`.
    pub(crate) fn set_prop_ic_keyed(
        &mut self,
        obj: JsValue,
        name: &str,
        key: Option<PropertyKey>,
        val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<()> {
        let Some(handle) = obj.as_handle() else {
            #[cfg(feature = "jit")]
            if self.jit_stats_enabled {
                self.record_ic_miss_reason("non_object");
            }
            if obj.is_null() || obj.is_undefined() {
                let base = if obj.is_null() { "null" } else { "undefined" };
                return Err(EcmaError::TypeError(format!(
                    "Cannot set properties of {base} (setting '{}')",
                    self.format_property_key(name)
                )));
            }
            if self.is_current_frame_strict() {
                return Err(EcmaError::TypeError(format!(
                    "Cannot set property '{}' on primitive",
                    self.format_property_key(name)
                )));
            }
            return Ok(());
        };
        match handle.kind() {
            HeapKind::Object => {
                if let Some(_ok) = self.host_collection_set_prop_checked(
                    handle,
                    name,
                    val,
                    self.is_current_frame_strict(),
                )? {
                    return Ok(());
                }
                if self.heap.obj(handle).is_some_and(|o| o.has_host_data())
                    && let Some(idx) = parse_array_index(name)
                    && self
                        .heap
                        .host_data::<crate::builtins::ArgumentsData>(handle)
                        .is_some_and(|ad| ad.get(idx as usize).is_some())
                    && let Some(prop_key) = key.or_else(|| self.shapes.atoms.lookup_key(name))
                    && matches!(
                        self.lookup_for_set(handle, prop_key),
                        SetPropLookup::OwnDataWritable
                    )
                    && !self.heap.obj(handle).is_some_and(|o| o.frozen())
                {
                    let _ = self
                        .heap
                        .set_property_key(handle, prop_key, val, &mut self.shapes)?;
                    let _ = self.write_mapped_arg(handle, idx as usize, val);
                    return Ok(());
                }
                let is_host_coll = self.heap.is_host_collection(handle);
                let (
                    is_dict,
                    shape,
                    obj_proto,
                    has_descriptors,
                    frozen,
                    is_prototype,
                    pre_transition,
                ) = match self.heap.obj(handle) {
                    Some(o) => {
                        let pre = (!is_host_coll
                            && !o.is_dict()
                            && o.shape().is_plain()
                            && o.extensible()
                            && !o.frozen()
                            && !o.is_prototype())
                        .then_some((o.shape(), o.slot_len()));
                        (
                            o.is_dict(),
                            o.shape(),
                            o.proto(),
                            !o.shape().is_plain(),
                            o.frozen(),
                            o.is_prototype(),
                            pre,
                        )
                    }
                    _ => return Ok(()),
                };
                if !is_host_coll
                    && !is_dict
                    && !has_descriptors
                    && !frozen
                    && let Some(slot) = self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.ic_slot(ic_idx as usize))
                        .and_then(|ic| ic.lookup(shape))
                {
                    self.stats.ic_hits += 1;
                    if self.heap.set_object_slot_in_place(handle, slot, val) {
                        if is_prototype {
                            self.on_proto_mutated(handle);
                        }
                        self.sync_global_this_write(handle, name, val);
                        return Ok(());
                    }
                }
                if !is_dict
                    && let Some(setter) = self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.ic_slot(ic_idx as usize))
                        .and_then(|ic| ic.lookup_proto_setter(shape, obj_proto))
                        .map(|e| e.setter)
                {
                    self.stats.ic_hits += 1;
                    #[cfg(feature = "jit")]
                    if self.jit_prop_exit_kind == 2 {
                        self.stats.jit_exit_setter_public += 1;
                        self.jit_prop_exit_kind = 0;
                    }
                    #[cfg(feature = "jit")]
                    let prev_reentry = self.set_jit_reentry_caller("set_prop_setter");
                    let res = self.call_value(setter, obj, &[val]);
                    #[cfg(feature = "jit")]
                    self.restore_jit_reentry_caller(prev_reentry);
                    let _ = res?;
                    return Ok(());
                }
                if pre_transition.is_some()
                    && let Some((old_shape, new_shape, slot)) = self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.ic_slot(ic_idx as usize))
                        .and_then(|ic| ic.lookup_transition(shape, obj_proto))
                        .map(|t| (t.old_shape, t.new_shape, t.slot))
                    && self
                        .heap
                        .transition_object_slot(handle, old_shape, new_shape, slot, val, obj_proto)
                {
                    self.stats.ic_hits += 1;
                    self.sync_global_this_write(handle, name, val);
                    return Ok(());
                }
                self.stats.ic_misses += 1;
                #[cfg(feature = "jit")]
                if self.jit_stats_enabled {
                    let reason =
                        self.classify_ic_miss_reason(proto_id, ic_idx, is_dict, false, false);
                    self.record_ic_miss_reason(reason);
                }
                let prop_key = self.shapes.atoms.key(name);
                if let Some(ok) = self.check_proto_typed_array_numeric_set_key(handle, prop_key) {
                    if !ok && self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(
                            "Cannot write to immutable ArrayBuffer".into(),
                        ));
                    }
                    return Ok(());
                }
                match self.lookup_for_set(handle, prop_key) {
                    SetPropLookup::Setter(setter_opt) => {
                        if let Some(setter) = setter_opt {
                            if !is_dict
                                && self
                                    .heap
                                    .get_own_property_key(handle, prop_key, &self.shapes)
                                    .is_none()
                            {
                                self.record_proto_setter_ic(
                                    shape, obj_proto, setter, proto_id, ic_idx,
                                );
                            }
                            #[cfg(feature = "jit")]
                            if self.jit_prop_exit_kind == 2 {
                                self.stats.jit_exit_setter_public += 1;
                                self.jit_prop_exit_kind = 0;
                            }
                            #[cfg(feature = "jit")]
                            let prev_reentry = self.set_jit_reentry_caller("set_prop_setter");
                            let res = self.call_value(setter, obj, &[val]);
                            #[cfg(feature = "jit")]
                            self.restore_jit_reentry_caller(prev_reentry);
                            let _ = res?;
                        } else if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot set property '{}' which has only a getter",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    SetPropLookup::ProtoProxy(proxy_h) => {
                        let key = self.heap.alloc_string(name)?;
                        let ok = if let Some(kh) = key.as_handle() {
                            crate::builtins::proxy_set_with_handle(self, proxy_h, kh, val, obj)?
                        } else {
                            crate::builtins::proxy_set(self, proxy_h, key, val, obj)?
                        };
                        if !ok && self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "'set' on proxy: trap returned falsish for property '{}'",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    SetPropLookup::ReadOnly => {
                        if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot assign to read only property '{}' of object '#<Object>'",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    SetPropLookup::OwnDataWritable | SetPropLookup::Absent => {}
                }
                if self.is_current_frame_strict()
                    && self.heap.obj(handle).is_some_and(|o| !o.extensible())
                    && self
                        .heap
                        .get_own_property(handle, name, &self.shapes)
                        .is_none()
                {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot add property {}, object is not extensible",
                        self.format_property_key(name)
                    )));
                }
                let key = match key {
                    Some(k) => k,
                    None => self.shapes.atoms.key(name),
                };
                if let Some(gt_realm) = self.realm_of_global_this(handle)
                    && self
                        .heap
                        .get_own_property(handle, name, &self.shapes)
                        .is_none()
                    && self.heap.obj(handle).is_some_and(|o| o.extensible())
                {
                    self.ensure_lazy_global_in_realm(gt_realm, name)?;
                    if self
                        .realm_state(gt_realm)
                        .is_some_and(|s| s.globals.contains_key(name))
                    {
                        let desc = crate::property::PropertyDescriptor::data(
                            crate::property::PropertyAttributes::new(true, false, true),
                        );
                        let _ = self.heap.define_property_key(
                            handle,
                            key,
                            val,
                            desc,
                            &mut self.shapes,
                        )?;
                        if self.heap.obj(handle).is_some_and(|o| o.is_prototype()) {
                            self.on_proto_mutated(handle);
                        }
                        self.sync_global_this_write(handle, name, val);
                        return Ok(());
                    }
                }
                let slot = self
                    .heap
                    .set_property_key(handle, key, val, &mut self.shapes)?;
                self.sync_global_this_write(handle, name, val);
                #[cfg(feature = "jit")]
                if !is_host_coll
                    && !frozen
                    && !is_prototype
                    && proto_id != u32::MAX
                    && !self.realm_of_global_this(handle).is_some_and(|r| {
                        self.realm_state(r)
                            .is_some_and(|s| s.globals.contains_key(name))
                    })
                    && let Some((dict_ptr, version, dict_slot)) =
                        self.heap.obj(handle).and_then(|o| {
                            if !o.is_dict() || o.frozen() || o.is_prototype() {
                                return None;
                            }
                            let d = o.dict()?;
                            let idx = d.get_index(key)?;
                            let (_, _, desc) = d.get_entry(idx)?;
                            let writable_data = match desc {
                                Some(pd) => {
                                    matches!(pd.kind, PropertyKind::Data) && pd.attrs.writable
                                }
                                None => true,
                            };
                            writable_data.then_some((
                                (d as *const crate::heap::DictProperties) as usize,
                                d.version,
                                idx as u32,
                            ))
                        })
                    && dict_ptr != 0
                {
                    let entry = crate::ic::DictReadIc {
                        obj_bits: obj.to_bits(),
                        dict_ptr,
                        version,
                        slot: dict_slot,
                    };
                    let (changed, added) = self
                        .protos
                        .get_mut(proto_id as usize)
                        .map_or((false, 0), |p| {
                            p.record_dict_read_ic(u32::from(ic_idx), entry)
                        });
                    if added > 0 {
                        self.add_proto_external_bytes(proto_id as usize, added);
                    }
                    if changed {
                        if let Some(p) = self.protos.get_mut(proto_id as usize) {
                            p.ic_epoch = p.ic_epoch.wrapping_add(1);
                        }
                        self.mark_proto_ic_young(proto_id);
                    }
                }
                let is_synced_global = self.realm_of_global_this(handle).is_some_and(|r| {
                    self.realm_state(r)
                        .is_some_and(|s| s.globals.contains_key(name))
                });
                let (new_shape, new_slot_len, cacheable, bump_proto, still_plain) =
                    match self.heap.obj(handle) {
                        Some(o) => {
                            let plain = !is_host_coll
                                && !o.is_dict()
                                && o.shape().is_plain()
                                && o.extensible()
                                && !o.frozen()
                                && !o.is_prototype();
                            let existing_writable = !is_host_coll
                                && !o.is_dict()
                                && !o.frozen()
                                && !is_synced_global
                                && o.shape() == shape
                                && self
                                    .shapes
                                    .find(o.shape(), key)
                                    .is_some_and(|(_, attrs)| attrs.is_writable_data());
                            (
                                o.shape(),
                                o.slot_len(),
                                (!o.is_dict() && o.shape().is_plain() && !o.frozen())
                                    || existing_writable,
                                o.is_prototype(),
                                plain,
                            )
                        }
                        _ => (shape, 0, false, false, false),
                    };
                if bump_proto {
                    self.on_proto_mutated(handle);
                }
                let is_clean_obj_proto_child = |p: Option<Handle>| -> bool {
                    let (Some(p), Some(op)) = (p, self.cur_realm.object_proto) else {
                        return false;
                    };
                    let Some(o) = self.heap.obj(p) else {
                        return false;
                    };
                    !o.is_dict()
                        && o.proto() == Some(op)
                        && !o.shape().has_accessor()
                        && !o.shape().has_readonly()
                };
                let obj_proto_is_clean_child = is_clean_obj_proto_child(obj_proto);
                let skip_dup_transition = cacheable
                    && !bump_proto
                    && still_plain
                    && name != "__proto__"
                    && self.is_virtual_alloc_proto_clean()
                    && obj_proto_is_clean_child
                    && pre_transition.is_some_and(|(old_shape, old_slot_len)| {
                        new_shape != old_shape
                            && new_slot_len == old_slot_len + 1
                            && self
                                .protos
                                .get(proto_id as usize)
                                .and_then(|p| p.ic_slot(ic_idx as usize))
                                .and_then(|s| s.as_full())
                                .is_some_and(|ic| {
                                    ic.transition_entries()[..ic.transition_count()]
                                        .iter()
                                        .flatten()
                                        .any(|e| {
                                            e.is_cell_valid()
                                                && e.old_shape == old_shape
                                                && e.new_shape == new_shape
                                                && e.slot == old_slot_len
                                                && is_clean_obj_proto_child(e.proto)
                                        })
                                })
                    });
                let tr_cell = if cacheable
                    && !bump_proto
                    && still_plain
                    && name != "__proto__"
                    && !skip_dup_transition
                {
                    self.validity_cell_guard_for(obj_proto)
                } else {
                    None
                };
                let mut marked_young = false;
                let mut ext_delta = 0usize;
                if cacheable
                    && !bump_proto
                    && let Some(proto) = self.protos.get_mut(proto_id as usize)
                    && let Some(ic) = proto.ic_slot_mut(ic_idx as usize)
                {
                    let (mut changed, d1) = ic.record_with_delta(new_shape, slot);
                    ext_delta += d1;
                    if still_plain
                        && name != "__proto__"
                        && !skip_dup_transition
                        && let Some((old_shape, old_slot_len)) = pre_transition
                        && new_shape != old_shape
                        && new_slot_len == old_slot_len + 1
                    {
                        let (trans_changed, d2) =
                            ic.record_transition_with_delta(crate::ic::TransitionIcEntry {
                                old_shape,
                                new_shape,
                                slot: old_slot_len,
                                proto: obj_proto,
                                cell: tr_cell,
                                proto_is_obj_proto_child: obj_proto_is_clean_child,
                            });
                        ext_delta += d2;
                        if trans_changed {
                            changed = true;
                            marked_young = obj_proto.is_some();
                        }
                    }
                    if changed {
                        proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                    }
                }
                if ext_delta > 0 {
                    self.add_proto_external_bytes(proto_id as usize, ext_delta);
                }
                if marked_young {
                    self.mark_proto_ic_young(proto_id);
                }
                Ok(())
            }
            HeapKind::Array => {
                if name == "length" {
                    return self.set_array_length(handle, val);
                }
                if let Some(idx) = parse_array_index(name) {
                    return self.set_array_index(handle, idx as usize, val);
                }
                let is_regexp_match_own = self.get_regexp_match(handle).is_some()
                    && matches!(name, "index" | "input" | "groups");
                if !is_regexp_match_own
                    && let Some(prop_key) = self.shapes.atoms.lookup_key(name)
                    && let SetPropLookup::Setter(setter_opt) = self.lookup_for_set(handle, prop_key)
                {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                    } else if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                let bag = self.resolve_prop_target(handle)?;
                let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                if self.heap.is_prototype_cell(handle) || self.heap.is_prototype_cell(bag) {
                    self.on_proto_mutated(handle);
                }
                Ok(())
            }
            HeapKind::Proxy => {
                let key = self.heap.alloc_string(name)?;
                let ok = if let Some(kh) = key.as_handle() {
                    crate::builtins::proxy_set_with_handle(self, handle, kh, val, obj)?
                } else {
                    crate::builtins::proxy_set(self, handle, key, val, obj)?
                };
                if !ok && self.is_current_frame_strict() {
                    return Err(EcmaError::TypeError(format!(
                        "'set' on proxy: trap returned falsish for property '{}'",
                        self.format_property_key(name)
                    )));
                }
                Ok(())
            }
            HeapKind::TypedArray => {
                if let Some(n) = canonical_numeric_index_string(name) {
                    let ok = self.typed_array_element_set(handle, n, val)?;
                    if !ok && self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(
                            "Cannot write to immutable ArrayBuffer".into(),
                        ));
                    }
                    return Ok(());
                }
                if let Some(prop_key) = self.shapes.atoms.lookup_key(name) {
                    match self.lookup_for_set(handle, prop_key) {
                        SetPropLookup::Setter(setter_opt) => {
                            if let Some(setter) = setter_opt {
                                let _ = self.call_value(setter, obj, &[val])?;
                            } else if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set property '{}' which has only a getter",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::ProtoProxy(proxy_h) => {
                            let key = self.heap.alloc_string(name)?;
                            let ok = if let Some(kh) = key.as_handle() {
                                crate::builtins::proxy_set_with_handle(self, proxy_h, kh, val, obj)?
                            } else {
                                crate::builtins::proxy_set(self, proxy_h, key, val, obj)?
                            };
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "'set' on proxy: trap returned falsish for property '{}'",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::OwnDataWritable
                        | SetPropLookup::ReadOnly
                        | SetPropLookup::Absent => {}
                    }
                }
                let bag = self.ensure_promise_prop_bag(handle)?;
                let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                Ok(())
            }
            HeapKind::RegExp => {
                let mut own_data_bag = None;
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                {
                    if let Some(Some(setter_opt)) = self.find_own_accessor_setter(bag, name) {
                        if let Some(setter) = setter_opt {
                            let _ = self.call_value(setter, obj, &[val])?;
                        } else if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot set property '{}' which has only a getter",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    if let Some((_, desc)) =
                        self.heap.get_property_descriptor(bag, name, &self.shapes)
                    {
                        if !desc.attrs.writable {
                            if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot assign to read only property '{}' of object '#<Object>'",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        own_data_bag = Some(bag);
                    }
                }
                if own_data_bag.is_none()
                    && name != "lastIndex"
                    && let Some(prop_key) = self.shapes.atoms.lookup_key(name)
                    && let Some(proto_h) =
                        self.effective_builtin_proto(handle, self.cur_realm.regexp_proto)
                    && let SetPropLookup::Setter(setter_opt) =
                        self.lookup_for_set(proto_h, prop_key)
                {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                    } else if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                if name == "lastIndex" {
                    let int_idx = val
                        .as_int()
                        .filter(|&n| n >= 0)
                        .map(|n| n as usize)
                        .or_else(|| {
                            val.as_number()
                                .filter(|&f| {
                                    f.is_finite()
                                        && f >= 0.0
                                        && !f.is_sign_negative()
                                        && f.fract() == 0.0
                                        && f <= (u32::MAX as f64)
                                })
                                .map(|f| f as usize)
                        });
                    if let Some(n) = int_idx {
                        if let Some(re) = self.heap.regexp_mut(handle) {
                            re.last_index = n;
                        }
                        if let Some(bag) = own_data_bag {
                            let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                        }
                    } else {
                        let bag = self.ensure_promise_prop_bag(handle)?;
                        if own_data_bag.is_some() {
                            let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                        } else {
                            let desc = crate::property::PropertyDescriptor::data(
                                crate::property::PropertyAttributes::new(true, false, false),
                            );
                            let _ = self.heap.define_property(
                                bag,
                                name,
                                val,
                                desc,
                                &mut self.shapes,
                            )?;
                        }
                    }
                } else {
                    let bag = self.ensure_promise_prop_bag(handle)?;
                    let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                }
                Ok(())
            }
            HeapKind::Function => {
                if name == "prototype" {
                    if let Some(f) = self.heap.func(handle) {
                        let non_writable = f.props().is_some_and(|bag| {
                            self.heap
                                .get_property_descriptor(bag, "prototype", &self.shapes)
                                .is_some_and(|(_, d)| !d.attrs.writable)
                        }) || self
                            .protos
                            .get(f.proto_id() as usize)
                            .is_some_and(|p| p.is_class_ctor);
                        if non_writable {
                            return Ok(());
                        }
                    }
                    if let Some(ph) = val.as_handle() {
                        let props = if let Some(mut f) = self.heap.func_mut(handle) {
                            f.set_prototype(Some(ph));
                            f.set_has_lazy_proto(false);
                            f.props()
                        } else {
                            None
                        };
                        self.heap.write_barrier(handle.index() as usize);
                        self.mark_proto_chain_as_prototype(ph);
                        if let Some(bag) = props
                            && self
                                .heap
                                .get_own_property(bag, "prototype", &self.shapes)
                                .is_some()
                        {
                            let _ =
                                self.heap
                                    .set_property(bag, "prototype", val, &mut self.shapes)?;
                        }
                    } else {
                        let existing_props = if let Some(mut f) = self.heap.func_mut(handle) {
                            f.set_prototype(None);
                            f.set_has_lazy_proto(false);
                            f.props()
                        } else {
                            None
                        };
                        let bag = match existing_props {
                            Some(p) => p,
                            None => {
                                let p = self.heap.alloc_object(self.cur_realm.object_proto)?;
                                if let Some(mut f) = self.heap.func_mut(handle) {
                                    f.set_props(Some(p));
                                }
                                p
                            }
                        };
                        let _ = self
                            .heap
                            .set_property(bag, "prototype", val, &mut self.shapes)?;
                    }
                    self.invalidate_proto(handle);
                    return Ok(());
                }
                let (props, fn_proto, fn_has_null_proto, is_async, is_generator) =
                    match self.heap.func(handle) {
                        Some(f) => (
                            f.props(),
                            f.proto(),
                            f.has_null_proto(),
                            f.is_async(),
                            f.is_generator(),
                        ),
                        _ => return Ok(()),
                    };
                let setter_opt = match props.and_then(|p| self.find_own_accessor_setter(p, name)) {
                    Some(found) => found,
                    None => {
                        let proto = if fn_has_null_proto {
                            None
                        } else {
                            fn_proto
                                .or_else(|| self.fn_default_proto(is_async, is_generator))
                                .or(self.cur_realm.object_proto)
                        };
                        proto
                            .zip(self.shapes.atoms.lookup_key(name))
                            .and_then(|(p, k)| match self.lookup_for_set(p, k) {
                                SetPropLookup::Setter(s) => Some(s),
                                _ => None,
                            })
                    }
                };
                if let Some(setter_opt) = setter_opt {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                    } else if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                let read_only = if let Some(p) = props
                    && let Some((_, desc)) =
                        self.heap.get_property_descriptor(p, name, &self.shapes)
                {
                    !desc.attrs.writable
                } else {
                    match name {
                        "name" => !props.is_some_and(|p| {
                            self.heap
                                .get_own_property(p, "__ecmar_del_name", &self.shapes)
                                .is_some()
                        }),
                        "length" => !props.is_some_and(|p| {
                            self.heap
                                .get_own_property(p, "__ecmar_del_length", &self.shapes)
                                .is_some()
                        }),
                        _ => false,
                    }
                };
                if read_only {
                    if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{}' of object '#<Object>'",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                let props_handle = match props {
                    Some(p) => p,
                    None => {
                        let p = self.heap.alloc_object(self.cur_realm.object_proto)?;
                        if let Some(mut f) = self.heap.func_mut(handle) {
                            f.set_props(Some(p));
                        }
                        if self.heap.is_prototype_cell(handle) {
                            self.heap.mark_as_prototype(p);
                        }
                        p
                    }
                };
                let _ = self
                    .heap
                    .set_property(props_handle, name, val, &mut self.shapes)?;
                if self.heap.is_prototype_cell(handle)
                    || self.heap.is_prototype_cell(props_handle)
                    || self.symbol_has_instance_str.as_deref() == Some(name)
                {
                    self.on_proto_mutated(handle);
                }
                Ok(())
            }
            HeapKind::NativeFn => {
                if let Some(id) = self.heap.native_fn(handle) {
                    let nid = id.0;
                    let bag_opt = self.native_props.get(&nid).copied();
                    if name == "prototype"
                        && matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::HostCtor { .. }
                                    | NativeCallable::BuiltinCtor { .. }
                            )
                        )
                    {
                        let proto_writable = bag_opt
                            .and_then(|b| self.heap.get_property_descriptor(b, name, &self.shapes))
                            .is_some_and(|(_, desc)| desc.attrs.writable);
                        if !proto_writable {
                            if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot assign to read only property '{}' of object '#<Object>'",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        if let Some(ph) = val.as_handle()
                            && let Some(
                                NativeCallable::HostCtor { prototype, .. }
                                | NativeCallable::BuiltinCtor { prototype, .. },
                            ) = self.natives.get_mut(nid as usize)
                        {
                            *prototype = ph;
                            self.mark_native_dirty(nid);
                            self.mark_proto_chain_as_prototype(ph);
                            self.invalidate_proto(handle);
                            return Ok(());
                        }
                    }
                    let native_proto = self.callable_proto(handle);
                    let setter_opt =
                        match bag_opt.and_then(|b| self.find_own_accessor_setter(b, name)) {
                            Some(found) => found,
                            None => native_proto
                                .zip(self.shapes.atoms.lookup_key(name))
                                .and_then(|(p, k)| match self.lookup_for_set(p, k) {
                                    SetPropLookup::Setter(s) => Some(s),
                                    _ => None,
                                }),
                        };
                    if let Some(setter_opt) = setter_opt {
                        if let Some(setter) = setter_opt {
                            let _ = self.call_value(setter, obj, &[val])?;
                        } else if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot set property '{}' which has only a getter",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    let read_only = if let Some(b) = bag_opt
                        && let Some((_, desc)) =
                            self.heap.get_property_descriptor(b, name, &self.shapes)
                    {
                        !desc.attrs.writable
                    } else {
                        match name {
                            "name" => !bag_opt.is_some_and(|p| {
                                self.heap
                                    .get_own_property(p, "__ecmar_del_name", &self.shapes)
                                    .is_some()
                            }),
                            "length" => !bag_opt.is_some_and(|p| {
                                self.heap
                                    .get_own_property(p, "__ecmar_del_length", &self.shapes)
                                    .is_some()
                            }),
                            _ => false,
                        }
                    };
                    if read_only {
                        if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot assign to read only property '{}' of object '#<Object>'",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    let bag = match bag_opt {
                        Some(h) => h,
                        None => {
                            let h = self.heap.alloc_object(self.cur_realm.object_proto)?;
                            self.native_props.insert(nid, h);
                            self.mark_native_prop_dirty(nid);
                            if self.heap.is_prototype_cell(handle) {
                                self.heap.mark_as_prototype(h);
                                self.invalidate_proto(handle);
                            }
                            h
                        }
                    };
                    let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                    #[cfg(feature = "jit")]
                    if name == "call" {
                        self.sync_obj_has_own_prop_bits();
                    }
                    if self.heap.is_prototype_cell(handle)
                        || self.heap.is_prototype_cell(bag)
                        || self.symbol_has_instance_str.as_deref() == Some(name)
                    {
                        self.on_proto_mutated(handle);
                    }
                }
                Ok(())
            }
            HeapKind::Map
            | HeapKind::Set
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::Promise
            | HeapKind::Generator
            | HeapKind::Iterator => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                {
                    if let Some(Some(setter_opt)) = self.find_own_accessor_setter(bag, name) {
                        if let Some(setter) = setter_opt {
                            let _ = self.call_value(setter, obj, &[val])?;
                        } else if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot set property '{}' which has only a getter",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                    if let Some((_, desc)) =
                        self.heap.get_property_descriptor(bag, name, &self.shapes)
                        && !desc.attrs.writable
                    {
                        if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot assign to read only property '{}' of object '#<Object>'",
                                self.format_property_key(name)
                            )));
                        }
                        return Ok(());
                    }
                }
                let bag = self.resolve_prop_target(handle)?;
                let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
                Ok(())
            }
            HeapKind::Symbol | HeapKind::String | HeapKind::BigInt => {
                let proto = match handle.kind() {
                    HeapKind::Symbol => self.cur_realm.symbol_proto,
                    HeapKind::String => self.cur_realm.string_proto,
                    HeapKind::BigInt => {
                        self.ensure_lazy_bigint()?;
                        self.cur_realm.bigint_proto
                    }
                    _ => None,
                };
                if let Some(proto_h) = proto
                    && let Some(prop_key) = self.shapes.atoms.lookup_key(name)
                    && let SetPropLookup::Setter(setter_opt) =
                        self.lookup_for_set(proto_h, prop_key)
                {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                    } else if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                if self.is_current_frame_strict() {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot create property '{}' on primitive",
                        self.format_property_key(name)
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn nullish_read_index_error(&self, obj: JsValue, key: JsValue) -> String {
        let base = if obj.is_null() { "null" } else { "undefined" };
        if let Some(h) = key.as_handle()
            && let Some(sym) = self.heap.symbol(h)
            && let Some(iter_name) = self.symbol_iterator_name()
            && iter_name
                .strip_prefix(SYMBOL_KEY_PREFIX)
                .and_then(|s| s.parse::<u64>().ok())
                == Some(sym.id)
        {
            return if obj.is_null() {
                "object null is not iterable (cannot read property Symbol(Symbol.iterator))"
                    .to_owned()
            } else {
                "undefined is not iterable (cannot read property Symbol(Symbol.iterator))"
                    .to_owned()
            };
        }
        if let Some(s) = self.heap.as_str(key) {
            format!("Cannot read properties of {base} (reading '{s}')")
        } else if let Some(i) = key.as_int() {
            format!("Cannot read properties of {base} (reading '{i}')")
        } else if key.is_number() || key.as_bool().is_some() || key.is_nullish() {
            let name = self.to_property_key(key);
            format!("Cannot read properties of {base} (reading '{name}')")
        } else {
            format!("Cannot read properties of {base}")
        }
    }

    pub(crate) fn get_index(&mut self, obj: JsValue, key: JsValue) -> EcmaResult<JsValue> {
        if obj.is_nullish() {
            return Err(EcmaError::TypeError(
                self.nullish_read_index_error(obj, key),
            ));
        }
        if let Some(handle) = obj.as_handle()
            && handle.kind() == HeapKind::Object
            && let Some(kh) = key.as_handle()
            && kh.kind() == HeapKind::String
            && !self.heap.is_host_collection(handle)
            && let Some(o) = self.heap.obj(handle)
            && !o.is_dict()
            && !o.has_host_data()
            && let Some(atom) = self.heap.string_cached_atom(kh)
            && let Some(slot) = self.shapes.lookup_key(o.shape(), PropertyKey::String(atom))
            && !self.shapes.slot_attrs(o.shape(), slot).is_accessor()
        {
            return Ok(self
                .heap
                .get_object_slot(handle, slot)
                .unwrap_or_else(JsValue::undefined));
        }
        let key = if let Some(kh) = key.as_handle()
            && !matches!(
                kh.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.with_temp_roots(&[obj], |vm| vm.to_primitive_hint(key, "string"))?
        } else {
            key
        };
        let Some(handle) = obj.as_handle() else {
            if obj.is_number() {
                let name = self.to_property_key(key).into_owned();
                return self.get_proto_property(self.cur_realm.number_proto, obj, &name);
            }
            if obj.as_bool().is_some() {
                let name = self.to_property_key(key).into_owned();
                return self.get_proto_property(self.cur_realm.bool_proto, obj, &name);
            }
            return Ok(JsValue::undefined());
        };
        match handle.kind() {
            HeapKind::Array => {
                let entry = if self.array_props_len > 0 {
                    self.array_props.get(&handle).copied()
                } else {
                    None
                };
                if entry.is_none() {
                    if let Some(i) = key.as_int()
                        && i >= 0
                        && let Some(a) = self.heap.array(handle)
                        && let Some(v) = a.get(i as usize).copied().filter(|v| !v.is_empty())
                    {
                        return Ok(v);
                    }
                    if let Some(num) = key.as_number()
                        && num.is_finite()
                        && num >= 0.0
                        && num.fract() == 0.0
                        && num < u32::MAX as f64
                        && let Some(a) = self.heap.array(handle)
                        && let Some(v) = a.get(num as usize).copied().filter(|v| !v.is_empty())
                    {
                        return Ok(v);
                    }
                }
                let name = self.to_property_key(key).into_owned();
                if name == "length" {
                    let len = self.array_logical_len(handle);
                    return Ok(Self::number_to_value(len as f64));
                }
                if let Some(m) = self.get_regexp_match(handle)
                    && let Some(val) = ArrayPropBag::regexp_prop(m.index, m.input, m.groups, &name)
                {
                    return Ok(val);
                }
                if let Some(ArrayPropBag::Obj(bag)) = entry
                    && let Some(val) = self.read_bag_property(bag, &name, obj)?
                {
                    return Ok(val);
                }
                if let Some(idx) = parse_array_index(&name)
                    && let Some(a) = self.heap.array(handle)
                    && let Some(v) = a.get(idx as usize).copied().filter(|v| !v.is_empty())
                {
                    return Ok(v);
                }
                self.get_proto_property(
                    self.effective_builtin_proto(handle, self.cur_realm.array_proto),
                    obj,
                    &name,
                )
            }
            HeapKind::String => {
                if let Some(num) = key.as_number()
                    && num.is_finite()
                    && num >= 0.0
                    && num.fract() == 0.0
                    && num <= usize::MAX as f64
                {
                    let idx = num as usize;
                    match self.heap.string_code_unit_at(handle, idx) {
                        Some(unit) if unit < 128 => {
                            return self.get_or_alloc_ascii_char(unit as u8);
                        }
                        Some(unit) => {
                            return self
                                .heap
                                .alloc_utf16_string(&[unit])
                                .map(JsValue::from_handle);
                        }
                        None => {}
                    }
                }
                let name = self.to_property_key(key).into_owned();
                self.get_prop_ic(obj, &name, u32::MAX, 0)
            }
            HeapKind::Proxy => {
                if let Some(kh) = key.as_handle()
                    && matches!(kh.kind(), HeapKind::String | HeapKind::Symbol)
                {
                    crate::builtins::proxy_get_with_handle(self, handle, kh, obj)
                } else {
                    crate::builtins::proxy_get(self, handle, key, obj)
                }
            }
            HeapKind::TypedArray => {
                if let Some(num) = key.as_number() {
                    let num = if num == 0.0 { 0.0 } else { num };
                    if let Some(idx) = typed_array_valid_index(&self.heap, handle, num) {
                        return Ok(crate::builtins::typed_array_get_mut(
                            &mut self.heap,
                            handle,
                            idx,
                        )
                        .unwrap_or_else(JsValue::undefined));
                    }
                    return Ok(JsValue::undefined());
                }
                let name = self.to_property_key(key).into_owned();
                if let Some(n) = canonical_numeric_index_string(&name) {
                    if let Some(idx) = typed_array_valid_index(&self.heap, handle, n) {
                        return Ok(crate::builtins::typed_array_get_mut(
                            &mut self.heap,
                            handle,
                            idx,
                        )
                        .unwrap_or_else(JsValue::undefined));
                    }
                    return Ok(JsValue::undefined());
                }
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                    && let Some(val) = self.read_bag_property(bag, &name, obj)?
                {
                    return Ok(val);
                }
                if let Some(ta) = self.heap.typed_array(handle) {
                    let ta = *ta;
                    if name == "length" || name == "byteLength" || name == "byteOffset" {
                        let cur_len = typed_array_current_length(&self.heap, ta);
                        let out = if name == "length" {
                            cur_len.unwrap_or(0)
                        } else if name == "byteLength" {
                            cur_len.map_or(0, |l| l * ta.kind.byte_width())
                        } else if cur_len.is_some() {
                            ta.byte_offset
                        } else {
                            0
                        };
                        return Ok(Self::number_to_value(out as f64));
                    }
                    if name == "buffer" {
                        return Ok(JsValue::from_handle(ta.buffer));
                    }
                }
                let ta_proto = match self.heap.typed_array(handle) {
                    Some(ta) => self
                        .cur_realm
                        .typed_array_protos
                        .get(ta.kind as usize)
                        .copied()
                        .flatten()
                        .or(self.cur_realm.typed_array_proto),
                    _ => self.cur_realm.typed_array_proto,
                };
                self.get_proto_property(self.effective_builtin_proto(handle, ta_proto), obj, &name)
            }
            HeapKind::Object => {
                if let Some(coll) = self.heap.host_collection_rc(handle) {
                    if coll.supports_indexed() {
                        let direct_idx = if let Some(i) = key.as_int() {
                            u32::try_from(i).ok()
                        } else if let Some(num) = key.as_number()
                            && num.is_finite()
                            && num >= 0.0
                            && num.fract() == 0.0
                            && num < f64::from(u32::MAX)
                        {
                            Some(num as u32)
                        } else {
                            None
                        };
                        if let Some(idx) = direct_idx
                            && let Some(v) = coll.get_index(self, handle, idx)?
                        {
                            return Ok(v);
                        }
                    }
                    let name = self.copy_primitive_property_key_small(key);
                    let prop_key = self.shapes.atoms.lookup_key(name.as_str());
                    if let Some(val) =
                        self.host_collection_get_prop_checked(obj, handle, name.as_str(), prop_key)?
                    {
                        return Ok(val);
                    }
                }
                let mut buf = [0u8; 64];
                let prop_key = if let Some(kh) = key.as_handle()
                    && kh.kind() == HeapKind::String
                {
                    self.lookup_string_handle_key(kh)
                } else {
                    let name = self.primitive_property_key_cow(key, &mut buf);
                    self.shapes.atoms.lookup_key(&name)
                };
                let (own_slot, proto) = match self.heap.obj(handle) {
                    Some(o) => {
                        let slot = if let Some(dict) = o.dict() {
                            prop_key.and_then(|k| dict.get_index(k).map(|i| i as u32))
                        } else {
                            prop_key.and_then(|k| self.shapes.lookup_key(o.shape(), k))
                        };
                        (slot, o.proto())
                    }
                    _ => (None, None),
                };
                if let Some(slot) = own_slot {
                    if self.heap.obj(handle).is_some_and(|o| o.has_host_data())
                        && let Some(idx) = self.mapped_arg_index_from_key(key)
                        && let Some(live) = self.read_mapped_arg(handle, idx)
                    {
                        return Ok(live);
                    }
                    return self.read_object_slot(handle, slot, obj);
                }
                let name = match prop_key {
                    Some(k) => self.shapes.key_name(k),
                    None => self.primitive_property_key_cow(key, &mut buf),
                };
                if let Some(gt_realm) = self.realm_of_global_this(handle) {
                    if let Some(&gval) = self
                        .realm_state(gt_realm)
                        .and_then(|s| s.globals.get(name.as_ref()))
                    {
                        return Ok(gval);
                    }
                    if Self::lazy_builtin_bit(name.as_ref()) != 0 {
                        let owned_name = name.into_owned();
                        self.ensure_lazy_global_in_realm(gt_realm, &owned_name)?;
                        if let Some(&gval) = self
                            .realm_state(gt_realm)
                            .and_then(|s| s.globals.get(owned_name.as_str()))
                        {
                            return Ok(gval);
                        }
                        if proto.is_none() {
                            return Ok(JsValue::undefined());
                        }
                        return self.get_proto_property(proto, obj, &owned_name);
                    }
                }
                if proto.is_none() {
                    return Ok(JsValue::undefined());
                }
                let mut call_buf = [0u8; 64];
                if name.len() <= call_buf.len() {
                    let len = name.len();
                    call_buf[..len].copy_from_slice(name.as_bytes());
                    if let Ok(st) = std::str::from_utf8(&call_buf[..len]) {
                        return self.get_proto_property_keyed(proto, obj, st, prop_key);
                    }
                }
                let owned = name.into_owned();
                self.get_proto_property_keyed(proto, obj, &owned, prop_key)
            }
            HeapKind::Function | HeapKind::NativeFn => {
                let name = self.to_property_key(key).into_owned();
                self.get_prop_ic(obj, &name, u32::MAX, 0)
            }
            _ => {
                let name = self.to_property_key(key).into_owned();
                self.get_prop_ic(obj, &name, u32::MAX, 0)
            }
        }
    }

    /// Sets property `key` on `obj` with ECMAScript `Throw = true` semantics.
    pub(crate) fn set_index_strict(
        &mut self,
        obj: JsValue,
        key: JsValue,
        val: JsValue,
    ) -> EcmaResult<()> {
        let key = if let Some(kh) = key.as_handle()
            && !matches!(
                kh.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.with_temp_roots(&[obj, val], |vm| vm.to_primitive_hint(key, "string"))?
        } else {
            key
        };
        if let Some(handle) = obj.as_handle()
            && handle.kind() == HeapKind::Object
        {
            if self.heap.is_host_collection(handle) {
                let name = self.copy_primitive_property_key_small(key);
                if let Some(_ok) =
                    self.host_collection_set_prop_checked(handle, name.as_str(), val, true)?
                {
                    return Ok(());
                }
            }
            let prop_key = if let Some(kh) = key.as_handle()
                && kh.kind() == HeapKind::String
            {
                self.intern_string_handle_key(kh)
            } else {
                let mut key_buf = [0u8; 64];
                let owned = self
                    .primitive_property_key_cow(key, &mut key_buf)
                    .into_owned();
                self.shapes.atoms.key(&owned)
            };
            if let Some(ok) = self.check_proto_typed_array_numeric_set_key(handle, prop_key) {
                if !ok {
                    return Err(EcmaError::TypeError(
                        "Cannot write to immutable ArrayBuffer".into(),
                    ));
                }
                return Ok(());
            }
            let (frozen, extensible) = match self.heap.obj(handle) {
                Some(o) => (o.frozen(), o.extensible()),
                _ => (false, true),
            };
            match self.lookup_for_set(handle, prop_key) {
                SetPropLookup::Setter(setter_opt) => {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                        return Ok(());
                    }
                    let name = self.shapes.key_name(prop_key);
                    return Err(EcmaError::TypeError(format!(
                        "Cannot set property '{}' which has only a getter",
                        self.format_property_key(name)
                    )));
                }
                SetPropLookup::ProtoProxy(proxy_h) => {
                    let ok = crate::builtins::proxy_set(self, proxy_h, key, val, obj)?;
                    if !ok {
                        let name = self.shapes.key_name(prop_key);
                        return Err(EcmaError::TypeError(format!(
                            "'set' on proxy: trap returned falsish for property '{}'",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                SetPropLookup::ReadOnly => {
                    let name = self.shapes.key_name(prop_key);
                    return Err(EcmaError::TypeError(format!(
                        "Cannot assign to read only property '{}' of object '#<Object>'",
                        self.format_property_key(name)
                    )));
                }
                SetPropLookup::OwnDataWritable => {
                    if frozen {
                        let name = self.shapes.key_name(prop_key);
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{}' of object '#<Object>'",
                            self.format_property_key(name)
                        )));
                    }
                }
                SetPropLookup::Absent => {
                    if frozen || !extensible {
                        let name = self.shapes.key_name(prop_key);
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{}' of object '#<Object>'",
                            self.format_property_key(name)
                        )));
                    }
                }
            }
            let _ = self
                .heap
                .set_property_key(handle, prop_key, val, &mut self.shapes)?;
            if self.heap.obj(handle).is_some_and(|o| o.has_host_data())
                && let Some(idx) = self.mapped_arg_index_from_prop_key(prop_key)
            {
                let _ = self.write_mapped_arg(handle, idx, val);
            }
            if self.realm_of_global_this(handle).is_some() {
                let name = self.shapes.key_name(prop_key).into_owned();
                self.sync_global_this_write(handle, &name, val);
            }
            if self.heap.obj(handle).is_some_and(|o| o.is_prototype()) {
                self.on_proto_mutated(handle);
            }
            return Ok(());
        }
        if let Some(handle) = obj.as_handle()
            && handle.kind() == HeapKind::Array
            && self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
        {
            if self.heap.obj(bag).is_some_and(|o| o.frozen()) {
                let name = self.to_property_key(key);
                return Err(EcmaError::TypeError(format!(
                    "Cannot assign to read only property '{}' of object '#<Array>'",
                    self.format_property_key(name)
                )));
            }
            let name = self.to_property_key(key).into_owned();
            if let Some((_, desc)) = self.heap.get_property_descriptor(bag, &name, &self.shapes) {
                match desc.kind {
                    PropertyKind::Accessor { setter, .. } => {
                        if let Some(setter) = setter {
                            let _ = self.call_value(setter, obj, &[val])?;
                            return Ok(());
                        }
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    PropertyKind::Data if !desc.attrs.writable => {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{}' of object '#<Array>'",
                            self.format_property_key(name)
                        )));
                    }
                    PropertyKind::Data => {}
                }
            }
            if let Some(prop_key) = self.shapes.atoms.lookup_key(&name)
                && let SetPropLookup::Setter(setter_opt) = self.lookup_for_set(handle, prop_key)
            {
                if let Some(setter) = setter_opt {
                    let _ = self.call_value(setter, obj, &[val])?;
                    return Ok(());
                }
                return Err(EcmaError::TypeError(format!(
                    "Cannot set property '{}' which has only a getter",
                    self.format_property_key(name)
                )));
            }
            let key_val = self.heap.alloc_string(&name)?;
            return self.set_index(obj, key_val, val);
        }
        if let Some(handle) = obj.as_handle()
            && handle.kind() == HeapKind::Array
            && let Some(i) = key.as_int()
            && i >= 0
        {
            let idx = i as usize;
            let is_hole = match self.heap.array(handle) {
                Some(a) => a.get(idx).is_none_or(|v| v.is_empty()),
                _ => false,
            };
            if is_hole {
                let mut buf = [0u8; 64];
                let name = format_u64_stack(idx as u64, &mut buf);
                let proto = self.effective_builtin_proto(handle, self.cur_realm.array_proto);
                if let Some(proto_h) = proto
                    && let Some(prop_key) = self.shapes.atoms.lookup_key(name)
                    && let SetPropLookup::Setter(setter_opt) =
                        self.lookup_for_set(proto_h, prop_key)
                {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                        return Ok(());
                    }
                    return Err(EcmaError::TypeError(format!(
                        "Cannot set property '{}' which has only a getter",
                        self.format_property_key(name)
                    )));
                }
            }
        }
        if let Some(handle) = obj.as_handle()
            && matches!(handle.kind(), HeapKind::Function | HeapKind::NativeFn)
        {
            let name = self.to_property_key(key).into_owned();
            let props = match self.heap.cell(handle) {
                Some(CellRef::Function(f)) => f.props(),
                Some(CellRef::NativeFn(id)) => self.native_props.get(&id.0).copied(),
                _ => None,
            };
            if let Some(p) = props
                && let Some((_, desc)) = self.heap.get_property_descriptor(p, &name, &self.shapes)
            {
                match desc.kind {
                    PropertyKind::Accessor { setter, .. } => {
                        if let Some(setter) = setter {
                            let _ = self.call_value(setter, obj, &[val])?;
                            return Ok(());
                        }
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    PropertyKind::Data if !desc.attrs.writable => {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{}' of object '#<Object>'",
                            self.format_property_key(name)
                        )));
                    }
                    PropertyKind::Data => {}
                }
            } else {
                let read_only = match name.as_str() {
                    "name" => !props.is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_name", &self.shapes)
                            .is_some()
                    }),
                    "length" => !props.is_some_and(|p| {
                        self.heap
                            .get_own_property(p, "__ecmar_del_length", &self.shapes)
                            .is_some()
                    }),
                    _ => false,
                };
                if read_only {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot assign to read only property '{}' of object '#<Object>'",
                        self.format_property_key(name)
                    )));
                }
            }
            let key_val = self.heap.alloc_string(&name)?;
            return self.set_index(obj, key_val, val);
        }
        self.set_index(obj, key, val)
    }
    pub(crate) fn set_index(&mut self, obj: JsValue, key: JsValue, val: JsValue) -> EcmaResult<()> {
        let key = if let Some(kh) = key.as_handle()
            && !matches!(
                kh.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.with_temp_roots(&[obj, val], |vm| vm.to_primitive_hint(key, "string"))?
        } else {
            key
        };
        let Some(handle) = obj.as_handle() else {
            if obj.is_null() || obj.is_undefined() {
                let base = if obj.is_null() { "null" } else { "undefined" };
                let msg = if let Some(s) = self.heap.as_str(key) {
                    format!("Cannot set properties of {base} (setting '{s}')")
                } else if let Some(i) = key.as_int() {
                    format!("Cannot set properties of {base} (setting '{i}')")
                } else if key.is_number() || key.as_bool().is_some() || key.is_nullish() {
                    let name = self.to_property_key(key);
                    format!("Cannot set properties of {base} (setting '{name}')")
                } else {
                    format!("Cannot set properties of {base}")
                };
                return Err(EcmaError::TypeError(msg));
            }
            if self.is_current_frame_strict() {
                return Err(EcmaError::TypeError("Cannot set index on primitive".into()));
            }
            return Ok(());
        };
        match handle.kind() {
            HeapKind::Array => {
                if let Some(i) = key.as_int()
                    && i >= 0
                {
                    let idx = i as usize;
                    if self.effective_builtin_proto(handle, self.cur_realm.array_proto)
                        != self.cur_realm.array_proto
                        && let Some(ok) = self.check_proto_typed_array_numeric_set_key(
                            handle,
                            PropertyKey::Index(idx as u32),
                        )
                    {
                        {
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(
                                    "Cannot write to immutable ArrayBuffer".into(),
                                ));
                            }
                            return Ok(());
                        }
                    }
                    if self.array_props_len > 0 && self.array_props.contains_key(&handle) {
                        return self.set_array_index(handle, idx, val);
                    }
                    if let Some(mut a) = self.heap.array_mut(handle)
                        && let Some(slot) = a.get_mut(idx)
                        && !slot.is_empty()
                    {
                        *slot = val;
                        return Ok(());
                    }
                    return self.set_array_index(handle, idx, val);
                }
                if let Some(num) = key.as_number()
                    && num.is_finite()
                    && num >= 0.0
                    && num.fract() == 0.0
                    && num < u32::MAX as f64
                {
                    let idx = num as usize;
                    if self.effective_builtin_proto(handle, self.cur_realm.array_proto)
                        != self.cur_realm.array_proto
                        && let Some(ok) = self.check_proto_typed_array_numeric_set_key(
                            handle,
                            PropertyKey::Index(idx as u32),
                        )
                    {
                        {
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(
                                    "Cannot write to immutable ArrayBuffer".into(),
                                ));
                            }
                            return Ok(());
                        }
                    }
                    return self.set_array_index(handle, idx, val);
                }
                let name = self.to_property_key(key).into_owned();
                if name == "length" {
                    return self.set_array_length(handle, val);
                }
                if let Some(idx) = parse_array_index(&name) {
                    if self.effective_builtin_proto(handle, self.cur_realm.array_proto)
                        != self.cur_realm.array_proto
                        && let Some(ok) = self.check_proto_typed_array_numeric_set_key(
                            handle,
                            PropertyKey::Index(idx),
                        )
                    {
                        if !ok && self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(
                                "Cannot write to immutable ArrayBuffer".into(),
                            ));
                        }
                        return Ok(());
                    }
                    return self.set_array_index(handle, idx as usize, val);
                }
                let is_regexp_match_own = self.get_regexp_match(handle).is_some()
                    && matches!(name.as_ref(), "index" | "input" | "groups");
                if !is_regexp_match_own
                    && let Some(prop_key) = self.shapes.atoms.lookup_key(&name)
                    && let SetPropLookup::Setter(setter_opt) = self.lookup_for_set(handle, prop_key)
                {
                    if let Some(setter) = setter_opt {
                        let _ = self.call_value(setter, obj, &[val])?;
                    } else if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{}' which has only a getter",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                let bag = self.resolve_prop_target(handle)?;
                if !self.heap.is_extensible(bag)
                    && self
                        .heap
                        .get_own_property(bag, &name, &self.shapes)
                        .is_none()
                {
                    if self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot add property {}, object is not extensible",
                            self.format_property_key(name)
                        )));
                    }
                    return Ok(());
                }
                let _ = self.heap.set_property(bag, &name, val, &mut self.shapes)?;
                Ok(())
            }
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_set(self, handle, key, val, obj)?;
                if !ok && self.is_current_frame_strict() {
                    let name = self.to_property_key(key);
                    return Err(EcmaError::TypeError(format!(
                        "'set' on proxy: trap returned falsish for property '{}'",
                        self.format_property_key(name)
                    )));
                }
                Ok(())
            }
            HeapKind::TypedArray => {
                if let Some(num) = key.as_number() {
                    let num = if num == 0.0 { 0.0 } else { num };
                    let ok = self.typed_array_element_set(handle, num, val)?;
                    if !ok && self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(
                            "Cannot write to immutable ArrayBuffer".into(),
                        ));
                    }
                    return Ok(());
                }
                let name = self.to_property_key(key).into_owned();
                if let Some(n) = canonical_numeric_index_string(&name) {
                    let ok = self.typed_array_element_set(handle, n, val)?;
                    if !ok && self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(
                            "Cannot write to immutable ArrayBuffer".into(),
                        ));
                    }
                    return Ok(());
                }
                if let Some(prop_key) = self.shapes.atoms.lookup_key(&name) {
                    match self.lookup_for_set(handle, prop_key) {
                        SetPropLookup::Setter(setter_opt) => {
                            if let Some(setter) = setter_opt {
                                let _ = self.call_value(setter, obj, &[val])?;
                            } else if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set property '{}' which has only a getter",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::ProtoProxy(proxy_h) => {
                            let ok = crate::builtins::proxy_set(self, proxy_h, key, val, obj)?;
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "'set' on proxy: trap returned falsish for property '{}'",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::OwnDataWritable
                        | SetPropLookup::ReadOnly
                        | SetPropLookup::Absent => {}
                    }
                }
                let bag = self.ensure_promise_prop_bag(handle)?;
                let _ = self.heap.set_property(bag, &name, val, &mut self.shapes)?;
                Ok(())
            }
            HeapKind::Object => {
                if self.heap.is_host_collection(handle) {
                    let name = self.copy_primitive_property_key_small(key);
                    let strict = self.is_current_frame_strict();
                    if let Some(_ok) =
                        self.host_collection_set_prop_checked(handle, name.as_str(), val, strict)?
                    {
                        return Ok(());
                    }
                }
                if let Some(kh) = key.as_handle()
                    && kh.kind() == HeapKind::String
                {
                    let prop_key = self.intern_string_handle_key(kh);
                    let is_global = Some(handle) == self.cur_realm.global_this.as_handle();
                    let (
                        old_shape,
                        old_proto,
                        old_is_dict,
                        _old_frozen,
                        old_extensible,
                        old_is_proto,
                    ) = match self.heap.obj(handle) {
                        Some(o) => (
                            o.shape(),
                            o.proto(),
                            o.is_dict(),
                            o.frozen(),
                            o.extensible(),
                            o.is_prototype(),
                        ),
                        None => (crate::shape::ShapeId::ROOT, None, false, false, true, false),
                    };
                    let is_proto_key = self.shapes.key_name(prop_key) == "__proto__";
                    let skip_setter = !is_proto_key
                        && !is_global
                        && self.is_virtual_alloc_proto_clean()
                        && old_proto == self.cur_realm.object_proto
                        && old_shape.is_plain()
                        && !old_is_dict;
                    if !skip_setter {
                        if let Some(ok) =
                            self.check_proto_typed_array_numeric_set_key(handle, prop_key)
                        {
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(
                                    "Cannot write to immutable ArrayBuffer".into(),
                                ));
                            }
                            return Ok(());
                        }
                        match self.lookup_for_set(handle, prop_key) {
                            SetPropLookup::Setter(setter_opt) => {
                                if let Some(setter) = setter_opt {
                                    let _ = self.call_value(setter, obj, &[val])?;
                                } else if self.is_current_frame_strict() {
                                    let name = self.shapes.key_name(prop_key);
                                    return Err(EcmaError::TypeError(format!(
                                        "Cannot set property '{}' which has only a getter",
                                        self.format_property_key(name)
                                    )));
                                }
                                return Ok(());
                            }
                            SetPropLookup::ProtoProxy(proxy_h) => {
                                let ok = crate::builtins::proxy_set(self, proxy_h, key, val, obj)?;
                                if !ok && self.is_current_frame_strict() {
                                    let name = self.shapes.key_name(prop_key);
                                    return Err(EcmaError::TypeError(format!(
                                        "'set' on proxy: trap returned falsish for property '{}'",
                                        self.format_property_key(name)
                                    )));
                                }
                                return Ok(());
                            }
                            SetPropLookup::ReadOnly => {
                                if self.is_current_frame_strict() {
                                    let name = self.shapes.key_name(prop_key);
                                    return Err(EcmaError::TypeError(format!(
                                        "Cannot assign to read only property '{}' of object '#<Object>'",
                                        self.format_property_key(name)
                                    )));
                                }
                                return Ok(());
                            }
                            SetPropLookup::OwnDataWritable | SetPropLookup::Absent => {}
                        }
                    }
                    if self.is_current_frame_strict()
                        && !old_extensible
                        && self
                            .heap
                            .get_own_property_key(handle, prop_key, &self.shapes)
                            .is_none()
                    {
                        let name = self.shapes.key_name(prop_key);
                        return Err(EcmaError::TypeError(format!(
                            "Cannot add property {}, object is not extensible",
                            self.format_property_key(name)
                        )));
                    }
                    let _ = self
                        .heap
                        .set_property_key(handle, prop_key, val, &mut self.shapes)?;
                    if self.heap.obj(handle).is_some_and(|o| o.has_host_data())
                        && let Some(idx) = self.mapped_arg_index_from_prop_key(prop_key)
                    {
                        let _ = self.write_mapped_arg(handle, idx, val);
                    }
                    if is_global
                        || (self.realms.len() > 1 && self.realm_of_global_this(handle).is_some())
                    {
                        let name = self.shapes.key_name(prop_key).into_owned();
                        self.sync_global_this_write(handle, &name, val);
                    }
                    let (_new_shape, _new_is_dict, new_is_proto) = match self.heap.obj(handle) {
                        Some(o) => (o.shape(), o.is_dict(), o.is_prototype()),
                        None => (crate::shape::ShapeId::ROOT, true, old_is_proto),
                    };
                    if new_is_proto {
                        self.on_proto_mutated(handle);
                    }
                    #[cfg(feature = "jit")]
                    if !is_global
                        && !is_proto_key
                        && !_new_is_dict
                        && !_old_frozen
                        && !new_is_proto
                        && let crate::atom::PropertyKey::String(atom) = prop_key
                    {
                        if _new_shape == old_shape {
                            if let Some(slot_idx) = self.shapes.lookup_key(_new_shape, prop_key) {
                                self.record_mega_prop_own(_new_shape, atom, slot_idx, true);
                            }
                        } else if old_extensible
                            && !old_is_dict
                            && old_proto == self.cur_realm.object_proto
                        {
                            let new_cnt = self.shapes.get(_new_shape).map_or(0, |s| s.slot_count());
                            let old_cnt = self.shapes.get(old_shape).map_or(0, |s| s.slot_count());
                            if new_cnt == old_cnt + 1 {
                                self.record_mega_prop_transition(
                                    old_shape,
                                    atom,
                                    _new_shape,
                                    (new_cnt - 1) as u32,
                                );
                            }
                        }
                    }
                    return Ok(());
                }
                let mut key_buf = [0u8; 64];
                let mut stack_buf = [0u8; 64];
                let owned_name;
                let name: &str = {
                    let cow = self.primitive_property_key_cow(key, &mut key_buf);
                    if cow.len() <= stack_buf.len() {
                        let len = cow.len();
                        stack_buf[..len].copy_from_slice(cow.as_bytes());
                        match std::str::from_utf8(&stack_buf[..len]) {
                            Ok(st) => st,
                            Err(_) => {
                                owned_name = cow.into_owned();
                                &owned_name
                            }
                        }
                    } else {
                        owned_name = cow.into_owned();
                        &owned_name
                    }
                };
                let skip_setter = name != "__proto__"
                    && Some(handle) != self.cur_realm.global_this.as_handle()
                    && self.is_virtual_alloc_proto_clean()
                    && matches!(
                        self.heap.obj(handle),
                        Some(o)
                            if o.proto() == self.cur_realm.object_proto
                                && o.shape().is_plain()
                                && !o.is_dict()
                    );
                if !skip_setter && let Some(prop_key) = self.shapes.atoms.lookup_key(name) {
                    if let Some(ok) = self.check_proto_typed_array_numeric_set_key(handle, prop_key)
                    {
                        if !ok && self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(
                                "Cannot write to immutable ArrayBuffer".into(),
                            ));
                        }
                        return Ok(());
                    }
                    match self.lookup_for_set(handle, prop_key) {
                        SetPropLookup::Setter(setter_opt) => {
                            if let Some(setter) = setter_opt {
                                let _ = self.call_value(setter, obj, &[val])?;
                            } else if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set property '{}' which has only a getter",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::ProtoProxy(proxy_h) => {
                            let ok = crate::builtins::proxy_set(self, proxy_h, key, val, obj)?;
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "'set' on proxy: trap returned falsish for property '{}'",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::ReadOnly => {
                            if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot assign to read only property '{}' of object '#<Object>'",
                                    self.format_property_key(name)
                                )));
                            }
                            return Ok(());
                        }
                        SetPropLookup::OwnDataWritable | SetPropLookup::Absent => {}
                    }
                }
                if self.is_current_frame_strict()
                    && self.heap.obj(handle).is_some_and(|o| !o.extensible())
                    && self
                        .heap
                        .get_own_property(handle, name, &self.shapes)
                        .is_none()
                {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot add property {}, object is not extensible",
                        self.format_property_key(name)
                    )));
                }
                let _ = self
                    .heap
                    .set_property(handle, name, val, &mut self.shapes)?;
                if self.heap.obj(handle).is_some_and(|o| o.has_host_data())
                    && let Some(idx) = parse_array_index(name)
                {
                    let _ = self.write_mapped_arg(handle, idx as usize, val);
                }
                self.sync_global_this_write(handle, name, val);
                if self.heap.obj(handle).is_some_and(|o| o.is_prototype()) {
                    self.on_proto_mutated(handle);
                }
                Ok(())
            }
            HeapKind::Function => {
                let prop = self.to_property_key(key).into_owned();
                self.set_prop_ic(obj, &prop, val, u32::MAX, 0)
            }
            HeapKind::NativeFn => {
                let prop = self.to_property_key(key).into_owned();
                self.set_prop_ic(obj, &prop, val, u32::MAX, 0)
            }
            HeapKind::RegExp
            | HeapKind::Promise
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::Generator
            | HeapKind::Iterator
            | HeapKind::Symbol
            | HeapKind::String
            | HeapKind::BigInt => {
                let name = self.to_property_key(key).into_owned();
                self.set_prop_ic(obj, &name, val, u32::MAX, 0)
            }
            _ => Ok(()),
        }
    }

    pub(crate) fn array_logical_len(&self, handle: Handle) -> usize {
        let dense_len = match self.heap.array(handle) {
            Some(a) => a.len(),
            _ => return 0,
        };
        if self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
            && let Some(val) = self
                .heap
                .get_own_property(bag, SPARSE_LEN_KEY, &self.shapes)
            && let Some(n) = val.as_number().or_else(|| val.as_int().map(f64::from))
            && n.is_finite()
            && n >= 0.0
        {
            return dense_len.max(n as usize);
        }
        dense_len
    }

    /// Returns or allocates the side-table property bag for a `Promise` handle.
    pub(crate) fn ensure_promise_prop_bag(&mut self, handle: Handle) -> EcmaResult<Handle> {
        if let Some(ArrayPropBag::Obj(bag)) = self.array_props.get(&handle).copied() {
            return Ok(bag);
        }
        let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
        self.insert_array_prop_bag(handle, bag);
        Ok(bag)
    }

    pub(crate) fn set_array_sparse_length(
        &mut self,
        handle: Handle,
        new_len: usize,
    ) -> EcmaResult<()> {
        let bag = self.resolve_prop_target(handle)?;
        let len_val = Self::number_to_value(new_len as f64);
        let _ = self
            .heap
            .set_property(bag, SPARSE_LEN_KEY, len_val, &mut self.shapes)?;
        Ok(())
    }

    /// Returns the number of own property entries stored in `bag`, or `0` if unavailable.
    #[inline]
    fn array_bag_prop_count(&self, bag: Handle) -> usize {
        let Some(o) = self.heap.obj(bag) else {
            return 0;
        };
        if let Some(dict) = o.dict() {
            dict.len()
        } else {
            self.shapes.keys(o.shape()).len()
        }
    }

    /// Promotes a sparse `ArrayPropBag`-backed array to a dense `Vec<JsValue>` when
    /// it has no non-default index descriptors, fits the heap budget, and (if
    /// `require_density` is `true`) at least 1/8 of its logical length is present.
    ///
    /// Preserves all non-index properties in `bag` and removes `bag` entirely if empty,
    /// restoring `FAST_META_ARRAY` so JIT dense fast paths re-activate.
    pub(crate) fn try_promote_sparse_array_to_dense(
        &mut self,
        handle: Handle,
        require_density: bool,
    ) -> EcmaResult<bool> {
        let bag = if self.array_props_len > 0 {
            match self.array_props.get(&handle).copied() {
                Some(ArrayPropBag::Obj(b)) => b,
                None => return Ok(false),
            }
        } else {
            return Ok(false);
        };
        let sparse_len = match self
            .heap
            .get_own_property(bag, SPARSE_LEN_KEY, &self.shapes)
            .and_then(|v| v.as_number().or_else(|| v.as_int().map(f64::from)))
            .filter(|n| n.is_finite() && *n >= 0.0)
        {
            Some(n) => n as usize,
            None => return Ok(false),
        };
        let Some(cur_len) = self.heap.array_len(handle) else {
            return Ok(false);
        };
        let logical_len = cur_len.max(sparse_len);

        let mut plain_indices: Vec<(u32, JsValue)> = Vec::new();
        {
            let Some(o) = self.heap.obj(bag) else {
                return Ok(false);
            };
            if o.frozen() || !o.extensible() {
                return Ok(false);
            }
            if let Some(dict) = o.dict() {
                for (k, v, desc_opt) in dict.iter() {
                    if let PropertyKey::Index(i) = k
                        && i < u32::MAX
                    {
                        if let Some(d) = desc_opt
                            && (!matches!(d.kind, PropertyKind::Data)
                                || !d.attrs.writable
                                || !d.attrs.enumerable
                                || !d.attrs.configurable)
                        {
                            return Ok(false);
                        }
                        plain_indices.push((i, v));
                    }
                }
            } else {
                let shape = o.shape();
                let keys = self.shapes.keys(shape);
                for (slot, &k) in keys.iter().enumerate() {
                    if let PropertyKey::Index(i) = k
                        && i < u32::MAX
                    {
                        let attrs = self.shapes.slot_attrs(shape, slot as u32);
                        if !attrs.writable() || !attrs.enumerable() || !attrs.configurable() {
                            return Ok(false);
                        }
                        if let Some(v) = self.heap.get_object_slot(bag, slot as u32) {
                            plain_indices.push((i, v));
                        }
                    }
                }
            }
        }

        if logical_len > cur_len {
            let grow = (logical_len - cur_len).saturating_mul(crate::heap::VALUE_BYTES);
            if self.heap.check_budget(grow).is_err() {
                return Ok(false);
            }
        }

        if require_density {
            let mut present = self
                .heap
                .array(handle)
                .map_or(0usize, |a| a.iter().filter(|v| !v.is_empty()).count());
            if !plain_indices.is_empty() {
                let arr_opt = self.heap.array(handle);
                for &(idx, _) in &plain_indices {
                    let already_dense = arr_opt
                        .as_ref()
                        .and_then(|a| a.get(idx as usize))
                        .is_some_and(|v| !v.is_empty());
                    if !already_dense {
                        present = present.saturating_add(1);
                    }
                }
            }
            if present.saturating_mul(8) < logical_len {
                return Ok(false);
            }
        }

        self.heap.update_array_elems(handle, |a| {
            if a.len() < logical_len {
                a.resize(logical_len, JsValue::empty());
            }
            for &(idx, val) in &plain_indices {
                if let Some(slot) = a.get_mut(idx as usize) {
                    *slot = val;
                }
            }
        });
        for (idx, _) in plain_indices {
            let _ =
                self.heap
                    .remove_property_key(bag, PropertyKey::Index(idx), &mut self.shapes)?;
        }
        let _ = self
            .heap
            .remove_property(bag, SPARSE_LEN_KEY, &mut self.shapes)?;
        if self.array_bag_is_empty(bag) {
            self.remove_array_prop_bag(handle);
        }
        self.heap.refresh_fast_meta(handle);
        Ok(true)
    }

    /// Deletes array-index entries in `bag` with index `>= new_len` in descending order.
    ///
    /// Stops at the highest non-configurable index and returns `Some(idx + 1)` so the
    /// caller preserves all lower indices and clamps `length` to that boundary.
    fn prune_array_sparse_indices(
        &mut self,
        bag: Handle,
        new_len: usize,
    ) -> EcmaResult<Option<usize>> {
        let mut indices: Vec<(usize, bool)> = match self.heap.obj(bag) {
            Some(o) => {
                if let Some(dict) = o.dict() {
                    dict.iter()
                        .filter_map(|(k, _, desc_opt)| match k {
                            PropertyKey::Index(i) if (i as usize) >= new_len && i < u32::MAX => {
                                let configurable = desc_opt.is_none_or(|d| d.attrs.configurable);
                                Some((i as usize, configurable))
                            }
                            _ => None,
                        })
                        .collect()
                } else {
                    self.shapes
                        .keys(o.shape())
                        .iter()
                        .enumerate()
                        .filter_map(|(slot, k)| match *k {
                            PropertyKey::Index(i) if (i as usize) >= new_len && i < u32::MAX => {
                                let configurable = self
                                    .shapes
                                    .slot_attrs(o.shape(), slot as u32)
                                    .configurable();
                                Some((i as usize, configurable))
                            }
                            _ => None,
                        })
                        .collect()
                }
            }
            _ => Vec::new(),
        };
        indices.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        for (idx, configurable) in indices {
            if !configurable {
                return Ok(Some(idx + 1));
            }
            let k = idx.to_string();
            let _ = self.heap.remove_property(bag, &k, &mut self.shapes)?;
        }
        Ok(None)
    }

    fn set_array_length(&mut self, handle: Handle, val: JsValue) -> EcmaResult<()> {
        let num1 = self.to_number_checked(val)?;
        let new_len_u32 = if !num1.is_finite() || num1 == 0.0 {
            0u32
        } else {
            (num1.trunc().rem_euclid(4_294_967_296.0)) as u32
        };
        let num = if val.as_handle().is_some_and(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) {
            self.to_number_checked(val)?
        } else {
            num1
        };
        if !num.is_finite()
            || num < 0.0
            || num.fract() != 0.0
            || num > u32::MAX as f64
            || (num as u32) != new_len_u32
        {
            return Err(EcmaError::RangeError("Invalid array length".into()));
        }
        if self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
        {
            let frozen = self.heap.obj(bag).is_some_and(|o| o.frozen());
            let non_writable_len = self
                .heap
                .get_property_descriptor(bag, "length", &self.shapes)
                .is_some_and(|(_, desc)| {
                    matches!(desc.kind, PropertyKind::Data) && !desc.attrs.writable
                });
            if frozen || non_writable_len {
                if self.is_current_frame_strict() {
                    return Err(EcmaError::TypeError(
                        "Cannot assign to read only property 'length' of object '#<Array>'".into(),
                    ));
                }
                return Ok(());
            }
        }
        let new_len = num as usize;
        let blocked_len = if self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
        {
            self.prune_array_sparse_indices(bag, new_len)?
        } else {
            None
        };
        let effective_len = blocked_len.unwrap_or(new_len);
        let cur_dense_len = self.heap.array_len(handle).unwrap_or(0);
        if effective_len <= MAX_DENSE_ARRAY_LEN || effective_len <= cur_dense_len {
            self.heap.update_array_elems(handle, |a| {
                if effective_len < a.len() {
                    a.truncate(effective_len);
                } else if effective_len > a.len() {
                    a.resize(effective_len, JsValue::empty());
                }
            });
            if self.array_props_len > 0
                && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
            {
                let _ = self
                    .heap
                    .remove_property(bag, SPARSE_LEN_KEY, &mut self.shapes)?;
                if self.array_bag_is_empty(bag) {
                    self.remove_array_prop_bag(handle);
                }
            }
        } else {
            self.heap.update_array_elems(handle, |a| {
                if effective_len < a.len() {
                    a.truncate(effective_len);
                }
            });
            self.set_array_sparse_length(handle, effective_len)?;
        }
        self.heap.refresh_fast_meta(handle);
        if blocked_len.is_some() && self.is_current_frame_strict() {
            return Err(EcmaError::TypeError(
                "Cannot assign to read only property 'length' of object".into(),
            ));
        }
        Ok(())
    }

    fn set_array_index(&mut self, handle: Handle, idx: usize, val: JsValue) -> EcmaResult<()> {
        let mut bag_updated = false;
        if self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
        {
            if self.heap.obj(bag).is_some_and(|o| o.frozen()) {
                if self.is_current_frame_strict() {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot assign to read only property '{idx}' of object '#<Array>'"
                    )));
                }
                return Ok(());
            }
            let idx_str = idx.to_string();
            if let Some((_, desc)) = self
                .heap
                .get_property_descriptor(bag, &idx_str, &self.shapes)
            {
                match desc.kind {
                    PropertyKind::Accessor { setter, .. } => {
                        if let Some(setter) = setter {
                            let _ =
                                self.call_value(setter, JsValue::from_handle(handle), &[val])?;
                        } else if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot set property {idx_str} which has only a getter"
                            )));
                        }
                        return Ok(());
                    }
                    PropertyKind::Data if !desc.attrs.writable => {
                        if self.is_current_frame_strict() {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot assign to read only property '{idx_str}' of object '#<Array>'"
                            )));
                        }
                        return Ok(());
                    }
                    PropertyKind::Data => {
                        let _ = self
                            .heap
                            .set_property(bag, &idx_str, val, &mut self.shapes)?;
                        bag_updated = true;
                    }
                }
            }
        }
        let (cur_len, is_new_or_hole) = match self.heap.array(handle) {
            Some(a) => (a.len(), a.get(idx).is_none_or(|v| v.is_empty())),
            _ => return Ok(()),
        };
        if is_new_or_hole && !bag_updated {
            let mut cur = self.effective_builtin_proto(handle, self.cur_realm.array_proto);
            if cur.is_some() {
                let mut buf = [0u8; 20];
                let idx_str = fmt_usize(idx, &mut buf);
                let mut found = None;
                let mut guard = 0usize;
                while let Some(h) = cur {
                    if guard > 64 {
                        break;
                    }
                    guard += 1;
                    match self.heap.cell(h) {
                        Some(CellRef::Proxy(_)) => {
                            let key = self.heap.alloc_string(idx_str)?;
                            let ok = if let Some(kh) = key.as_handle() {
                                crate::builtins::proxy_set_with_handle(
                                    self,
                                    h,
                                    kh,
                                    val,
                                    JsValue::from_handle(handle),
                                )?
                            } else {
                                crate::builtins::proxy_set(
                                    self,
                                    h,
                                    key,
                                    val,
                                    JsValue::from_handle(handle),
                                )?
                            };
                            if !ok && self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "'set' on proxy: trap returned falsish for property '{idx_str}'"
                                )));
                            }
                            return Ok(());
                        }
                        Some(CellRef::Object(o)) => {
                            if let Some((_, desc)) =
                                self.heap.get_property_descriptor(h, idx_str, &self.shapes)
                            {
                                found = Some(desc);
                                break;
                            }
                            cur = o.proto();
                        }
                        Some(CellRef::Array(_)) => {
                            if self.array_props_len > 0
                                && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                                && let Some((_, desc)) =
                                    self.heap
                                        .get_property_descriptor(bag, idx_str, &self.shapes)
                            {
                                found = Some(desc);
                                break;
                            }
                            cur = self.effective_builtin_proto(h, self.cur_realm.array_proto);
                        }
                        _ => break,
                    }
                }
                if let Some(desc) = found {
                    match desc.kind {
                        PropertyKind::Accessor { setter, .. } => {
                            if let Some(setter) = setter {
                                let _ =
                                    self.call_value(setter, JsValue::from_handle(handle), &[val])?;
                            } else if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set property {idx_str} which has only a getter"
                                )));
                            }
                            return Ok(());
                        }
                        PropertyKind::Data if !desc.attrs.writable => {
                            if self.is_current_frame_strict() {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot assign to read only property '{idx_str}' of object '#<Array>'"
                                )));
                            }
                            return Ok(());
                        }
                        PropertyKind::Data => {}
                    }
                }
            }
        }
        if is_new_or_hole
            && self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
            && self.heap.obj(bag).is_some_and(|o| !o.extensible())
        {
            if self.is_current_frame_strict() {
                return Err(EcmaError::TypeError(format!(
                    "Cannot add property {idx}, object is not extensible"
                )));
            }
            return Ok(());
        }
        let spill_to_sparse = if idx < MAX_DENSE_ARRAY_LEN {
            idx >= cur_len.saturating_add(4096) && idx > cur_len.saturating_mul(2)
        } else {
            idx > cur_len.saturating_add(DENSE_GROW_SLACK)
        };
        if spill_to_sparse {
            let bag = self.resolve_prop_target(handle)?;
            if !bag_updated {
                let name = idx.to_string();
                let _ = self.heap.set_property(bag, &name, val, &mut self.shapes)?;
            }
            let new_len = (idx + 1).max(self.array_logical_len(handle));
            let len_val = Self::number_to_value(new_len as f64);
            let _ = self
                .heap
                .set_property(bag, SPARSE_LEN_KEY, len_val, &mut self.shapes)?;
            let est_present = cur_len.saturating_add(self.array_bag_prop_count(bag));
            if est_present.saturating_mul(8) >= new_len
                && (est_present.saturating_sub(1).saturating_mul(8) < new_len
                    || (est_present & 0x3ff) == 0)
            {
                let _ = self.try_promote_sparse_array_to_dense(handle, true)?;
            }
            return Ok(());
        }
        if idx >= cur_len {
            let grow = (idx + 1 - cur_len).saturating_mul(crate::heap::VALUE_BYTES);
            self.heap.check_budget(grow)?;
        }
        self.heap.update_array_elems(handle, |a| {
            if idx >= a.len() {
                a.resize(idx + 1, JsValue::empty());
            }
            if let Some(slot) = a.get_mut(idx) {
                *slot = val;
            }
        });
        let new_dense_len = cur_len.max(idx + 1);
        if self.array_props_len > 0
            && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
            && let Some(sparse_len) = self
                .heap
                .get_own_property(bag, SPARSE_LEN_KEY, &self.shapes)
                .and_then(|v| v.as_number().or_else(|| v.as_int().map(f64::from)))
                .filter(|n| n.is_finite() && *n >= 0.0)
                .map(|n| n as usize)
        {
            if new_dense_len >= sparse_len {
                let _ = self
                    .heap
                    .remove_property(bag, SPARSE_LEN_KEY, &mut self.shapes)?;
                if self.array_bag_is_empty(bag) {
                    self.remove_array_prop_bag(handle);
                }
            } else if new_dense_len.saturating_add(1).saturating_mul(8) >= sparse_len
                && (cur_len.saturating_add(1).saturating_mul(8) < sparse_len
                    || (new_dense_len & 0x3ff) == 0)
            {
                let _ = self.try_promote_sparse_array_to_dense(handle, true)?;
            }
        }
        self.heap.refresh_fast_meta(handle);
        Ok(())
    }

    pub(crate) fn own_keys(&self, obj: JsValue) -> Vec<String> {
        let Some(handle) = obj.as_handle() else {
            return Vec::new();
        };
        match self.heap.cell(handle) {
            Some(CellRef::Object(o)) => {
                if let Some(dict) = o.dict() {
                    dict.iter()
                        .filter(|(k, _, desc)| {
                            !k.is_symbol()
                                && !k.is_private()
                                && desc.is_none_or(|d| d.attrs.enumerable)
                        })
                        .map(|(k, _, _)| self.shapes.key_name(k).into_owned())
                        .collect()
                } else {
                    self.shapes
                        .keys(o.shape())
                        .iter()
                        .zip(self.shapes.attrs(o.shape()))
                        .filter(|(k, a)| !k.is_symbol() && !k.is_private() && a.enumerable())
                        .map(|(k, _)| self.shapes.key_name(*k).into_owned())
                        .collect()
                }
            }
            Some(CellRef::Array(a)) => {
                let bag = if self.array_props_len > 0 {
                    match self.array_props.get(&handle).copied() {
                        Some(ArrayPropBag::Obj(bag)) => Some(bag),
                        _ => None,
                    }
                } else {
                    None
                };
                let mut keys = Vec::new();
                for (i, v) in a.iter().enumerate() {
                    if v.is_empty() {
                        continue;
                    }
                    let k = i.to_string();
                    if let Some(bag) = bag
                        && let Some((_, d)) =
                            self.heap.get_property_descriptor(bag, &k, &self.shapes)
                        && !d.attrs.enumerable
                    {
                        continue;
                    }
                    keys.push(k);
                }
                if let Some(bag) = bag {
                    for k in self.own_keys(JsValue::from_handle(bag)) {
                        if !k.starts_with(SYMBOL_KEY_PREFIX)
                            && k != "length"
                            && !parse_array_index(&k).is_some_and(|i| {
                                (i as usize) < a.len() && !a[i as usize].is_empty()
                            })
                        {
                            keys.push(k);
                        }
                    }
                }
                keys
            }
            Some(CellRef::Function(f)) => f
                .props()
                .map(|p| self.own_keys(JsValue::from_handle(p)))
                .unwrap_or_default(),
            Some(CellRef::NativeFn(id)) => self
                .native_props
                .get(&id.0)
                .copied()
                .map(|p| self.own_keys(JsValue::from_handle(p)))
                .unwrap_or_default(),
            Some(CellRef::TypedArray(ta)) => {
                let cur_len = typed_array_current_length(&self.heap, *ta).unwrap_or(0);
                let mut keys: Vec<String> = (0..cur_len).map(|i| i.to_string()).collect();
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                {
                    for k in self.own_keys(JsValue::from_handle(bag)) {
                        if !k.starts_with(SYMBOL_KEY_PREFIX)
                            && !parse_array_index(&k).is_some_and(|i| (i as usize) < cur_len)
                        {
                            keys.push(k);
                        }
                    }
                }
                keys
            }
            Some(
                CellRef::Map(_)
                | CellRef::Set(_)
                | CellRef::WeakMap(_)
                | CellRef::WeakSet(_)
                | CellRef::ArrayBuffer(_)
                | CellRef::SharedArrayBuffer(_)
                | CellRef::DataView(_)
                | CellRef::WeakRef(_)
                | CellRef::FinalizationRegistry(_)
                | CellRef::Promise(_)
                | CellRef::RegExp(_)
                | CellRef::Generator(_)
                | CellRef::Iterator(_),
            ) => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
                {
                    self.own_keys(JsValue::from_handle(bag))
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        }
    }

    /// Effectful enumerable own string keys that also consults [`crate::HostCollection`] hooks.
    pub(crate) fn own_keys_checked(&mut self, obj: JsValue) -> EcmaResult<Vec<String>> {
        if let Some(handle) = obj.as_handle()
            && self.heap.is_host_collection(handle)
            && let Some(raw_keys) = self.host_collection_own_keys_checked(handle)?
        {
            let mut out = Vec::with_capacity(raw_keys.len());
            for k in raw_keys {
                if self
                    .host_collection_own_descriptor_checked(handle, &k)?
                    .is_some_and(|(_, d)| d.attrs.enumerable)
                {
                    out.push(k);
                }
            }
            return Ok(out);
        }
        Ok(self.own_keys(obj))
    }

    /// Materializes `length`, `name`, and `prototype` onto a class constructor's property bag
    /// before the first static method/accessor is attached, so `Reflect.ownKeys` and
    /// `Object.getOwnPropertyNames` observe ES2024 creation order (`length`, `name`, `prototype`,
    /// then static elements).
    pub(super) fn ensure_fn_intrinsic_props_order(&mut self, ctor_v: JsValue) -> EcmaResult<()> {
        let Some(ch) = ctor_v.as_handle() else {
            return Ok(());
        };
        if ch.kind() != HeapKind::Function {
            return Ok(());
        }
        let (has_props, proto_id, is_class_ctor) = match self.heap.func(ch) {
            Some(f) => (
                f.props().is_some(),
                f.proto_id(),
                self.protos
                    .get(f.proto_id() as usize)
                    .is_some_and(|p| p.is_class_ctor),
            ),
            None => return Ok(()),
        };
        if has_props || !is_class_ctor {
            return Ok(());
        }
        let (fn_name, arity) = self
            .protos
            .get(proto_id as usize)
            .map_or((String::new(), 0i32), |p| {
                (p.name.clone().unwrap_or_default(), i32::from(p.param_count))
            });
        let root_mark = self.save_roots();
        let proto_obj = self.ensure_fn_prototype(ch)?;
        if let Some(p) = proto_obj {
            self.push_root(JsValue::from_handle(p));
        }
        let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
        self.push_root(JsValue::from_handle(bag));
        let name_val = self.heap.alloc_string(fn_name)?;
        self.push_root(name_val);
        let len_attrs = crate::property::PropertyAttributes::new(false, false, true);
        let proto_attrs = crate::property::PropertyAttributes::new(false, false, false);
        let _ = self.heap.define_property(
            bag,
            "length",
            JsValue::from_int(arity),
            crate::property::PropertyDescriptor::data(len_attrs),
            &mut self.shapes,
        )?;
        let _ = self.heap.define_property(
            bag,
            "name",
            name_val,
            crate::property::PropertyDescriptor::data(len_attrs),
            &mut self.shapes,
        )?;
        if let Some(p) = proto_obj {
            let _ = self.heap.define_property(
                bag,
                "prototype",
                JsValue::from_handle(p),
                crate::property::PropertyDescriptor::data(proto_attrs),
                &mut self.shapes,
            )?;
        }
        if let Some(mut f) = self.heap.func_mut(ch) {
            f.set_props(Some(bag));
        }
        if self.heap.is_prototype_cell(ch) {
            self.heap.mark_as_prototype(bag);
        }
        self.restore_roots(root_mark);
        Ok(())
    }

    /// Collects all own property keys (array indices ascending, then string keys in insertion
    /// order, then symbol keys in insertion order) for an ordinary `Object` handle.
    fn collect_object_own_keys_ordered(&self, handle: Handle) -> Vec<String> {
        let Some(o) = self.heap.obj(handle) else {
            return Vec::new();
        };
        let mut indices: Vec<(u32, String)> = Vec::new();
        let mut strings: Vec<String> = Vec::new();
        let mut symbols: Vec<String> = Vec::new();
        let mut push_key = |k: PropertyKey| match k {
            PropertyKey::Private(_) => {}
            PropertyKey::Symbol(_) => symbols.push(self.shapes.key_name(k).into_owned()),
            PropertyKey::Index(i) => indices.push((i, i.to_string())),
            PropertyKey::String(_) => strings.push(self.shapes.key_name(k).into_owned()),
        };
        if let Some(dict) = o.dict() {
            for (k, _, _) in dict.iter() {
                push_key(k);
            }
        } else {
            for (idx, k) in self.shapes.keys(o.shape()).iter().enumerate() {
                if idx >= o.slot_len() as usize {
                    break;
                }
                push_key(*k);
            }
        }
        indices.sort_by_key(|(i, _)| *i);
        let mut out = Vec::with_capacity(indices.len() + strings.len() + symbols.len());
        out.extend(indices.into_iter().map(|(_, k)| k));
        out.extend(strings);
        out.extend(symbols);
        out
    }

    /// ES262 `[[GetOwnProperty]](src, key)` + enumerable check + `[[Get]](src, key)`.
    ///
    /// Returns `Ok(None)` if `key` is absent or non-enumerable on `src`; otherwise reads
    /// its value via `[[Get]]` and returns `Ok(Some(val))`. Works uniformly for every
    /// object kind (including `Proxy`, `HostCollection`, `Array`, `Function`, `NativeFn`,
    /// `TypedArray`, `String`, and symbol keys).
    pub(crate) fn get_enumerable_own_property(
        &mut self,
        src: JsValue,
        key: &str,
    ) -> EcmaResult<Option<JsValue>> {
        let Some(src_h) = src.as_handle() else {
            return Ok(None);
        };
        if src_h.kind() == HeapKind::Proxy {
            let iter_mark = self.save_roots();
            let key_val = match crate::builtins::object_math::key_string_to_js_value(self, key) {
                Ok(v) => v,
                Err(e) => {
                    self.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            self.push_root(key_val);
            let desc = match crate::builtins::proxy_get_own_descriptor(self, src_h, key_val) {
                Ok(d) => d,
                Err(e) => {
                    self.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            if desc.is_undefined() {
                self.restore_roots(iter_mark);
                return Ok(None);
            }
            self.push_root(desc);
            let en = match self.get_property(desc, "enumerable") {
                Ok(v) => v,
                Err(e) => {
                    self.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            let is_enum = self.is_truthy(en);
            self.restore_roots(iter_mark);
            if !is_enum {
                return Ok(None);
            }
            return self.get_property(src, key).map(Some);
        }
        let Some((_, desc)) =
            crate::builtins::object_math::get_own_descriptor_for(self, src_h, key, 0)?
        else {
            return Ok(None);
        };
        if !desc.attrs.enumerable {
            return Ok(None);
        }
        self.get_property(src, key).map(Some)
    }

    /// Collects own enumerable string/index keys followed by own enumerable symbol keys
    /// (matching `[[OwnPropertyKeys]]` order) for any non-proxy object.
    pub(crate) fn own_enumerable_keys_with_symbols(
        &mut self,
        src_val: JsValue,
        src_h: Handle,
    ) -> EcmaResult<Vec<String>> {
        let mut keys = self.own_keys_checked(src_val)?;
        if let Some(bag) = self.existing_prop_bag(src_h)
            && let Some(o) = self.heap.obj(bag)
        {
            if let Some(dict) = o.dict() {
                for (k, _, desc) in dict.iter() {
                    if k.is_symbol() && desc.is_none_or(|d| d.attrs.enumerable) {
                        keys.push(self.shapes.key_name(k).into_owned());
                    }
                }
            } else {
                for (k, a) in self
                    .shapes
                    .keys(o.shape())
                    .iter()
                    .zip(self.shapes.attrs(o.shape()))
                {
                    if k.is_symbol() && a.enumerable() {
                        keys.push(self.shapes.key_name(*k).into_owned());
                    }
                }
            }
        }
        Ok(keys)
    }

    /// ES2024 `CopyDataProperties(target, source, excludedItems)` for object spread/rest.
    pub(crate) fn copy_data_properties(
        &mut self,
        dst: Handle,
        src: JsValue,
        excluded: &[String],
    ) -> EcmaResult<()> {
        let Some(sh) = src.as_handle() else {
            return Ok(());
        };
        match sh.kind() {
            HeapKind::Proxy => {
                self.with_temp_roots(&[JsValue::from_handle(dst), src], |vm| {
                    for k in crate::builtins::proxy_own_keys(vm, sh)? {
                        if excluded.contains(&k) {
                            continue;
                        }
                        let Some(v) = vm.get_enumerable_own_property(src, &k)? else {
                            continue;
                        };
                        let _ = vm.heap.define_property(
                            dst,
                            &k,
                            v,
                            crate::property::PropertyDescriptor::data_default(),
                            &mut vm.shapes,
                        )?;
                    }
                    EcmaResult::Ok(())
                })?;
            }
            HeapKind::String => {
                let units = self.heap.collect_utf16_units(sh);
                for (i, unit) in units.into_iter().enumerate() {
                    let k = i.to_string();
                    if excluded.contains(&k) {
                        continue;
                    }
                    let v = JsValue::from_handle(self.heap.alloc_utf16_string(&[unit])?);
                    let _ = self.heap.define_property(
                        dst,
                        &k,
                        v,
                        crate::property::PropertyDescriptor::data_default(),
                        &mut self.shapes,
                    )?;
                }
            }
            HeapKind::Object => {
                if self.heap.is_host_collection(sh) {
                    return self.with_temp_roots(&[JsValue::from_handle(dst), src], |vm| {
                        let Some(keys) = vm.host_collection_own_keys_checked(sh)? else {
                            return Ok(());
                        };
                        for k in keys {
                            if excluded.contains(&k) {
                                continue;
                            }
                            let Some(prop_val) = vm.get_enumerable_own_property(src, &k)? else {
                                continue;
                            };
                            let _ = vm.heap.define_property(
                                dst,
                                &k,
                                prop_val,
                                crate::property::PropertyDescriptor::data_default(),
                                &mut vm.shapes,
                            )?;
                        }
                        Ok(())
                    });
                }
                if excluded.is_empty()
                    && dst.kind() == HeapKind::Object
                    && let (Some(src_o), Some(dst_o)) = (self.heap.obj(sh), self.heap.obj(dst))
                    && dst_o.shape() == crate::shape::ShapeId::ROOT
                    && !dst_o.is_dict()
                    && !dst_o.frozen()
                    && dst_o.extensible()
                    && !src_o.is_dict()
                    && src_o.shape().is_plain_public()
                {
                    let src_shape = src_o.shape();
                    let src_slot_len = src_o.slot_len() as usize;
                    let keys = self.shapes.keys(src_shape);
                    let attrs = self.shapes.attrs(src_shape);
                    let can_bulk_copy = keys.len() >= src_slot_len
                        && attrs.len() >= src_slot_len
                        && keys
                            .iter()
                            .zip(attrs.iter())
                            .take(src_slot_len)
                            .all(|(k, a)| {
                                !a.is_accessor()
                                    && a.enumerable()
                                    && match *k {
                                        PropertyKey::String(atom) => !self
                                            .shapes
                                            .atoms
                                            .str(atom)
                                            .as_bytes()
                                            .first()
                                            .is_some_and(u8::is_ascii_digit),
                                        _ => false,
                                    }
                            });
                    if can_bulk_copy {
                        return self
                            .heap
                            .copy_object_slots_with_shape(dst, sh, src_shape, None);
                    }
                }
                let keys = self.collect_object_own_keys_ordered(sh);
                let has_getter = keys.iter().any(|k| {
                    !excluded.contains(k)
                        && self
                            .heap
                            .get_property_descriptor(sh, k, &self.shapes)
                            .is_some_and(|(_, desc)| {
                                desc.attrs.enumerable
                                    && matches!(
                                        desc.kind,
                                        PropertyKind::Accessor {
                                            getter: Some(_),
                                            ..
                                        }
                                    )
                            })
                });
                let root_mark = if has_getter {
                    let m = self.save_roots();
                    self.push_root(JsValue::from_handle(dst));
                    self.push_root(src);
                    Some(m)
                } else {
                    None
                };
                if has_getter {
                    for k in keys {
                        if excluded.contains(&k) {
                            continue;
                        }
                        let prop_val = match self.get_enumerable_own_property(src, &k) {
                            Ok(Some(v)) => v,
                            Ok(None) => continue,
                            Err(e) => {
                                if let Some(m) = root_mark {
                                    self.restore_roots(m);
                                }
                                return Err(e);
                            }
                        };
                        if let Err(e) = self.heap.define_property(
                            dst,
                            &k,
                            prop_val,
                            crate::property::PropertyDescriptor::data_default(),
                            &mut self.shapes,
                        ) {
                            if let Some(m) = root_mark {
                                self.restore_roots(m);
                            }
                            return Err(e);
                        }
                    }
                } else {
                    for k in keys {
                        if excluded.contains(&k) {
                            continue;
                        }
                        let Some((val, desc)) =
                            self.heap.get_property_descriptor(sh, &k, &self.shapes)
                        else {
                            continue;
                        };
                        if !desc.attrs.enumerable {
                            continue;
                        }
                        let prop_val = match desc.kind {
                            PropertyKind::Data => val,
                            PropertyKind::Accessor { getter: None, .. } => JsValue::undefined(),
                            PropertyKind::Accessor {
                                getter: Some(_), ..
                            } => continue,
                        };
                        let _ = self.heap.define_property(
                            dst,
                            &k,
                            prop_val,
                            crate::property::PropertyDescriptor::data_default(),
                            &mut self.shapes,
                        )?;
                    }
                }
                if let Some(m) = root_mark {
                    self.restore_roots(m);
                }
            }
            _ => {
                self.with_temp_roots(&[JsValue::from_handle(dst), src], |vm| {
                    for k in vm.own_enumerable_keys_with_symbols(src, sh)? {
                        if excluded.contains(&k) {
                            continue;
                        }
                        let Some(v) = vm.get_enumerable_own_property(src, &k)? else {
                            continue;
                        };
                        let _ = vm.heap.define_property(
                            dst,
                            &k,
                            v,
                            crate::property::PropertyDescriptor::data_default(),
                            &mut vm.shapes,
                        )?;
                    }
                    Ok::<(), EcmaError>(())
                })?;
            }
        }
        Ok(())
    }

    /// Collects all own non-symbol string keys of an `Object` handle together with
    /// their `[[Enumerable]]` attribute (used by `for_in_keys` for shadowing).
    fn collect_object_own_keys_with_enum(&self, handle: Handle) -> Vec<(String, bool)> {
        let Some(o) = self.heap.obj(handle) else {
            return Vec::new();
        };
        let mut indices: Vec<(u32, bool)> = Vec::new();
        let mut strings: Vec<(String, bool)> = Vec::new();
        if let Some(dict) = o.dict() {
            for (k, _, desc) in dict.iter() {
                let enumerable = desc.is_none_or(|d| d.attrs.enumerable);
                match k {
                    PropertyKey::Index(i) => indices.push((i, enumerable)),
                    PropertyKey::String(_) => {
                        strings.push((self.shapes.key_name(k).into_owned(), enumerable));
                    }
                    PropertyKey::Symbol(_) | PropertyKey::Private(_) => {}
                }
            }
        } else {
            for (k, a) in self
                .shapes
                .keys(o.shape())
                .iter()
                .zip(self.shapes.attrs(o.shape()))
            {
                let enumerable = a.enumerable();
                match *k {
                    PropertyKey::Index(i) => indices.push((i, enumerable)),
                    PropertyKey::String(_) => {
                        strings.push((self.shapes.key_name(*k).into_owned(), enumerable));
                    }
                    PropertyKey::Symbol(_) | PropertyKey::Private(_) => {}
                }
            }
        }
        indices.sort_unstable_by_key(|(i, _)| *i);
        let mut out = Vec::with_capacity(indices.len() + strings.len());
        for (i, enumerable) in indices {
            out.push((i.to_string(), enumerable));
        }
        out.extend(strings);
        out
    }

    /// Returns the immediate prototype handle of a non-proxy object handle for `for..in`.
    #[inline]
    fn direct_proto_handle(&self, handle: Handle) -> Option<Handle> {
        self.direct_proto_of_handle(handle)
    }

    /// Resolves `[[GetPrototypeOf]]` for a `Proxy` handle during `for..in` enumeration.
    pub(super) fn proxy_proto_for_for_in(
        &mut self,
        proxy_h: Handle,
        depth: usize,
    ) -> EcmaResult<Option<Handle>> {
        if depth >= 64 {
            return Ok(None);
        }
        let (target, handler) = match self.heap.proxy(proxy_h) {
            Some(px) if !px.revoked => (px.target, px.handler),
            Some(_) => {
                return Err(EcmaError::TypeError(
                    "Cannot perform operation on a proxy that has been revoked".into(),
                ));
            }
            _ => return Ok(None),
        };
        self.with_temp_roots(&[target, handler], |vm| {
            let trap = vm.get_property(handler, "getPrototypeOf")?;
            if !trap.is_nullish() {
                if !Self::is_callable_value(trap) {
                    return Err(EcmaError::TypeError(
                        "'getPrototypeOf' on proxy: trap is not a function".into(),
                    ));
                }
                vm.push_root(trap);
                let handler_proto = vm.call_value(trap, handler, &[target])?;
                let is_obj_or_null = handler_proto.is_null()
                    || handler_proto.as_handle().is_some_and(|h| {
                        !matches!(
                            h.kind(),
                            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                        )
                    });
                if !is_obj_or_null {
                    return Err(EcmaError::TypeError(
                        "'getPrototypeOf' on proxy: trap returned neither object nor null".into(),
                    ));
                }
                vm.push_root(handler_proto);
                if !crate::builtins::is_extensible_value(vm, target)? {
                    let target_proto = match target.as_handle() {
                        Some(th) if th.kind() == HeapKind::Proxy => {
                            vm.proxy_proto_for_for_in(th, depth + 1)?
                        }
                        Some(th) => vm.direct_proto_handle(th),
                        None => None,
                    };
                    if handler_proto.as_handle() != target_proto {
                        return Err(EcmaError::TypeError(
                            "'getPrototypeOf' on proxy: proxy target is non-extensible but the trap did not return its actual prototype".into(),
                        ));
                    }
                }
                return Ok(handler_proto.as_handle());
            }
            match target.as_handle() {
                Some(th) if th.kind() == HeapKind::Proxy => {
                    vm.proxy_proto_for_for_in(th, depth + 1)
                }
                Some(th) => Ok(vm.direct_proto_handle(th)),
                None => Ok(None),
            }
        })
    }

    /// ES2024 `EnumerateObjectProperties(O)`: collects enumerable string keys along
    /// the prototype chain while tracking all seen own string keys (including
    /// non-enumerable ones) so they shadow inherited enumerable keys.
    pub(crate) fn for_in_keys(&mut self, val: JsValue) -> EcmaResult<Vec<String>> {
        const MAX_PROTO_DEPTH: usize = 64;
        if val.is_null() || val.is_undefined() {
            return Ok(Vec::new());
        }
        let mut visited = crate::fxhash::FxHashSet::default();
        let mut out = Vec::new();
        let mut cur: Option<Handle> = if let Some(handle) = val.as_handle() {
            match handle.kind() {
                HeapKind::String => {
                    let utf16_len = match self.heap.flatten_string_info(handle) {
                        Some((s, true)) => s.len(),
                        Some((s, false)) => s.encode_utf16().count(),
                        None => 0,
                    };
                    for i in 0..utf16_len {
                        let k = i.to_string();
                        if visited.insert(k.clone()) {
                            out.push(k);
                        }
                    }
                    self.cur_realm.string_proto.or(self.cur_realm.object_proto)
                }
                HeapKind::Symbol | HeapKind::BigInt => return Ok(Vec::new()),
                _ => Some(handle),
            }
        } else if val.as_bool().is_some() {
            self.cur_realm.bool_proto.or(self.cur_realm.object_proto)
        } else if val.is_number() {
            self.cur_realm.number_proto.or(self.cur_realm.object_proto)
        } else {
            return Ok(Vec::new());
        };

        for _ in 0..MAX_PROTO_DEPTH {
            let Some(h) = cur else {
                break;
            };
            if h.kind() == HeapKind::Proxy {
                cur = self.with_temp_roots(&[JsValue::from_handle(h)], |vm| {
                    let raw_keys = crate::builtins::proxy_own_keys(vm, h)?;
                    for key in raw_keys {
                        if Self::is_symbol_key(&key) || visited.contains(&key) {
                            continue;
                        }
                        visited.insert(key.clone());
                        out.push(key);
                    }
                    vm.proxy_proto_for_for_in(h, 0)
                })?;
                continue;
            }
            let next = self.direct_proto_handle(h);
            match self.heap.cell(h) {
                Some(CellRef::Object(_)) => {
                    if let Some(keys) = self.host_collection_own_keys_checked(h)? {
                        for k in keys {
                            if visited.contains(&k) {
                                continue;
                            }
                            if let Some((_, desc)) =
                                self.host_collection_own_descriptor_checked(h, &k)?
                            {
                                visited.insert(k.clone());
                                if desc.attrs.enumerable {
                                    out.push(k);
                                }
                            }
                        }
                    } else {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(h) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                }
                Some(CellRef::Array(a)) => {
                    let bag = if self.array_props_len > 0 {
                        match self.array_props.get(&h).copied() {
                            Some(ArrayPropBag::Obj(bag)) => Some(bag),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let mut indices = Vec::new();
                    for (i, v) in a.iter().enumerate() {
                        if v.is_empty() {
                            continue;
                        }
                        let k = i.to_string();
                        let is_enum = bag.is_none_or(|b| {
                            self.heap
                                .get_property_descriptor(b, &k, &self.shapes)
                                .is_none_or(|(_, d)| d.attrs.enumerable)
                        });
                        indices.push((k, is_enum));
                    }
                    for (k, is_enum) in indices {
                        if visited.insert(k.clone()) && is_enum {
                            out.push(k);
                        }
                    }
                    if self.get_regexp_match(h).is_some() {
                        for k in ["index", "input", "groups"] {
                            if visited.insert(k.to_string()) {
                                out.push(k.to_string());
                            }
                        }
                    }
                    if let Some(b) = bag {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(b) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                    visited.insert("length".to_string());
                }
                Some(CellRef::Function(f)) => {
                    if let Some(p) = f.props() {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(p) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                    visited.insert("length".to_string());
                    visited.insert("name".to_string());
                }
                Some(CellRef::NativeFn(id)) => {
                    if let Some(p) = self.native_props.get(&id.0).copied() {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(p) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                    visited.insert("length".to_string());
                    visited.insert("name".to_string());
                }
                Some(CellRef::TypedArray(ta)) => {
                    let len = typed_array_current_length(&self.heap, *ta).unwrap_or(0);
                    for i in 0..len {
                        let k = i.to_string();
                        if visited.insert(k.clone()) {
                            out.push(k);
                        }
                    }
                    if self.array_props_len > 0
                        && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                    {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(bag) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                }
                Some(CellRef::RegExp(_)) => {
                    if self.array_props_len > 0
                        && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                    {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(bag) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                    visited.insert("lastIndex".to_string());
                }
                Some(
                    CellRef::Promise(_)
                    | CellRef::Map(_)
                    | CellRef::Set(_)
                    | CellRef::ArrayBuffer(_)
                    | CellRef::SharedArrayBuffer(_)
                    | CellRef::DataView(_)
                    | CellRef::WeakMap(_)
                    | CellRef::WeakSet(_)
                    | CellRef::WeakRef(_)
                    | CellRef::FinalizationRegistry(_)
                    | CellRef::Generator(_)
                    | CellRef::Iterator(_),
                ) => {
                    if self.array_props_len > 0
                        && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                    {
                        for (k, is_enum) in self.collect_object_own_keys_with_enum(bag) {
                            if visited.insert(k.clone()) && is_enum {
                                out.push(k);
                            }
                        }
                    }
                }
                _ => {}
            }
            cur = next;
        }
        Ok(out)
    }

    /// Unified non-effectful `[[HasProperty]]` walk over every `HeapKind`.
    pub(crate) fn has_property_str_unified(&self, obj: JsValue, key_str: &str) -> bool {
        let Some(handle) = obj.as_handle() else {
            return false;
        };
        let key = self.shapes.atoms.lookup_key(key_str);
        let mut cur = Some(handle);
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > 64 {
                break;
            }
            guard += 1;
            if h.kind() == HeapKind::Object
                && let Some(gt_realm) = self.realm_of_global_this(h)
                && let Some(state) = self.realm_state(gt_realm)
                && (state.globals.contains_key(key_str) || {
                    let bit = Self::lazy_builtin_bit(key_str);
                    bit != 0 && (state.lazy_builtins & bit) == 0
                })
            {
                return true;
            }
            if h.kind() == HeapKind::Function
                && key_str == "prototype"
                && self
                    .heap
                    .func(h)
                    .is_some_and(|f| f.prototype().is_some() || f.has_lazy_proto())
            {
                return true;
            }
            if h.kind() == HeapKind::String
                && let Some(i) = parse_array_index(key_str)
                && (i as usize) < self.heap.str_utf16_len(h).unwrap_or(0)
            {
                return true;
            }
            match self.own_property_of_handle(h, key_str, key) {
                OwnPropLookup::Data { .. }
                | OwnPropLookup::Accessor { .. }
                | OwnPropLookup::VirtualName => return true,
                OwnPropLookup::StopAbsent => return false,
                OwnPropLookup::Proxy(ph) => match self.heap.proxy(ph) {
                    Some(px) if !px.revoked => {
                        cur = px.target.as_handle();
                    }
                    _ => return false,
                },
                OwnPropLookup::Absent => {
                    cur = self.direct_proto_of_handle(h);
                }
            }
        }
        false
    }

    /// Executes `OpCode::In` using the unified own-property and prototype walk,
    /// dispatching `Proxy` `has` traps when a proxy is encountered on the chain.
    pub(crate) fn op_in_unified(&mut self, raw_key: JsValue, obj: JsValue) -> EcmaResult<JsValue> {
        let Some(handle) = obj.as_handle() else {
            let key_s = self.format_value(raw_key);
            let target_s = self.format_value(obj);
            return Err(EcmaError::TypeError(format!(
                "Cannot use 'in' operator to search for '{key_s}' in {target_s}"
            )));
        };
        if matches!(
            handle.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        ) {
            let key_s = self.format_value(raw_key);
            let target_s = self.format_value(obj);
            return Err(EcmaError::TypeError(format!(
                "Cannot use 'in' operator to search for '{key_s}' in {target_s}"
            )));
        }
        let raw_key = if let Some(kh) = raw_key.as_handle()
            && !matches!(
                kh.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.with_temp_roots(&[obj], |vm| vm.to_primitive_hint(raw_key, "string"))?
        } else {
            raw_key
        };
        let raw_key_is_str_handle = raw_key
            .as_handle()
            .filter(|kh| kh.kind() == HeapKind::String);
        let cached_key = raw_key_is_str_handle.map(|kh| self.lookup_string_handle_key(kh));
        if self.heap.is_host_collection(handle) {
            let key_str = match cached_key {
                Some(Some(pk)) => SmallKeyName::from_str(self.shapes.key_name(pk).as_ref()),
                _ => self.copy_primitive_property_key_small(raw_key),
            };
            if let Some(has) = self.host_collection_has_prop_checked(handle, key_str.as_str())? {
                return Ok(JsValue::from_bool(has));
            }
        }
        let mut hc_hit: Option<(Handle, SmallKeyName)> = None;
        let proxy_hit = {
            let mut buf = [0u8; 64];
            let (key, key_str) = match cached_key {
                Some(k) => {
                    let s = match k {
                        Some(pk) => self.shapes.key_name(pk),
                        None => self.primitive_property_key_cow(raw_key, &mut buf),
                    };
                    (k, s)
                }
                None => {
                    let s = self.primitive_property_key_cow(raw_key, &mut buf);
                    let k = self.shapes.atoms.lookup_key(&s);
                    (k, s)
                }
            };
            let mut cur = Some(handle);
            let mut guard = 0usize;
            let mut hit = None;
            while let Some(h) = cur {
                if guard > 64 {
                    break;
                }
                guard += 1;
                if self.heap.is_host_collection(h) {
                    hc_hit = Some((h, SmallKeyName::from_str(key_str.as_ref())));
                    break;
                }
                if h.kind() == HeapKind::Object
                    && let Some(gt_realm) = self.realm_of_global_this(h)
                {
                    if self
                        .realm_state(gt_realm)
                        .is_some_and(|s| s.globals.contains_key(key_str.as_ref()))
                    {
                        return Ok(JsValue::from_bool(true));
                    }
                    if Self::lazy_builtin_bit(key_str.as_ref()) != 0 {
                        let owned_key = key_str.into_owned();
                        self.ensure_lazy_global_in_realm(gt_realm, &owned_key)?;
                        if self
                            .realm_state(gt_realm)
                            .is_some_and(|s| s.globals.contains_key(owned_key.as_str()))
                        {
                            return Ok(JsValue::from_bool(true));
                        }
                        return Ok(JsValue::from_bool(false));
                    }
                }
                if h.kind() == HeapKind::Function
                    && key_str.as_ref() == "prototype"
                    && self
                        .heap
                        .func(h)
                        .is_some_and(|f| f.prototype().is_some() || f.has_lazy_proto())
                {
                    return Ok(JsValue::from_bool(true));
                }
                match self.own_property_of_handle(h, &key_str, key) {
                    OwnPropLookup::Data { .. }
                    | OwnPropLookup::Accessor { .. }
                    | OwnPropLookup::VirtualName => return Ok(JsValue::from_bool(true)),
                    OwnPropLookup::StopAbsent => return Ok(JsValue::from_bool(false)),
                    OwnPropLookup::Proxy(ph) => {
                        let owned = if raw_key.as_handle().is_some_and(|kh| {
                            matches!(kh.kind(), HeapKind::String | HeapKind::Symbol)
                        }) {
                            None
                        } else {
                            Some(key_str.into_owned())
                        };
                        hit = Some((ph, owned));
                        break;
                    }
                    OwnPropLookup::Absent => {
                        cur = self.direct_proto_of_handle(h);
                    }
                }
            }
            hit
        };
        if let Some((hc_h, hc_key)) = hc_hit {
            if let Some(has) = self.host_collection_has_prop_checked(hc_h, hc_key.as_str())? {
                return Ok(JsValue::from_bool(has));
            }
            let has = self.has_property_checked(JsValue::from_handle(hc_h), raw_key)?;
            return Ok(JsValue::from_bool(has));
        }
        if let Some((ph, owned)) = proxy_hit {
            let key_val = match owned {
                Some(k) => self.heap.alloc_string_from_key(&k)?,
                None => raw_key,
            };
            let has = crate::builtins::proxy_has(self, ph, key_val)?;
            return Ok(JsValue::from_bool(has));
        }
        Ok(JsValue::from_bool(false))
    }

    /// Checks whether canonical array index `idx` exists on `handle` or its prototype chain
    /// without allocating a string key.
    #[inline]
    pub(crate) fn has_property_index_unified(&self, handle: Handle, idx: u32) -> bool {
        let key = PropertyKey::Index(idx);
        let mut buf = [0u8; 64];
        let mut idx_str: Option<&str> = None;
        let mut cur = Some(handle);
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > 64 {
                break;
            }
            guard += 1;
            if h.kind() == HeapKind::Object {
                match self.lookup_object_own_prop(h, Some(key)) {
                    OwnPropLookup::Data { .. } | OwnPropLookup::Accessor { .. } => return true,
                    OwnPropLookup::Absent => {
                        cur = self.direct_proto_of_handle(h);
                        continue;
                    }
                    _ => {}
                }
            }
            let name = match idx_str {
                Some(s) => s,
                None => {
                    let s = format_u64_stack(u64::from(idx), &mut buf);
                    idx_str = Some(s);
                    s
                }
            };
            if h.kind() == HeapKind::String
                && (idx as usize) < self.heap.str_utf16_len(h).unwrap_or(0)
            {
                return true;
            }
            match self.own_property_of_handle(h, name, Some(key)) {
                OwnPropLookup::Data { .. }
                | OwnPropLookup::Accessor { .. }
                | OwnPropLookup::VirtualName => return true,
                OwnPropLookup::StopAbsent => return false,
                OwnPropLookup::Proxy(ph) => match self.heap.proxy(ph) {
                    Some(px) if !px.revoked => {
                        cur = px.target.as_handle();
                    }
                    _ => return false,
                },
                OwnPropLookup::Absent => {
                    cur = self.direct_proto_of_handle(h);
                }
            }
        }
        false
    }

    /// Checks whether `key` exists on `obj` or its prototype chain (`in` operator).
    pub(crate) fn has_property(&self, obj: JsValue, key: JsValue) -> bool {
        let mut buf = [0u8; 64];
        let key_str = self.primitive_property_key_cow(key, &mut buf);
        self.has_property_str_unified(obj, &key_str)
    }

    /// Copies a primitive property key into an inline 64-byte stack buffer (zero heap alloc for
    /// short keys), releasing the immutable borrow on `self`.
    #[inline]
    pub(crate) fn copy_primitive_property_key_small(&self, key: JsValue) -> SmallKeyName {
        let mut buf = [0u8; 64];
        let cow = self.primitive_property_key_cow(key, &mut buf);
        SmallKeyName::from_str(cow.as_ref())
    }

    /// Effectful `[[HasProperty]]` check that also consults [`crate::HostCollection`] hooks.
    pub(crate) fn has_property_checked(&mut self, obj: JsValue, key: JsValue) -> EcmaResult<bool> {
        let Some(h) = obj.as_handle() else {
            return Ok(false);
        };
        let name = self.copy_primitive_property_key_small(key);
        let name_str = name.as_str();
        if self.heap.is_host_collection(h)
            && let Some(has) = self.with_temp_roots(&[obj, key], |vm| {
                vm.host_collection_has_prop_checked(h, name_str)
            })?
        {
            return Ok(has);
        }
        let shape_key = self.shapes.atoms.lookup_key(name_str);
        match self.reflect_has_walk(h, name_str, shape_key, 64)? {
            Ok(found) => Ok(found),
            Err(proxy_h) => crate::builtins::proxy_has(self, proxy_h, key),
        }
    }

    /// Returns `true` if `handle` is a host collection that forbids preventing extensions
    /// (Web IDL §3.9.2).
    #[inline]
    pub(crate) fn host_collection_prevents_extensions(&self, handle: Handle) -> bool {
        self.heap
            .host_collection_rc(handle)
            .is_some_and(|c| c.supports_indexed() || c.supports_named())
    }

    /// Collects own string keys of a [`crate::HostCollection`] in Web IDL order:
    /// indexed keys (`0..length`), supported named keys, then ordinary own expando keys.
    pub(crate) fn host_collection_own_keys_checked(
        &mut self,
        handle: Handle,
    ) -> EcmaResult<Option<Vec<String>>> {
        let Some(coll) = self.heap.host_collection_rc(handle) else {
            return Ok(None);
        };
        let mut keys = Vec::new();
        let mut seen = crate::fxhash::FxHashSet::default();
        if coll.supports_indexed() {
            let len = coll.length(self, handle)?;
            keys.reserve(len as usize);
            for i in 0..len {
                let s = i.to_string();
                if seen.insert(s.clone()) {
                    keys.push(s);
                }
            }
        }
        if coll.supports_named() && coll.has_named_properties() {
            for name in coll.supported_names(self, handle)? {
                if !Self::is_symbol_key(&name) && seen.insert(name.clone()) {
                    keys.push(name);
                }
            }
        }
        for k in self.collect_object_own_keys_ordered(handle) {
            if !Self::is_symbol_key(&k) && seen.insert(k.clone()) {
                keys.push(k);
            }
        }
        Ok(Some(keys))
    }

    /// Returns the own property descriptor for `key` on a [`crate::HostCollection`],
    /// implementing Web IDL legacy platform object `[[GetOwnProperty]]`.
    pub(crate) fn host_collection_own_descriptor_checked(
        &mut self,
        handle: Handle,
        key: &str,
    ) -> EcmaResult<Option<(JsValue, PropertyDescriptor)>> {
        if Self::is_symbol_key(key) {
            return Ok(self.heap.get_property_descriptor(handle, key, &self.shapes));
        }
        let Some(coll) = self.heap.host_collection_rc(handle) else {
            return Ok(None);
        };
        if coll.supports_indexed()
            && let Some(idx) = parse_array_index(key)
            && let Some(v) = coll.get_index(self, handle, idx)?
        {
            return Ok(Some((
                v,
                PropertyDescriptor::data(PropertyAttributes::new(
                    coll.indexed_writable(),
                    true,
                    true,
                )),
            )));
        }
        let has_named = coll.supports_named() && coll.has_named_properties();
        let override_builtins = coll.override_builtins();
        if override_builtins
            && has_named
            && let Some(v) = coll.get_named(self, handle, key)?
        {
            return Ok(Some((
                v,
                PropertyDescriptor::data(PropertyAttributes::new(
                    coll.named_writable(),
                    coll.named_enumerable(),
                    true,
                )),
            )));
        }
        if let Some(found) = self.heap.get_property_descriptor(handle, key, &self.shapes) {
            return Ok(Some(found));
        }
        if !override_builtins && has_named {
            let prop_key = self.shapes.atoms.lookup_key(key);
            let on_proto = match self.direct_proto_of_handle(handle) {
                Some(proto) => self.find_proto_chain_property(proto, key, prop_key, 64)?.0 != 0,
                None => false,
            };
            if !on_proto && let Some(v) = coll.get_named(self, handle, key)? {
                return Ok(Some((
                    v,
                    PropertyDescriptor::data(PropertyAttributes::new(
                        coll.named_writable(),
                        coll.named_enumerable(),
                        true,
                    )),
                )));
            }
        }
        Ok(None)
    }

    /// Web IDL legacy platform object `[[Get]]` for a [`crate::HostCollection`].
    ///
    /// When `override_builtins()` is `false`: indexed -> own expando -> prototype ->
    /// named -> `length` -> `undefined`.
    /// When `override_builtins()` is `true`: indexed -> named -> own expando ->
    /// prototype -> `length` -> `undefined`.
    fn host_collection_get_prop_checked(
        &mut self,
        obj: JsValue,
        handle: Handle,
        name: &str,
        key: Option<PropertyKey>,
    ) -> EcmaResult<Option<JsValue>> {
        if Self::is_symbol_key(name) {
            return Ok(None);
        }
        let Some(coll) = self.heap.host_collection_rc(handle) else {
            return Ok(None);
        };
        if coll.supports_indexed()
            && let Some(idx) = parse_array_index(name)
            && let Some(v) = coll.get_index(self, handle, idx)?
        {
            return Ok(Some(v));
        }
        let has_named = coll.supports_named() && coll.has_named_properties();
        let override_builtins = coll.override_builtins();
        if override_builtins && has_named {
            if let Some(v) = coll.get_named(self, handle, name)? {
                return Ok(Some(v));
            }
            if !(name == "length" && coll.supports_indexed()) {
                return self
                    .host_collection_get_prop_after_override_miss(obj, handle, name, key)
                    .map(Some);
            }
        }
        let resolved_key = key.or_else(|| self.shapes.atoms.lookup_key(name));
        if let Some(k) = resolved_key {
            let own_found = self.heap.obj(handle).and_then(|o| {
                if let Some(dict) = o.dict() {
                    dict.get(k).map(|(val, desc_opt)| {
                        let getter = desc_opt.and_then(|d| match d.kind {
                            PropertyKind::Accessor { getter, .. } => Some(getter),
                            PropertyKind::Data => None,
                        });
                        (Some(val), None, getter)
                    })
                } else {
                    self.shapes
                        .lookup_key(o.shape(), k)
                        .map(|slot| (None, Some(slot), None))
                }
            });
            if let Some((val_opt, slot_opt, getter_opt)) = own_found {
                if let Some(getter) = getter_opt {
                    return if let Some(g) = getter {
                        self.call_compiled_direct(g, obj, &[]).map(Some)
                    } else {
                        Ok(Some(JsValue::undefined()))
                    };
                }
                if let Some(val) = val_opt {
                    return Ok(Some(val));
                }
                if let Some(slot) = slot_opt {
                    return self.read_object_slot(handle, slot, obj).map(Some);
                }
            }
        }
        if let Some(proto) = self.direct_proto_of_handle(handle)
            && self.has_property_str_unified(JsValue::from_handle(proto), name)
        {
            return self
                .get_proto_property_keyed(Some(proto), obj, name, key)
                .map(Some);
        }
        if !override_builtins
            && has_named
            && let Some(v) = coll.get_named(self, handle, name)?
        {
            return Ok(Some(v));
        }
        if name == "length" && coll.supports_indexed() {
            let len = coll.length(self, handle)?;
            return Ok(Some(Self::number_to_value(f64::from(len))));
        }
        Ok(Some(JsValue::undefined()))
    }

    /// Continues an `override_builtins` [`crate::HostCollection`] named read after
    /// `get_named` returned `None`: checks own properties, then the prototype chain
    /// with receiver `obj`, and finally falls back to `undefined`.
    pub(crate) fn host_collection_get_prop_after_override_miss(
        &mut self,
        obj: JsValue,
        handle: Handle,
        name: &str,
        key: Option<PropertyKey>,
    ) -> EcmaResult<JsValue> {
        let resolved_key = key.or_else(|| self.shapes.atoms.lookup_key(name));
        if let Some(k) = resolved_key {
            let own_found = self.heap.obj(handle).and_then(|o| {
                if let Some(dict) = o.dict() {
                    dict.get(k).map(|(val, desc_opt)| {
                        let getter = desc_opt.and_then(|d| match d.kind {
                            PropertyKind::Accessor { getter, .. } => Some(getter),
                            PropertyKind::Data => None,
                        });
                        (Some(val), None, getter)
                    })
                } else {
                    self.shapes
                        .lookup_key(o.shape(), k)
                        .map(|slot| (None, Some(slot), None))
                }
            });
            if let Some((val_opt, slot_opt, getter_opt)) = own_found {
                if let Some(getter) = getter_opt {
                    return if let Some(g) = getter {
                        self.call_compiled_direct(g, obj, &[])
                    } else {
                        Ok(JsValue::undefined())
                    };
                }
                if let Some(val) = val_opt {
                    return Ok(val);
                }
                if let Some(slot) = slot_opt {
                    return self.read_object_slot(handle, slot, obj);
                }
            }
        }
        if let Some(proto) = self.direct_proto_of_handle(handle) {
            return self.get_proto_property_keyed(Some(proto), obj, name, key);
        }
        Ok(JsValue::undefined())
    }

    /// Web IDL legacy platform object `[[Set]]` for a [`crate::HostCollection`].
    ///
    /// Returns `Ok(Some(ok))` when handled by the collection, or `Ok(None)` to fall
    /// through to ordinary own expando assignment or prototype accessor setter.
    pub(crate) fn host_collection_set_prop_checked(
        &mut self,
        handle: Handle,
        name: &str,
        val: JsValue,
        strict: bool,
    ) -> EcmaResult<Option<bool>> {
        if Self::is_symbol_key(name) {
            return Ok(None);
        }
        let Some(coll) = self.heap.host_collection_rc(handle) else {
            return Ok(None);
        };
        if coll.supports_indexed()
            && let Some(idx) = parse_array_index(name)
        {
            if !coll.indexed_writable() {
                if strict {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot set indexed property '{name}' on host collection"
                    )));
                }
                return Ok(Some(false));
            }
            match coll.set_index(self, handle, idx, val)? {
                Some(true) => return Ok(Some(true)),
                Some(false) | None => {
                    if strict {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set indexed property '{name}' on host collection"
                        )));
                    }
                    return Ok(Some(false));
                }
            }
        }
        if coll.supports_named() && (coll.named_writable() || coll.has_named_properties()) {
            let override_builtins = coll.override_builtins();
            let has_own = !override_builtins
                && self
                    .heap
                    .get_own_property(handle, name, &self.shapes)
                    .is_some();
            let proto_tag = if !override_builtins && !has_own {
                let prop_key = self.shapes.atoms.lookup_key(name);
                match self.direct_proto_of_handle(handle) {
                    Some(proto) => self.find_proto_chain_property(proto, name, prop_key, 64)?.0,
                    None => 0,
                }
            } else {
                0
            };
            if !override_builtins && !has_own && proto_tag == 2 {
                return Ok(None);
            }
            let should_try_named = override_builtins || !has_own;
            if should_try_named {
                if !coll.named_writable() {
                    if coll.get_named(self, handle, name)?.is_some() {
                        if strict {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot set named property '{name}' on host collection"
                            )));
                        }
                        return Ok(Some(false));
                    }
                } else {
                    match coll.set_named(self, handle, name, val)? {
                        Some(true) => return Ok(Some(true)),
                        Some(false) => {
                            if strict {
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set named property '{name}' on host collection"
                                )));
                            }
                            return Ok(Some(false));
                        }
                        None => {}
                    }
                }
            }
        }
        Ok(None)
    }

    /// Web IDL legacy platform object `[[Delete]]` for a [`crate::HostCollection`].
    ///
    /// Returns `Ok(Some(deleted))` when handled by the collection, or `Ok(None)` to
    /// fall through to ordinary own expando deletion.
    fn host_collection_delete_prop_checked(
        &mut self,
        handle: Handle,
        name: &str,
    ) -> EcmaResult<Option<bool>> {
        if Self::is_symbol_key(name) {
            return Ok(None);
        }
        let Some(coll) = self.heap.host_collection_rc(handle) else {
            return Ok(None);
        };
        if coll.supports_indexed()
            && let Some(idx) = parse_array_index(name)
            && idx < coll.length(self, handle)?
        {
            return Ok(Some(coll.delete_index(self, handle, idx)?.unwrap_or(false)));
        }
        let has_named = coll.supports_named() && coll.has_named_properties();
        let override_builtins = coll.override_builtins();
        if override_builtins && has_named && coll.get_named(self, handle, name)?.is_some() {
            return Ok(Some(
                coll.delete_named(self, handle, name)?.unwrap_or(false),
            ));
        }
        if self
            .heap
            .get_own_property(handle, name, &self.shapes)
            .is_some()
        {
            return Ok(None);
        }
        if !override_builtins && has_named && coll.get_named(self, handle, name)?.is_some() {
            return Ok(Some(
                coll.delete_named(self, handle, name)?.unwrap_or(false),
            ));
        }
        Ok(None)
    }

    /// Web IDL legacy platform object `[[HasProperty]]` for a [`crate::HostCollection`].
    pub(super) fn host_collection_has_prop_checked(
        &mut self,
        handle: Handle,
        name: &str,
    ) -> EcmaResult<Option<bool>> {
        if Self::is_symbol_key(name) {
            return Ok(None);
        }
        let Some(coll) = self.heap.host_collection_rc(handle) else {
            return Ok(None);
        };
        if coll.supports_indexed()
            && let Some(idx) = parse_array_index(name)
            && coll.get_index(self, handle, idx)?.is_some()
        {
            return Ok(Some(true));
        }
        let has_named = coll.supports_named() && coll.has_named_properties();
        let override_builtins = coll.override_builtins();
        if override_builtins && has_named && coll.get_named(self, handle, name)?.is_some() {
            return Ok(Some(true));
        }
        if self
            .heap
            .get_own_property(handle, name, &self.shapes)
            .is_some()
        {
            return Ok(Some(true));
        }
        let prop_key = self.shapes.atoms.lookup_key(name);
        if let Some(proto) = self.direct_proto_of_handle(handle)
            && self.find_proto_chain_property(proto, name, prop_key, 64)?.0 != 0
        {
            return Ok(Some(true));
        }
        if !override_builtins && has_named && coll.get_named(self, handle, name)?.is_some() {
            return Ok(Some(true));
        }
        if name == "length" && coll.supports_indexed() {
            return Ok(Some(true));
        }
        Ok(Some(false))
    }

    /// Walks the prototype chain of `start` using [`Self::own_property_of_handle`] and
    /// [`Self::direct_proto_of_handle`].
    ///
    /// Tag values: `0` = absent/stop/virtual-name, `1` = data `(value, writable)`,
    /// `2` = accessor `(getter, setter)`, `3` = proxy `(handle)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn find_proto_chain_property(
        &mut self,
        start: Handle,
        name: &str,
        shape_key: Option<PropertyKey>,
        max_depth: usize,
    ) -> EcmaResult<(
        u8,
        JsValue,
        bool,
        Option<JsValue>,
        Option<JsValue>,
        Option<Handle>,
    )> {
        let mut cur = Some(start);
        let mut depth = 0usize;
        while let Some(h) = cur {
            if depth > max_depth {
                break;
            }
            depth += 1;
            if self.heap.is_host_collection(h) {
                if let Some((value, desc)) = self.host_collection_own_descriptor_checked(h, name)? {
                    return Ok(match desc.kind {
                        PropertyKind::Data => (1, value, desc.attrs.writable, None, None, None),
                        PropertyKind::Accessor { getter, setter } => {
                            (2, JsValue::undefined(), false, getter, setter, None)
                        }
                    });
                }
                cur = self.direct_proto_of_handle(h);
                continue;
            }
            match self.own_property_of_handle(h, name, shape_key) {
                OwnPropLookup::Proxy(ph) => {
                    return Ok((3, JsValue::undefined(), false, None, None, Some(ph)));
                }
                OwnPropLookup::Data { value, writable } => {
                    return Ok((1, value, writable, None, None, None));
                }
                OwnPropLookup::Accessor { getter, setter } => {
                    return Ok((2, JsValue::undefined(), false, getter, setter, None));
                }
                OwnPropLookup::StopAbsent | OwnPropLookup::VirtualName => {
                    return Ok((0, JsValue::undefined(), false, None, None, None));
                }
                OwnPropLookup::Absent => {
                    cur = self.direct_proto_of_handle(h);
                }
            }
        }
        Ok((0, JsValue::undefined(), false, None, None, None))
    }

    /// Walks the prototype chain for `Reflect.has` using [`Self::own_property_of_handle`]
    /// and [`Self::prototype_of_handle`].
    ///
    /// Returns `Ok(Ok(found))` when resolved, or `Ok(Err(proxy_h))` if a `Proxy` is reached.
    pub(crate) fn reflect_has_walk(
        &mut self,
        start: Handle,
        name: &str,
        shape_key: Option<PropertyKey>,
        max_depth: usize,
    ) -> EcmaResult<Result<bool, Handle>> {
        let mut cur = Some(start);
        let mut depth = 0usize;
        while let Some(ch) = cur {
            if depth > max_depth {
                break;
            }
            depth += 1;
            if self.heap.is_host_collection(ch)
                && let Some(has) = self.host_collection_has_prop_checked(ch, name)?
            {
                return Ok(Ok(has));
            }
            if ch.kind() == HeapKind::Object
                && Some(ch) == self.cur_realm.global_this.as_handle()
                && self.cur_realm.globals.contains_key(name)
            {
                return Ok(Ok(true));
            }
            if ch.kind() == HeapKind::Function
                && name == "prototype"
                && self
                    .heap
                    .func(ch)
                    .is_some_and(|f| f.prototype().is_some() || f.has_lazy_proto())
            {
                return Ok(Ok(true));
            }
            match self.own_property_of_handle(ch, name, shape_key) {
                OwnPropLookup::Data { .. }
                | OwnPropLookup::Accessor { .. }
                | OwnPropLookup::VirtualName => return Ok(Ok(true)),
                OwnPropLookup::StopAbsent => return Ok(Ok(false)),
                OwnPropLookup::Proxy(proxy_h) => return Ok(Err(proxy_h)),
                OwnPropLookup::Absent => {
                    cur = self.prototype_of_handle(ch)?;
                }
            }
        }
        Ok(Ok(false))
    }

    /// Deletes own property `key` from `obj`, dispatching `Proxy` `deleteProperty` trap if applicable.
    pub(crate) fn delete_property(&mut self, obj: JsValue, key: JsValue) -> EcmaResult<bool> {
        if obj.is_null() || obj.is_undefined() {
            return Err(EcmaError::TypeError(
                "Cannot convert undefined or null to object".into(),
            ));
        }
        let Some(h) = obj.as_handle() else {
            return Ok(true);
        };
        let key = if let Some(kh) = key.as_handle()
            && !matches!(
                kh.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.with_temp_roots(&[obj], |vm| vm.to_primitive_hint(key, "string"))?
        } else {
            key
        };
        match h.kind() {
            HeapKind::Proxy => crate::builtins::proxy_delete_property(self, h, key),
            HeapKind::Array => {
                let name = self.to_property_key(key).into_owned();
                if name == "length" {
                    return Ok(false);
                }
                if let Some(idx) = parse_array_index(&name) {
                    if self.array_props_len > 0
                        && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                        && !self.heap.remove_property(bag, &name, &mut self.shapes)?
                    {
                        return Ok(false);
                    }
                    if let Some(mut a) = self.heap.array_mut(h)
                        && (idx as usize) < a.len()
                    {
                        a[idx as usize] = JsValue::empty();
                    }
                    self.heap.refresh_fast_meta(h);
                    return Ok(true);
                }
                if let Some(ArrayPropBag::Obj(bag)) = self.array_props.get(&h).copied() {
                    let deleted = self.heap.remove_property(bag, &name, &mut self.shapes)?;
                    if deleted && self.heap.obj(bag).is_some_and(|o| o.is_prototype()) {
                        self.invalidate_proto(h);
                        self.invalidate_proto(bag);
                    }
                    return Ok(deleted);
                }
                if self.get_regexp_match(h).is_some() {
                    if matches!(name.as_ref(), "index" | "input" | "groups") {
                        let bag = self.resolve_prop_target(h)?;
                        return self.heap.remove_property(bag, &name, &mut self.shapes);
                    }
                    return Ok(true);
                }
                Ok(true)
            }
            HeapKind::TypedArray => {
                let name = self.to_property_key(key).into_owned();
                if let Some(n) = canonical_numeric_index_string(&name) {
                    return Ok(typed_array_valid_index(&self.heap, h, n).is_none());
                }
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                {
                    let deleted = self.heap.remove_property(bag, &name, &mut self.shapes)?;
                    return Ok(deleted);
                }
                Ok(true)
            }
            HeapKind::RegExp => {
                let k = self.to_property_key(key).into_owned();
                if k == "lastIndex" {
                    return Ok(false);
                }
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                {
                    return self.heap.remove_property(bag, &k, &mut self.shapes);
                }
                Ok(true)
            }
            HeapKind::Promise
            | HeapKind::Generator
            | HeapKind::Iterator
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry => {
                if self.array_props_len > 0
                    && let Some(&ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                {
                    let name = self.to_property_key(key).into_owned();
                    let deleted = self.heap.remove_property(bag, &name, &mut self.shapes)?;
                    return Ok(deleted);
                }
                Ok(true)
            }
            HeapKind::Object => {
                let k = self.to_property_key(key).into_owned();
                if let Some(deleted) = self.host_collection_delete_prop_checked(h, &k)? {
                    return Ok(deleted);
                }
                let is_global_this = Some(h) == self.cur_realm.global_this.as_handle();
                if is_global_this {
                    self.ensure_lazy_global(&k)?;
                }
                if is_global_this
                    && self.heap.get_own_property(h, &k, &self.shapes).is_none()
                    && self.cur_realm.globals.contains_key(&k)
                {
                    if matches!(k.as_str(), "NaN" | "Infinity" | "undefined") {
                        return Ok(false);
                    }
                    self.cur_realm.globals.remove(&k);
                    self.bump_global_epoch();
                    return Ok(true);
                }
                let deleted = self.heap.remove_property(h, &k, &mut self.shapes)?;
                if deleted {
                    if let Some(idx) = parse_array_index(&k) {
                        self.unlink_mapped_arg(h, idx as usize);
                    }
                    if is_global_this {
                        self.cur_realm.globals.remove(&k);
                        self.bump_global_epoch();
                    }
                    if self.heap.obj(h).is_some_and(|o| o.is_prototype()) {
                        self.on_proto_mutated(h);
                    }
                }
                Ok(deleted)
            }
            HeapKind::Function => {
                let k = self.to_property_key(key).into_owned();
                let (props, has_proto) = match self.heap.func(h) {
                    Some(f) => (f.props(), f.prototype().is_some() || f.has_lazy_proto()),
                    _ => return Ok(true),
                };
                if k == "prototype" && has_proto {
                    return Ok(false);
                }
                let del_marker = match k.as_ref() {
                    "name" => Some("__ecmar_del_name"),
                    "length" => Some("__ecmar_del_length"),
                    _ => None,
                };
                if let Some(bag) = props {
                    let deleted = self.heap.remove_property(bag, &k, &mut self.shapes)?;
                    if let Some(marker) = del_marker
                        && (deleted
                            || self
                                .heap
                                .get_own_property(bag, marker, &self.shapes)
                                .is_none())
                    {
                        let _ = self.heap.set_property(
                            bag,
                            marker,
                            JsValue::from_bool(true),
                            &mut self.shapes,
                        )?;
                        return Ok(true);
                    }
                    #[cfg(feature = "jit")]
                    if deleted && k == "call" {
                        self.sync_obj_has_own_prop_bits();
                    }
                    if deleted
                        && (self.heap.is_prototype_cell(h) || self.heap.is_prototype_cell(bag))
                    {
                        self.on_proto_mutated(h);
                    }
                    return Ok(deleted);
                }
                if let Some(marker) = del_marker {
                    let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    if let Some(mut f) = self.heap.func_mut(h) {
                        f.set_props(Some(bag));
                    }
                    if self.heap.is_prototype_cell(h) {
                        self.heap.mark_as_prototype(bag);
                    }
                    let _ = self.heap.set_property(
                        bag,
                        marker,
                        JsValue::from_bool(true),
                        &mut self.shapes,
                    )?;
                }
                Ok(true)
            }
            HeapKind::NativeFn => {
                let k = self.to_property_key(key).into_owned();
                let nid = match self.heap.native_fn(h) {
                    Some(id) => id.0,
                    _ => return Ok(true),
                };
                let del_marker = match k.as_ref() {
                    "name" => Some("__ecmar_del_name"),
                    "length" => Some("__ecmar_del_length"),
                    _ => None,
                };
                if let Some(bag) = self.native_props.get(&nid).copied() {
                    let deleted = self.heap.remove_property(bag, &k, &mut self.shapes)?;
                    if let Some(marker) = del_marker
                        && (deleted
                            || self
                                .heap
                                .get_own_property(bag, marker, &self.shapes)
                                .is_none())
                    {
                        let _ = self.heap.set_property(
                            bag,
                            marker,
                            JsValue::from_bool(true),
                            &mut self.shapes,
                        )?;
                        return Ok(true);
                    }
                    #[cfg(feature = "jit")]
                    if deleted && k == "call" {
                        self.sync_obj_has_own_prop_bits();
                    }
                    if deleted
                        && (self.heap.is_prototype_cell(h) || self.heap.is_prototype_cell(bag))
                    {
                        self.on_proto_mutated(h);
                    }
                    return Ok(deleted);
                }
                if let Some(marker) = del_marker {
                    let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    self.native_props.insert(nid, bag);
                    self.mark_native_prop_dirty(nid);
                    if self.heap.is_prototype_cell(h) {
                        self.invalidate_proto(h);
                    }
                    let _ = self.heap.set_property(
                        bag,
                        marker,
                        JsValue::from_bool(true),
                        &mut self.shapes,
                    )?;
                }
                Ok(true)
            }
            _ => Ok(true),
        }
    }

    /// Coerces `[base..base+count]` in `frame_idx` via `ToString` left-to-right
    /// and concatenates them into a single inline, flat, or UTF-16 string.
    pub(crate) fn concat_n(
        &mut self,
        frame_idx: usize,
        base: u16,
        count: u16,
    ) -> EcmaResult<JsValue> {
        let count_usize = count as usize;
        if count_usize == 0 {
            return Ok(JsValue::from_handle(self.heap.alloc_str("")?));
        }
        let mut stack_vals = [JsValue::undefined(); 16];
        let mut heap_vals;
        let vals: &[JsValue] = if count_usize <= stack_vals.len() {
            for (i, slot) in stack_vals[..count_usize].iter_mut().enumerate() {
                *slot = self.read_reg(frame_idx, base.saturating_add(i as u16));
            }
            &stack_vals[..count_usize]
        } else {
            heap_vals = Vec::with_capacity(count_usize);
            for i in 0..count_usize {
                heap_vals.push(self.read_reg(frame_idx, base.saturating_add(i as u16)));
            }
            &heap_vals
        };
        self.concat_n_values(vals)
    }

    /// Coerces `values` via `ToString` left-to-right and concatenates them into a
    /// single inline (`<= INLINE_STR_MAX_BYTES`), flat (no cons rope), or UTF-16 string.
    pub(crate) fn concat_n_values(&mut self, values: &[JsValue]) -> EcmaResult<JsValue> {
        use crate::heap::INLINE_STR_MAX_BYTES;

        if values.is_empty() {
            return Ok(JsValue::from_handle(self.heap.alloc_str("")?));
        }

        #[derive(Clone, Copy)]
        enum ConcatPart {
            Int(i32),
            Static(&'static str),
            Str(Handle),
        }

        let saved_roots = self.save_roots();
        let res = (|| {
            let mut stack_parts = [ConcatPart::Static(""); 16];
            let mut heap_parts;
            let parts: &mut [ConcatPart] = if values.len() <= stack_parts.len() {
                &mut stack_parts[..values.len()]
            } else {
                heap_parts = vec![ConcatPart::Static(""); values.len()];
                &mut heap_parts
            };

            // Step 1: left-to-right ToString coercion with rooting of string handles.
            for (slot, &v) in parts.iter_mut().zip(values.iter()) {
                *slot = if let Some(n) = v.as_int() {
                    ConcatPart::Int(n)
                } else if let Some(b) = v.as_bool() {
                    ConcatPart::Static(if b { "true" } else { "false" })
                } else if v.is_null() {
                    ConcatPart::Static("null")
                } else if v.is_undefined() {
                    ConcatPart::Static("undefined")
                } else if let Some(h) = v.as_handle() {
                    match h.kind() {
                        HeapKind::String => {
                            self.push_root(v);
                            ConcatPart::Str(h)
                        }
                        HeapKind::Symbol => {
                            return Err(EcmaError::TypeError(
                                "Cannot convert a Symbol value to a string".into(),
                            ));
                        }
                        _ => {
                            let s_val = self.op_to_string(v)?;
                            self.push_root(s_val);
                            let sh = s_val.as_handle().ok_or_else(|| {
                                EcmaError::TypeError("Expected string conversion result".into())
                            })?;
                            ConcatPart::Str(sh)
                        }
                    }
                } else {
                    let s_val = self.op_to_string(v)?;
                    self.push_root(s_val);
                    let sh = s_val.as_handle().ok_or_else(|| {
                        EcmaError::TypeError("Expected string conversion result".into())
                    })?;
                    ConcatPart::Str(sh)
                };
            }

            // Step 2: flatten cons strings, detect UTF-16, and compute exact length.
            let mut has_utf16 = false;
            let mut all_ascii = true;
            let mut total_bytes = 0usize;
            let mut num_buf = [0u8; 12];
            for part in parts.iter() {
                match *part {
                    ConcatPart::Int(n) => {
                        let len = fmt_i32_to_stack(n, &mut num_buf);
                        total_bytes = total_bytes
                            .checked_add(len)
                            .ok_or_else(|| EcmaError::RangeError("Invalid string length".into()))?;
                    }
                    ConcatPart::Static(s) => {
                        total_bytes = total_bytes
                            .checked_add(s.len())
                            .ok_or_else(|| EcmaError::RangeError("Invalid string length".into()))?;
                    }
                    ConcatPart::Str(h) => {
                        if let Some((text, is_ascii)) = self.heap.flatten_string_info(h) {
                            all_ascii &= is_ascii;
                            total_bytes = total_bytes.checked_add(text.len()).ok_or_else(|| {
                                EcmaError::RangeError("Invalid string length".into())
                            })?;
                        } else {
                            has_utf16 = true;
                        }
                    }
                }
            }

            if has_utf16 {
                let mut total_units = 0usize;
                for part in parts.iter() {
                    let u = match *part {
                        ConcatPart::Int(n) => fmt_i32_to_stack(n, &mut num_buf),
                        ConcatPart::Static(s) => s.len(),
                        ConcatPart::Str(h) => self.heap.string_utf16_len(h).unwrap_or(0),
                    };
                    total_units = total_units
                        .checked_add(u)
                        .ok_or_else(|| EcmaError::RangeError("Invalid string length".into()))?;
                }
                let mut out = Vec::with_capacity(total_units);
                for part in parts.iter() {
                    match *part {
                        ConcatPart::Int(n) => {
                            let len = fmt_i32_to_stack(n, &mut num_buf);
                            out.extend(num_buf[..len].iter().map(|&b| u16::from(b)));
                        }
                        ConcatPart::Static(s) => {
                            out.extend(s.bytes().map(u16::from));
                        }
                        ConcatPart::Str(h) => {
                            self.heap.append_utf16_to(h, &mut out);
                        }
                    }
                }
                return Ok(JsValue::from_handle(self.heap.alloc_utf16_string_vec(out)?));
            }

            if total_bytes <= INLINE_STR_MAX_BYTES {
                let mut buf = [0u8; INLINE_STR_MAX_BYTES];
                let mut pos = 0usize;
                for part in parts.iter() {
                    match *part {
                        ConcatPart::Int(n) => {
                            let len = fmt_i32_to_stack(n, &mut num_buf);
                            buf[pos..pos + len].copy_from_slice(&num_buf[..len]);
                            pos += len;
                        }
                        ConcatPart::Static(s) => {
                            let bytes = s.as_bytes();
                            buf[pos..pos + bytes.len()].copy_from_slice(bytes);
                            pos += bytes.len();
                        }
                        ConcatPart::Str(h) => {
                            if let Some(text) = self.heap.string_as_flat_str(h) {
                                let bytes = text.as_bytes();
                                buf[pos..pos + bytes.len()].copy_from_slice(bytes);
                                pos += bytes.len();
                            }
                        }
                    }
                }
                let handle = if all_ascii {
                    self.heap.alloc_inline_ascii(&buf[..pos])?
                } else {
                    let s = std::str::from_utf8(&buf[..pos])
                        .map_err(|_| EcmaError::TypeError("Invalid UTF-8 string bytes".into()))?;
                    self.heap.alloc_str(s)?
                };
                return Ok(JsValue::from_handle(handle));
            }

            let mut out = String::with_capacity(total_bytes);
            for part in parts.iter() {
                match *part {
                    ConcatPart::Int(n) => {
                        let len = fmt_i32_to_stack(n, &mut num_buf);
                        if let Ok(s) = std::str::from_utf8(&num_buf[..len]) {
                            out.push_str(s);
                        }
                    }
                    ConcatPart::Static(s) => out.push_str(s),
                    ConcatPart::Str(h) => {
                        if let Some(text) = self.heap.string_as_flat_str(h) {
                            out.push_str(text);
                        }
                    }
                }
            }
            self.heap.alloc_string(out)
        })();
        self.restore_roots(saved_roots);
        res
    }
}

/// Formats `n` as decimal ASCII bytes into `buf`, returning byte count.
#[inline]
pub(crate) fn fmt_i32_to_stack(n: i32, buf: &mut [u8; 12]) -> usize {
    if n == 0 {
        buf[0] = b'0';
        return 1;
    }
    let neg = n < 0;
    let mut val = n.unsigned_abs();
    let mut pos = buf.len();
    while val != 0 {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    let len = buf.len() - pos;
    buf.copy_within(pos.., 0);
    len
}

#[cfg(test)]
mod proto_ic_tests {
    use crate::Realm;
    use crate::error::EcmaResult;

    #[test]
    fn proto_ic_same_shape_different_prototypes() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const protoA = { x: 10 };
            const protoB = { x: 20 };
            const a = Object.create(protoA);
            const b = Object.create(protoB);
            function readX(o) { return o.x; }
            readX(a) * 100 + readX(b) + readX(a)
            "#,
        )?;
        assert_eq!(val.as_number(), Some(1030.0));
        Ok(())
    }

    #[test]
    fn proto_ic_array_own_prop_shadows_prototype() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const arr = [1, 2, 3];
            function callPush(a) { return a.push(4); }
            const r1 = callPush(arr);
            arr.push = () => 99;
            const r2 = callPush(arr);
            r1 * 1000 + r2
            "#,
        )?;
        assert_eq!(val.as_number(), Some(4099.0));
        Ok(())
    }

    #[test]
    fn proto_ic_proxy_in_chain_not_bypassed() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            let hits = 0;
            const target = { x: 7 };
            const proxy = new Proxy(target, {
                get(t, k, r) {
                    if (k === "x") hits++;
                    return Reflect.get(t, k, r);
                }
            });
            const obj = Object.create(proxy);
            function readX(o) { return o.x; }
            const sum = readX(obj) + readX(obj) + readX(obj);
            hits * 100 + sum
            "#,
        )?;
        assert_eq!(val.as_number(), Some(321.0));
        Ok(())
    }

    #[test]
    fn proto_ic_invalidated_by_set_prototype_of() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const protoA = { v: 1 };
            const protoB = { v: 2 };
            const obj = Object.create(protoA);
            function readV(o) { return o.v; }
            const r1 = readV(obj);
            const r2 = readV(obj);
            Object.setPrototypeOf(obj, protoB);
            const r3 = readV(obj);
            r1 * 100 + r2 * 10 + r3
            "#,
        )?;
        assert_eq!(val.as_number(), Some(112.0));
        Ok(())
    }

    #[test]
    fn proto_ic_invalidated_by_delete_and_reconfigure() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const proto = { v: 5 };
            const obj = Object.create(proto);
            function readV(o) { return o.v; }
            const r1 = readV(obj);
            delete proto.v;
            const r2 = readV(obj) === undefined ? 1 : 0;
            Object.defineProperty(proto, "v", {
                get() { return 42; },
                configurable: true
            });
            const r3 = readV(obj);
            Object.defineProperty(proto, "v", {
                value: 9,
                writable: true,
                configurable: true
            });
            const r4 = readV(obj);
            r1 * 10000 + r2 * 1000 + r3 * 10 + r4
            "#,
        )?;
        assert_eq!(val.as_number(), Some(51429.0));
        Ok(())
    }

    #[test]
    fn proto_ic_weak_cleared_on_gc_sweep() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let r1 = realm.eval(
            r#"
            function makeAndRead() {
                const proto = { k: 77 };
                const obj = Object.create(proto);
                return obj.k;
            }
            makeAndRead()
            "#,
        )?;
        assert_eq!(r1.as_number(), Some(77.0));
        let _reclaimed = realm.collect_garbage();
        let vm = realm.vm();
        // Uncompiled protos lazily clear stale weak IC handles on next entry via `ic_gc_epoch`.
        let has_live_epoch_stale_entry = vm.protos.iter().any(|p| {
            p.ic_gc_epoch == vm.full_gc_ic_epoch
                && p.ics_slice().iter().any(|ic| {
                    ic.proto_entry().is_some_and(|e| {
                        e.holder_handle.index() != 0 && !vm.heap.is_live(e.holder_handle)
                    })
                })
        });
        assert!(!has_live_epoch_stale_entry);
        let r2 = realm.eval("makeAndRead()")?;
        assert_eq!(r2.as_number(), Some(77.0));
        let vm = realm.vm();
        let has_stale_after_use = vm.protos.iter().any(|p| {
            p.name.as_deref() == Some("makeAndRead")
                && p.ics_slice().iter().any(|ic| {
                    ic.proto_entry().is_some_and(|e| {
                        e.holder_handle.index() != 0 && !vm.heap.is_live(e.holder_handle)
                    })
                })
        });
        assert!(!has_stale_after_use);
        Ok(())
    }

    #[test]
    fn proto_ic_invalidated_on_constructor_prototype_delete() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            function Foo() {}
            Foo.prototype.x = 10;
            const inst = new Foo();
            function readX(o) { return o.x; }
            const r1 = readX(inst);
            const r2 = readX(inst);
            delete Foo.prototype.x;
            const r3 = readX(inst) === undefined ? 1 : 0;
            Foo.prototype.x = 25;
            const r4 = readX(inst);
            r1 * 10000 + r2 * 1000 + r3 * 100 + r4
            "#,
        )?;
        assert_eq!(val.as_number(), Some(110125.0));
        Ok(())
    }

    #[test]
    fn proto_ic_invalidated_on_set_index_shadowing() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const proto = { x: 10 };
            const mid = Object.create(proto);
            const obj = Object.create(mid);
            function readX(o) { return o.x; }
            const r1 = readX(obj);
            const r2 = readX(obj);
            const key = "x";
            mid[key] = 20;
            const r3 = readX(obj);
            r1 * 10000 + r2 * 100 + r3
            "#,
        )?;
        assert_eq!(val.as_number(), Some(101020.0));
        Ok(())
    }

    #[test]
    fn proto_ic_invalidated_on_dict_mode_prototype() -> EcmaResult<()> {
        let mut realm = Realm::new()?;
        let val = realm.eval(
            r#"
            const proto = { target: 7 };
            const obj = Object.create(proto);
            function readTarget(o) { return o.target; }
            const r1 = readTarget(obj);
            for (let i = 0; i < 70; i++) {
                proto["p" + i] = i;
            }
            const r2 = readTarget(obj);
            proto.target = 42;
            const r3 = readTarget(obj);
            delete proto.target;
            const r4 = readTarget(obj) === undefined ? 1 : 0;
            r1 * 10000 + r2 * 1000 + r3 * 10 + r4
            "#,
        )?;
        assert_eq!(val.as_number(), Some(77421.0));
        Ok(())
    }
}
