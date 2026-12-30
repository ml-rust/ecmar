//! `String.prototype` methods.

use std::borrow::Cow;

use crate::builtins::regexp_fast::{expand_replacement, expand_replacement_utf16, unmodified};
use crate::builtins::{alloc_regexp, ceil_char_boundary, extract_regexp, set_regexp_last_index};
use crate::error::{EcmaError, EcmaResult};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = fn_val.as_handle() else {
        return Ok(());
    };
    let bag = vm.resolve_prop_target(h)?;
    let desc = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        false, false, true,
    ));
    let name_val = vm.heap.alloc_string(name)?;
    let _ = vm
        .heap
        .define_property(bag, "name", name_val, desc, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        bag,
        "length",
        JsValue::from_int(length),
        desc,
        &mut vm.shapes,
    )?;
    Ok(())
}

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn, i32); 35] = [
        ("slice", str_slice, 2),
        ("split", str_split, 2),
        ("trim", str_trim, 0),
        ("trimStart", str_trim_start, 0),
        ("trimEnd", str_trim_end, 0),
        ("toLowerCase", str_to_lower, 0),
        ("toUpperCase", str_to_upper, 0),
        ("toLocaleLowerCase", str_to_locale_lower, 0),
        ("toLocaleUpperCase", str_to_locale_upper, 0),
        ("localeCompare", str_locale_compare, 1),
        ("includes", str_includes, 1),
        ("replace", str_replace, 2),
        ("replaceAll", str_replace_all, 2),
        ("match", str_match, 1),
        ("matchAll", str_match_all, 1),
        ("search", str_search, 1),
        ("indexOf", str_index_of, 1),
        ("lastIndexOf", str_last_index_of, 1),
        ("startsWith", str_starts_with, 1),
        ("endsWith", str_ends_with, 1),
        ("charAt", str_char_at, 1),
        ("charCodeAt", str_char_code_at, 1),
        ("codePointAt", str_code_point_at, 1),
        ("at", str_at, 1),
        ("concat", str_concat, 1),
        ("padStart", str_pad_start, 1),
        ("padEnd", str_pad_end, 1),
        ("repeat", str_repeat, 1),
        ("substring", str_substring, 2),
        ("substr", str_substr, 2),
        ("isWellFormed", str_is_well_formed, 0),
        ("toWellFormed", str_to_well_formed, 0),
        ("normalize", str_normalize, 0),
        ("toString", str_value_of, 0),
        ("valueOf", str_value_of, 0),
    ];
    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        match name {
            "slice" => vm.tag_builtin(val, crate::ic::BuiltinId::StringSlice),
            "charAt" => vm.tag_builtin(val, crate::ic::BuiltinId::StringCharAt),
            "charCodeAt" => vm.tag_builtin(val, crate::ic::BuiltinId::StringCharCodeAt),
            "replace" => vm.tag_builtin(val, crate::ic::BuiltinId::StringReplace),
            "indexOf" => vm.tag_builtin(val, crate::ic::BuiltinId::StringIndexOf),
            "toLowerCase" => vm.tag_builtin(val, crate::ic::BuiltinId::StringToLowerCase),
            "split" => vm.tag_builtin(val, crate::ic::BuiltinId::StringSplit),
            _ => {}
        }
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, method_desc, &mut vm.shapes)?;
        if name == "trimStart" {
            let _ = vm
                .heap
                .define_property(proto, "trimLeft", val, method_desc, &mut vm.shapes)?;
        } else if name == "trimEnd" {
            let _ =
                vm.heap
                    .define_property(proto, "trimRight", val, method_desc, &mut vm.shapes)?;
        }
    }
    let html_methods: [(&str, crate::vm::BuiltinFn, i32); 13] = [
        ("anchor", str_anchor, 1),
        ("big", str_big, 0),
        ("blink", str_blink, 0),
        ("bold", str_bold, 0),
        ("fixed", str_fixed, 0),
        ("fontcolor", str_fontcolor, 1),
        ("fontsize", str_fontsize, 1),
        ("italics", str_italics, 0),
        ("link", str_link, 1),
        ("small", str_small, 0),
        ("strike", str_strike, 0),
        ("sub", str_sub, 0),
        ("sup", str_sup, 0),
    ];
    for (name, f, len) in html_methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, method_desc, &mut vm.shapes)?;
    }
    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: string_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(crate::heap::HeapObject::NativeFn(id))?);
    {
        let bits = ctor.to_bits();
        let idx = crate::ic::BuiltinId::StringCtor.index();
        vm.cur_realm.builtin_fn_bits[idx] = bits;
        #[cfg(feature = "jit")]
        if let Some(ctx) = vm.jit_ctx.as_deref_mut() {
            ctx.builtin_fn_bits[idx] = bits;
        }
    }
    set_fn_meta(vm, ctor, "String", 1)?;
    let ctor_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, ctor_desc, &mut vm.shapes)?;
    if let Some(nid) = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        let from_cc = vm.alloc_builtin(str_from_char_code)?;
        let from_cp = vm.alloc_builtin(str_from_code_point)?;
        let raw_fn = vm.alloc_builtin(str_raw)?;
        set_fn_meta(vm, from_cc, "fromCharCode", 1)?;
        set_fn_meta(vm, from_cp, "fromCodePoint", 1)?;
        set_fn_meta(vm, raw_fn, "raw", 1)?;
        vm.set_native_prop(nid, "fromCharCode", from_cc)?;
        vm.set_native_prop(nid, "fromCodePoint", from_cp)?;
        vm.set_native_prop(nid, "raw", raw_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
        if let Some(&bag) = vm.native_props.get(&nid) {
            let proto_desc = crate::property::PropertyDescriptor::data(
                crate::property::PropertyAttributes::new(false, false, false),
            );
            let _ = vm.heap.define_property(
                bag,
                "prototype",
                JsValue::from_handle(proto),
                proto_desc,
                &mut vm.shapes,
            )?;
        }
    }
    let empty_str = vm.heap.alloc_string(String::new())?;
    vm.heap
        .set_host_data(proto, Box::new(StringData(empty_str)))?;
    vm.cur_realm.globals.insert("String".into(), ctor);
    Ok(())
}

/// Internal `[[StringData]]` slot attached to boxed `String` wrapper objects.
struct StringData(JsValue);

pub(crate) fn has_string_data(vm: &Vm, h: Handle) -> bool {
    vm.heap.host_data::<StringData>(h).is_some()
}

impl crate::property::HostData for StringData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(self.0);
    }
}

fn is_fresh_instance_of(vm: &Vm, this: JsValue, target_proto: Option<Handle>) -> Option<Handle> {
    let target = target_proto?;
    let h = this.as_handle()?;
    if h.kind() != HeapKind::Object {
        return None;
    }
    let obj = vm.heap.obj(h)?;
    if obj.has_host_data() {
        return None;
    }
    let mut cur = obj.proto();
    for _ in 0..32 {
        let p = cur?;
        if p == target {
            return Some(h);
        }
        cur = vm.heap.obj(p).and_then(|po| po.proto());
    }
    None
}

fn string_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_ctor_call = is_fresh_instance_of(vm, this, vm.cur_realm.string_proto).is_some();
    let s_val = if let Some(&val) = args.first() {
        if let Some(sym_h) = val.as_handle().filter(|h| h.kind() == HeapKind::Symbol) {
            if is_ctor_call {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a string".into(),
                ));
            }
            match vm
                .heap
                .symbol(sym_h)
                .and_then(|sym| sym.description.clone())
            {
                Some(d) => {
                    if let Some(units) = crate::heap::decode_utf16_key(&d) {
                        let mut out = Vec::with_capacity(7 + units.len() + 1);
                        out.extend("Symbol(".encode_utf16());
                        out.extend_from_slice(&units);
                        out.push(b')' as u16);
                        JsValue::from_handle(vm.heap.alloc_utf16_string_vec(out)?)
                    } else {
                        vm.heap.alloc_string(format!("Symbol({d})"))?
                    }
                }
                None => vm.heap.alloc_string("Symbol()")?,
            }
        } else {
            vm.to_js_string_value(val)?
        }
    } else {
        vm.heap.alloc_string(String::new())?
    };
    if let Some(h) = is_fresh_instance_of(vm, this, vm.cur_realm.string_proto) {
        vm.heap.set_host_data(h, Box::new(StringData(s_val)))?;
        let len_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, false),
        );
        let idx_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, true, false),
        );
        if let Some(sh) = s_val.as_handle().filter(|sh| vm.heap.string_is_utf16(*sh)) {
            let units = vm.heap.collect_utf16_units(sh);
            let _ = vm.heap.define_property(
                h,
                "length",
                Vm::number_to_value(units.len() as f64),
                len_desc,
                &mut vm.shapes,
            )?;
            for (idx, unit) in units.into_iter().enumerate() {
                let ch_str = JsValue::from_handle(vm.heap.alloc_utf16_string(&[unit])?);
                let key = idx.to_string();
                let _ = vm
                    .heap
                    .define_property(h, &key, ch_str, idx_desc, &mut vm.shapes)?;
            }
            return Ok(this);
        }
        let s = vm
            .heap
            .as_str(s_val)
            .map(Cow::into_owned)
            .unwrap_or_default();
        let utf16_len = s.encode_utf16().count();
        let _ = vm.heap.define_property(
            h,
            "length",
            Vm::number_to_value(utf16_len as f64),
            len_desc,
            &mut vm.shapes,
        )?;
        let mut idx = 0usize;
        if s.is_ascii() {
            for b in s.bytes() {
                let ch_str = vm.heap.alloc_string((b as char).to_string())?;
                let key = idx.to_string();
                let _ = vm
                    .heap
                    .define_property(h, &key, ch_str, idx_desc, &mut vm.shapes)?;
                idx += 1;
            }
        } else {
            for unit in s.encode_utf16() {
                let ch_str = JsValue::from_handle(vm.heap.alloc_utf16_string(&[unit])?);
                let key = idx.to_string();
                let _ = vm
                    .heap
                    .define_property(h, &key, ch_str, idx_desc, &mut vm.shapes)?;
                idx += 1;
            }
        }
        return Ok(this);
    }
    Ok(s_val)
}

fn str_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = this.as_handle() {
        if h.kind() == HeapKind::String {
            return Ok(this);
        }
        if let Some(sd) = vm.heap.host_data::<StringData>(h) {
            return Ok(sd.0);
        }
    }
    Err(EcmaError::TypeError(
        "String.prototype.valueOf requires that 'this' be a String".into(),
    ))
}

fn str_from_char_code(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut units: Vec<u16> = Vec::with_capacity(args.len());
    for &v in args {
        let n = vm.to_number_checked(v)?;
        let cu = if n.is_finite() {
            (n.trunc() as i64) as u16
        } else {
            0
        };
        units.push(cu);
    }
    vm.heap
        .alloc_utf16_string_vec(units)
        .map(JsValue::from_handle)
}

fn str_from_code_point(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut out = Some(String::with_capacity(args.len()));
    let mut units: Vec<u16> = Vec::new();
    for (idx, &v) in args.iter().enumerate() {
        let cp = if let Some(i) = v.as_int() {
            if !(0..=0x10_FFFF).contains(&i) {
                return Err(EcmaError::RangeError(format!("Invalid code point {i}")));
            }
            i as u32
        } else {
            let n = vm.to_number_checked(v)?;
            if !n.is_finite() || n.fract() != 0.0 || !(0.0..=0x10_FFFF as f64).contains(&n) {
                return Err(EcmaError::RangeError(format!("Invalid code point {n}")));
            }
            n as u32
        };
        if let Some(s) = out.as_mut() {
            if let Some(ch) = char::from_u32(cp) {
                s.push(ch);
                continue;
            }
            let prev = out.take().unwrap_or_default();
            units.reserve(prev.len() + (args.len() - idx));
            units.extend(prev.encode_utf16());
        }
        if cp <= 0xFFFF {
            units.push(cp as u16);
        } else {
            let v = cp - 0x10000;
            units.push(((v >> 10) + 0xD800) as u16);
            units.push(((v & 0x3FF) + 0xDC00) as u16);
        }
    }
    match out {
        Some(s) => vm.heap.alloc_string(s),
        None => vm
            .heap
            .alloc_utf16_string_vec(units)
            .map(JsValue::from_handle),
    }
}

const MAX_SAFE_LENGTH: f64 = 9_007_199_254_740_991.0;

#[inline]
fn is_primitive_value(val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return true;
    };
    matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    )
}

fn to_number_primitive(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    if let Some(h) = val.as_handle() {
        match h.kind() {
            HeapKind::Symbol => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a number".into(),
                ));
            }
            HeapKind::BigInt => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a BigInt value to a number".into(),
                ));
            }
            _ => {}
        }
    }
    Ok(vm.to_number(val))
}

fn to_number_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    if is_primitive_value(val) {
        return to_number_primitive(vm, val);
    }
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(to_prim_sym) = vm.get_property(sym_ctor, "toPrimitive")
        && to_prim_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(to_prim_sym).into_owned();
        let method = vm.get_property(val, &key)?;
        if !method.is_undefined() && !method.is_null() {
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.toPrimitive is not a function".into(),
                ));
            }
            let hint = vm.heap.alloc_string("number")?;
            let res = vm.call_value(method, val, &[hint])?;
            if !is_primitive_value(res) {
                return Err(EcmaError::TypeError(
                    "Cannot convert object to primitive value".into(),
                ));
            }
            return to_number_primitive(vm, res);
        }
    }
    for method_name in ["valueOf", "toString"] {
        let method = vm.get_property(val, method_name)?;
        if Vm::is_callable_value(method) {
            let res = vm.call_value(method, val, &[])?;
            if is_primitive_value(res) {
                return to_number_primitive(vm, res);
            }
        }
    }
    Err(EcmaError::TypeError(
        "Cannot convert object to primitive value".into(),
    ))
}

fn to_integer_or_infinity(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    let n = to_number_checked(vm, val)?;
    if n.is_nan() || n == 0.0 {
        return Ok(0.0);
    }
    if n.is_infinite() {
        return Ok(n);
    }
    Ok(n.trunc())
}

fn to_length_checked(vm: &mut Vm, obj: JsValue) -> EcmaResult<usize> {
    let len_val = vm.get_property(obj, "length")?;
    let raw = to_number_checked(vm, len_val)?;
    if raw.is_nan() || raw <= 0.0 {
        Ok(0)
    } else if raw >= MAX_SAFE_LENGTH {
        Ok(MAX_SAFE_LENGTH as usize)
    } else {
        Ok(raw.trunc() as usize)
    }
}

/// ES2024 §22.1.2.4 `String.raw ( template, ...substitutions )`.
fn str_raw(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let template = args.first().copied().unwrap_or(JsValue::undefined());
    if template.is_null() || template.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let raw = vm.get_property(template, "raw")?;
    if raw.is_null() || raw.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    vm.push_root(raw);
    let literal_segments = to_length_checked(vm, raw)?;
    if literal_segments == 0 {
        return vm.heap.alloc_string(String::new());
    }
    let substitution_count = args.len().saturating_sub(1);
    let mut out = Vec::new();
    for next_index in 0..literal_segments {
        let next_key = next_index.to_string();
        let next_seg_val = vm.get_property(raw, &next_key)?;
        let (next_seg, _) = to_utf16_units_checked(vm, next_seg_val)?;
        out.extend_from_slice(&next_seg);
        if next_index + 1 == literal_segments {
            return vm
                .heap
                .alloc_utf16_string_vec(out)
                .map(JsValue::from_handle);
        }
        if next_index < substitution_count
            && let Some(&sub_val) = args.get(next_index + 1)
        {
            let (next_sub, _) = to_utf16_units_checked(vm, sub_val)?;
            out.extend_from_slice(&next_sub);
        }
    }
    vm.heap
        .alloc_utf16_string_vec(out)
        .map(JsValue::from_handle)
}

/// ES2024 `RequireObjectCoercible(this)` followed by `ToString(this)`.
///
/// Returns `this` unchanged when it is already a `HeapKind::String`.
#[inline]
pub(crate) fn require_string_this(vm: &mut Vm, this: JsValue) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(h) = this.as_handle() {
        match h.kind() {
            HeapKind::String => {
                flatten_rope(vm, h);
                return Ok(this);
            }
            HeapKind::Object => {
                if let Some(sd) = vm.heap.host_data::<StringData>(h) {
                    return Ok(sd.0);
                }
            }
            HeapKind::Symbol => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a string".into(),
                ));
            }
            _ => {}
        }
    }
    let s = to_string_checked(vm, this)?;
    vm.heap.alloc_string(s)
}

#[inline]
fn receiver_str(vm: &Vm, this: JsValue) -> EcmaResult<String> {
    vm.heap
        .as_str_lossy(this)
        .map(Cow::into_owned)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))
}

#[inline]
fn receiver_str_info(vm: &Vm, this: JsValue) -> EcmaResult<(Cow<'_, str>, bool)> {
    let h = this
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let is_ascii = vm.heap.string_is_ascii(h);
    let s = vm
        .heap
        .get_string_lossy(h)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    Ok((s, is_ascii))
}

/// Flattens a rope in place so that later reads borrow its bytes instead of copying them.
#[inline]
fn flatten_rope(vm: &mut Vm, h: Handle) {
    if vm.heap.string_is_rope(h) {
        let _ = vm.heap.flatten_rope_in_place(h);
    }
}

/// Short-string capacity of the inline heap representation.
const INLINE: usize = crate::heap::INLINE_STR_MAX_BYTES;

/// A coerced string argument: a heap string used in place, or an owned conversion result.
enum ArgStr {
    Heap(Handle),
    Owned(String),
}

/// `ToString` for a search or separator argument without copying string primitives.
#[inline]
fn arg_str(vm: &mut Vm, val: JsValue) -> EcmaResult<ArgStr> {
    match val.as_handle() {
        Some(h) if h.kind() == HeapKind::String => {
            flatten_rope(vm, h);
            Ok(ArgStr::Heap(h))
        }
        _ => to_string_checked(vm, val).map(ArgStr::Owned),
    }
}

/// Returns the UTF-8 bytes of a heap string. Copies only for a rope.
#[inline]
fn heap_bytes(vm: &Vm, h: Handle) -> Option<(Cow<'_, [u8]>, bool)> {
    if h.kind() != HeapKind::String {
        return None;
    }
    let is_ascii = vm.heap.string_is_ascii(h);
    let bytes = match vm.heap.string_as_flat_str(h) {
        Some(s) => Cow::Borrowed(s.as_bytes()),
        None => Cow::Owned(vm.heap.collect_cons_string(h).into_bytes()),
    };
    Some((bytes, is_ascii))
}

#[inline]
fn receiver_bytes(vm: &Vm, this: JsValue) -> EcmaResult<(Cow<'_, [u8]>, bool)> {
    this.as_handle()
        .and_then(|h| heap_bytes(vm, h))
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))
}

#[inline]
fn arg_bytes<'a>(vm: &'a Vm, arg: &'a ArgStr) -> Cow<'a, [u8]> {
    match arg {
        ArgStr::Heap(h) => heap_bytes(vm, *h).map_or(Cow::Borrowed(&[]), |(b, _)| b),
        ArgStr::Owned(s) => Cow::Borrowed(s.as_bytes()),
    }
}

/// First byte offset of `needle` in `hay`. Both must be valid UTF-8, so a byte match is a
/// character match. Scans directly and hands adversarial inputs to the linear `str::find`.
pub(crate) fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let Some((&first, rest)) = needle.split_first() else {
        return Some(0);
    };
    let last = hay.len().checked_sub(needle.len())?;
    let mut budget = hay.len().saturating_add(64);
    let mut pos = 0usize;
    while pos <= last {
        pos += hay.get(pos..=last)?.iter().position(|&b| b == first)?;
        if hay.get(pos + 1..pos + needle.len()) == Some(rest) {
            return Some(pos);
        }
        match budget.checked_sub(needle.len()) {
            Some(left) => budget = left,
            None => {
                let tail = std::str::from_utf8(hay.get(pos..)?).ok()?;
                let needle = std::str::from_utf8(needle).ok()?;
                return tail.find(needle).map(|i| pos + i);
            }
        }
        pos += 1;
    }
    None
}

/// Allocates a string of at most [`INLINE`] UTF-8 bytes from a stack copy.
#[inline]
fn alloc_short(vm: &mut Vm, bytes: &[u8]) -> EcmaResult<JsValue> {
    let h = if bytes.is_ascii() {
        vm.heap.alloc_inline_ascii(bytes)?
    } else {
        let s = std::str::from_utf8(bytes)
            .map_err(|_| EcmaError::RangeError("Invalid UTF-8 string".into()))?;
        vm.heap.alloc_str(s)?
    };
    Ok(JsValue::from_handle(h))
}

/// Returns bytes `start..end` (character boundaries) of the heap string `this`.
pub(super) fn alloc_substring(
    vm: &mut Vm,
    this: JsValue,
    start: usize,
    end: usize,
) -> EcmaResult<JsValue> {
    let h = this
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    let len = end.saturating_sub(start);
    if len == 0 {
        return vm.heap.alloc_str("").map(JsValue::from_handle);
    }
    flatten_rope(vm, h);
    if vm.heap.string_has_lone_surrogate(h) || vm.heap.flat_utf16_units(h).is_some() {
        let (u_start, u_end) = vm.heap.get_string_lossy(h).map_or((0, 0), |s| {
            (
                byte_to_utf16_offset(&s, false, start),
                byte_to_utf16_offset(&s, false, end),
            )
        });
        let total = vm.heap.string_utf16_len(h).unwrap_or(0);
        let u_end = u_end.min(total);
        let u_start = u_start.min(u_end);
        if u_start == 0 && u_end == total {
            return Ok(this);
        }
        return vm
            .heap
            .alloc_sliced_utf16_string(h, u_start, u_end)
            .map(JsValue::from_handle);
    }
    let (bytes, _) = receiver_bytes(vm, this)?;
    if start == 0 && end == bytes.len() {
        return Ok(this);
    }
    if len <= INLINE {
        let mut buf = [0u8; INLINE];
        let part = bytes
            .get(start..end)
            .ok_or_else(|| EcmaError::RangeError("Invalid string slice bounds".into()))?;
        buf[..len].copy_from_slice(part);
        if len == 1 && buf[0].is_ascii() {
            return vm.get_or_alloc_ascii_char(buf[0]);
        }
        return alloc_short(vm, &buf[..len]);
    }
    vm.heap
        .alloc_sliced_string(h, start, end)
        .map(JsValue::from_handle)
}

/// Inline result of a literal replacement.
pub(crate) enum LiteralReplace {
    /// The needle does not occur.
    Unchanged,
    /// Result bytes, length, and whether both sources are ASCII.
    Inline([u8; INLINE], usize, #[cfg(feature = "jit")] bool),
}

/// Replaces the first occurrence of a string needle when the replacement has no `$` and the
/// result fits inline. Returns `None` when the general path must run.
pub(crate) fn replace_literal_inline(
    heap: &crate::heap::Heap,
    subject: Handle,
    needle: Handle,
    replacement: Handle,
) -> Option<LiteralReplace> {
    let s = heap.string_as_flat_str(subject)?.as_bytes();
    let needle = heap.string_as_flat_str(needle)?.as_bytes();
    let rep = heap.string_as_flat_str(replacement)?.as_bytes();
    if rep.contains(&b'$') {
        return None;
    }
    let Some(pos) = find_bytes(s, needle) else {
        return Some(LiteralReplace::Unchanged);
    };
    let new_len = (s.len() - needle.len()).checked_add(rep.len())?;
    if new_len > INLINE {
        return None;
    }
    let mut out = [0u8; INLINE];
    out[..pos].copy_from_slice(&s[..pos]);
    out[pos..pos + rep.len()].copy_from_slice(rep);
    out[pos + rep.len()..new_len].copy_from_slice(&s[pos + needle.len()..]);
    Some(LiteralReplace::Inline(
        out,
        new_len,
        #[cfg(feature = "jit")]
        (heap.string_is_ascii(subject) && heap.string_is_ascii(replacement)),
    ))
}

#[inline]
fn value_as_cow<'a>(vm: &'a Vm, val: JsValue) -> Cow<'a, str> {
    if let Some(s) = vm.heap.as_str(val) {
        s
    } else {
        Cow::Owned(vm.format_value(val))
    }
}

pub(crate) fn utf16_offset_to_byte_ceil(s: &str, target_u16: usize) -> usize {
    let mut u16_pos = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        if u16_pos >= target_u16 {
            return byte_idx;
        }
        u16_pos += ch.len_utf16();
    }
    s.len()
}

/// Maps a byte offset in `s` to its UTF-16 code unit offset.
#[inline]
pub(crate) fn byte_to_utf16_offset(s: &str, is_ascii: bool, byte_idx: usize) -> usize {
    if is_ascii {
        byte_idx
    } else {
        s[..byte_idx].encode_utf16().count()
    }
}

pub(crate) fn str_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let a0 = match args.first().copied() {
        Some(v) if !v.is_undefined() => Some(vm.to_number_checked(v)?),
        _ => None,
    };
    let a1 = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(vm.to_number_checked(v)?),
        _ => None,
    };
    let (start, end, is_ascii) = {
        let h = string_handle(this)?;
        let (len, is_ascii) = string_len(vm, h)?;
        let len_i = len as isize;
        let resolve = |val: Option<f64>, default: isize| -> usize {
            let Some(n) = val else {
                return default.max(0) as usize;
            };
            if n.is_nan() {
                return 0;
            }
            let n_i = if n.is_infinite() {
                if n < 0.0 { 0 } else { len_i }
            } else {
                n.trunc().clamp(-(len_i as f64), len_i as f64) as isize
            };
            let idx = if n_i < 0 { len_i + n_i } else { n_i };
            idx.clamp(0, len_i) as usize
        };
        (resolve(a0, 0), resolve(a1, len_i), is_ascii)
    };
    substring_utf16(vm, this, start, end, is_ascii)
}

#[inline]
fn string_handle(this: JsValue) -> EcmaResult<Handle> {
    this.as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))
}

/// Returns `(utf16_len, is_ascii)` from the cached string header.
#[inline]
fn string_len(vm: &Vm, h: Handle) -> EcmaResult<(usize, bool)> {
    let len = vm
        .heap
        .string_utf16_len(h)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    Ok((len, vm.heap.string_is_ascii(h)))
}

/// Returns the UTF-16 range `start..end` of the heap string `this`.
fn substring_utf16(
    vm: &mut Vm,
    this: JsValue,
    start: usize,
    end: usize,
    is_ascii: bool,
) -> EcmaResult<JsValue> {
    if start >= end {
        return alloc_substring(vm, this, 0, 0);
    }
    if is_ascii {
        return alloc_substring(vm, this, start, end);
    }
    let h = string_handle(this)?;
    vm.heap
        .alloc_sliced_utf16_string(h, start, end)
        .map(JsValue::from_handle)
}

fn to_string_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    let prim = vm.to_primitive_hint(val, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    Ok(vm.format_value(prim))
}

fn create_html(
    vm: &mut Vm,
    this: JsValue,
    tag: &str,
    attr_name: Option<&str>,
    attr_val: JsValue,
) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let this_h = string_handle(this)?;
    let attr_units = if attr_name.is_some() {
        Some(to_utf16_units_checked(vm, attr_val)?.0)
    } else {
        None
    };
    let has_lone = vm.heap.string_has_lone_surrogate(this_h)
        || attr_units.as_deref().is_some_and(has_lone_surrogate_u16);
    if has_lone {
        let s_units = vm.heap.collect_utf16_units(this_h);
        let mut out = Vec::with_capacity(s_units.len() + tag.len() * 2 + 16);
        out.push(b'<' as u16);
        out.extend(tag.bytes().map(u16::from));
        if let (Some(attr), Some(v_units)) = (attr_name, attr_units.as_deref()) {
            out.push(b' ' as u16);
            out.extend(attr.bytes().map(u16::from));
            out.extend([b'=' as u16, b'"' as u16]);
            for &u in v_units {
                if u == b'"' as u16 {
                    out.extend(b"&quot;".iter().copied().map(u16::from));
                } else {
                    out.push(u);
                }
            }
            out.push(b'"' as u16);
        }
        out.push(b'>' as u16);
        out.extend_from_slice(&s_units);
        out.extend([b'<' as u16, b'/' as u16]);
        out.extend(tag.bytes().map(u16::from));
        out.push(b'>' as u16);
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let s = receiver_str(vm, this)?;
    let out = if let Some(attr) = attr_name {
        let v = attr_units
            .map(|u| String::from_utf16_lossy(&u))
            .unwrap_or_default();
        let escaped = v.replace('"', "&quot;");
        format!("<{tag} {attr}=\"{escaped}\">{s}</{tag}>")
    } else {
        format!("<{tag}>{s}</{tag}>")
    };
    vm.heap.alloc_string(out)
}

fn str_anchor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    create_html(vm, this, "a", Some("name"), val)
}

fn str_big(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "big", None, JsValue::undefined())
}

fn str_blink(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "blink", None, JsValue::undefined())
}

fn str_bold(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "b", None, JsValue::undefined())
}

fn str_fixed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "tt", None, JsValue::undefined())
}

fn str_fontcolor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    create_html(vm, this, "font", Some("color"), val)
}

fn str_fontsize(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    create_html(vm, this, "font", Some("size"), val)
}

fn str_italics(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "i", None, JsValue::undefined())
}

fn str_link(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    create_html(vm, this, "a", Some("href"), val)
}

fn str_small(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "small", None, JsValue::undefined())
}

fn str_strike(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "strike", None, JsValue::undefined())
}

fn str_sub(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "sub", None, JsValue::undefined())
}

fn str_sup(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    create_html(vm, this, "sup", None, JsValue::undefined())
}

fn lookup_symbol_split(vm: &mut Vm, sep: JsValue) -> EcmaResult<Option<JsValue>> {
    let Some(sh) = sep.as_handle() else {
        return Ok(None);
    };
    if !matches!(
        sh.kind(),
        HeapKind::Object
            | HeapKind::RegExp
            | HeapKind::Function
            | HeapKind::NativeFn
            | HeapKind::Proxy
    ) {
        return Ok(None);
    }
    let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() else {
        return Ok(None);
    };
    let Ok(sym) = vm.get_property(sym_ctor, "split") else {
        return Ok(None);
    };
    if !sym
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Ok(None);
    }
    let key = vm.to_property_key(sym).into_owned();
    let val = vm.get_property(sep, &key)?;
    if val.is_undefined() || val.is_null() {
        Ok(None)
    } else if is_callable(val) {
        Ok(Some(val))
    } else {
        Err(EcmaError::TypeError(
            "Symbol.split property is not callable".into(),
        ))
    }
}

pub(crate) fn str_split(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let sep_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let limit_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if unmodified(vm, sep_arg).is_some() {
        return super::date_symbol_regex::regexp_symbol_split(vm, sep_arg, &[this, limit_arg]);
    }
    if !sep_arg.is_undefined()
        && !sep_arg.is_null()
        && let Some(splitter) = lookup_symbol_split(vm, sep_arg)?
    {
        return vm.call_value(splitter, sep_arg, &[this, limit_arg]);
    }
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let lim: u32 = if limit_arg.is_undefined() {
        u32::MAX
    } else {
        let n = vm.to_number_checked(limit_arg)?;
        if !n.is_finite() || n == 0.0 {
            0
        } else {
            (n.trunc() as i64) as u32
        }
    };
    if sep_arg.is_undefined() {
        let items = if lim == 0 { Vec::new() } else { vec![this] };
        let h = vm.heap.alloc_array(items)?;
        return Ok(JsValue::from_handle(h));
    }
    let sep_val = {
        let prim = vm.to_primitive_hint(sep_arg, "string")?;
        if prim
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        }
        if let Some(h) = prim.as_handle().filter(|h| h.kind() == HeapKind::String) {
            JsValue::from_handle(h)
        } else {
            let s = vm.format_value(prim);
            vm.heap.alloc_string(s)?
        }
    };
    if lim == 0 {
        let h = vm.heap.alloc_array(Vec::new())?;
        return Ok(JsValue::from_handle(h));
    }
    vm.push_root(sep_val);
    let lim_usize = lim as usize;
    let this_h = string_handle(this)?;
    let sep_h = string_handle(sep_val)?;
    let (_, this_is_ascii) = string_len(vm, this_h)?;
    let (sep_u16_len, sep_is_ascii) = string_len(vm, sep_h)?;
    if this_is_ascii
        && sep_is_ascii
        && sep_u16_len == 1
        && let (Some(hay_s), Some(sep_s)) = (
            vm.heap.string_as_flat_str(this_h),
            vm.heap.string_as_flat_str(sep_h),
        )
    {
        let sep_b = sep_s.as_bytes()[0];
        let hay_b = hay_s.as_bytes();
        let hay_len = hay_b.len();
        let mut stack_ranges = [(0usize, 0usize); 16];
        let mut stack_len = 0usize;
        let mut heap_ranges: Option<Vec<(usize, usize)>> = None;
        let mut start = 0usize;
        let mut iters = 0usize;
        loop {
            if iters & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            iters += 1;
            let count = heap_ranges.as_ref().map_or(stack_len, Vec::len);
            if count >= lim_usize {
                break;
            }
            let found = hay_b[start..].iter().position(|&b| b == sep_b);
            let (end, next) = match found {
                Some(rel) => (start + rel, Some(start + rel + 1)),
                None => (hay_len, None),
            };
            if let Some(hr) = &mut heap_ranges {
                hr.push((start, end));
            } else if stack_len < stack_ranges.len() {
                stack_ranges[stack_len] = (start, end);
                stack_len += 1;
            } else {
                let mut hr = Vec::with_capacity(stack_ranges.len() * 2);
                hr.extend_from_slice(&stack_ranges);
                hr.push((start, end));
                heap_ranges = Some(hr);
            }
            match next {
                Some(n) => start = n,
                None => break,
            }
        }
        let ranges = match &heap_ranges {
            Some(hr) => hr.as_slice(),
            None => &stack_ranges[..stack_len],
        };
        if ranges.len() <= crate::heap::arena_store::INLINE_ARRAY_CAP {
            let mut single_bytes = [0u8; crate::heap::arena_store::INLINE_ARRAY_CAP];
            for (i, &(s, e)) in ranges.iter().enumerate() {
                if e.saturating_sub(s) == 1 {
                    single_bytes[i] = hay_b[s];
                }
            }
            let mark = vm.save_roots();
            let mut bits =
                [JsValue::undefined().to_bits(); crate::heap::arena_store::INLINE_ARRAY_CAP];
            let build_res = (|| -> EcmaResult<Handle> {
                for (i, &(s, e)) in ranges.iter().enumerate() {
                    let len = e.saturating_sub(s);
                    let val = if len == 0 {
                        vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle)?
                    } else if s == 0 && e == hay_len {
                        this
                    } else if len == 1 {
                        vm.get_or_alloc_ascii_char(single_bytes[i])?
                    } else {
                        vm.heap
                            .alloc_sliced_string(this_h, s, e)
                            .map(JsValue::from_handle)?
                    };
                    if val != this {
                        vm.push_root(val);
                    }
                    bits[i] = val.to_bits();
                }
                vm.heap.alloc_inline_array_bits(&bits[..ranges.len()])
            })();
            vm.restore_roots(mark);
            return build_res.map(JsValue::from_handle);
        }
        let mut vals = vm.rooted_vec_with_capacity(ranges.len());
        for &(s, e) in ranges {
            let len = e.saturating_sub(s);
            let part = if len == 0 {
                vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle)?
            } else if s == 0 && e == hay_len {
                this
            } else if len == 1
                && let Some(byte) = vm
                    .heap
                    .string_as_flat_str(this_h)
                    .and_then(|st| st.as_bytes().get(s).copied())
            {
                vm.get_or_alloc_ascii_char(byte)?
            } else {
                vm.heap
                    .alloc_sliced_string(this_h, s, e)
                    .map(JsValue::from_handle)?
            };
            vals.push(vm, part);
        }
        let items = vals.take(vm);
        let h = vm.heap.alloc_array(items)?;
        return Ok(JsValue::from_handle(h));
    }
    let mut vals = vm.rooted_vec_with_capacity(4);
    if !this_is_ascii || !sep_is_ascii {
        let units = vm.heap.collect_utf16_units(this_h);
        if sep_u16_len == 0 {
            for &u in units.iter().take(lim_usize) {
                let v = if u < 128 {
                    vm.get_or_alloc_ascii_char(u as u8)?
                } else {
                    JsValue::from_handle(vm.heap.alloc_utf16_string(&[u])?)
                };
                vals.push(vm, v);
            }
        } else {
            let sep_units = vm.heap.collect_utf16_units(sep_h);
            let mut pos = 0usize;
            let mut iters = 0usize;
            while vals.len(vm) < lim_usize {
                if iters & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                iters += 1;
                let tail = &units[pos..];
                let found = tail
                    .windows(sep_units.len())
                    .position(|w| w == sep_units.as_slice());
                let (end, next) = match found {
                    Some(i) => (pos + i, Some(pos + i + sep_units.len())),
                    None => (units.len(), None),
                };
                let part = JsValue::from_handle(vm.heap.alloc_utf16_string(&units[pos..end])?);
                vals.push(vm, part);
                match next {
                    Some(n) => pos = n,
                    None => break,
                }
            }
        }
        let items = vals.take(vm);
        let h = vm.heap.alloc_array(items)?;
        return Ok(JsValue::from_handle(h));
    }
    let sep = arg_str(vm, sep_val)?;
    let sep_len = arg_bytes(vm, &sep).len();
    let mut pos = 0usize;
    let mut iters = 0usize;
    while vals.len(vm) < lim_usize {
        if iters & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        iters += 1;
        // Borrow again on each turn: allocating a part can move string table entries.
        let (end, next) = {
            let (s, _) = receiver_bytes(vm, this)?;
            if sep_len == 0 {
                if pos >= s.len() {
                    break;
                }
                (pos + 1, Some(pos + 1))
            } else {
                let tail = s.get(pos..).unwrap_or_default();
                match find_bytes(tail, &arg_bytes(vm, &sep)) {
                    Some(i) => (pos + i, Some(pos + i + sep_len)),
                    None => (s.len(), None),
                }
            }
        };
        let part = alloc_substring(vm, this, pos, end)?;
        vals.push(vm, part);
        match next {
            Some(n) => pos = n,
            None => break,
        }
    }
    let items = vals.take(vm);
    let h = vm.heap.alloc_array(items)?;
    Ok(JsValue::from_handle(h))
}

/// Byte range of non-ASCII `s` after removing ECMAScript whitespace from the chosen ends.
fn trim_range(s: &str, start: bool, end: bool) -> (usize, usize) {
    let ws = crate::lexer::is_js_whitespace;
    let t = match (start, end) {
        (true, true) => s.trim_start_matches(ws).trim_end_matches(ws),
        (true, false) => s.trim_start_matches(ws),
        (false, true) => s.trim_end_matches(ws),
        (false, false) => s,
    };
    let lo = t.as_ptr() as usize - s.as_ptr() as usize;
    (lo, lo + t.len())
}

pub(crate) fn str_trim(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    trim_string(vm, this, true, true)
}

fn trim_string(vm: &mut Vm, this: JsValue, start: bool, end: bool) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    if let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::String)
        && let Some(s) = vm.heap.string_as_flat_str(h)
        && s.is_ascii()
        && !vm.heap.string_has_lone_surrogate(h)
    {
        let bytes = s.as_bytes();
        let is_ws = |b: u8| b <= 0x20 && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
        let lo = if start {
            bytes.iter().position(|&b| !is_ws(b)).unwrap_or(bytes.len())
        } else {
            0
        };
        let hi = if end {
            bytes.iter().rposition(|&b| !is_ws(b)).map_or(lo, |i| i + 1)
        } else {
            bytes.len()
        };
        if lo == 0 && hi == bytes.len() {
            return Ok(this);
        }
        return vm
            .heap
            .alloc_sliced_string(h, lo, hi)
            .map(JsValue::from_handle);
    }
    let (lo, hi) = {
        let (bytes, is_ascii) = receiver_bytes(vm, this)?;
        if is_ascii {
            let ws = |b: &u8| matches!(*b, 0x09..=0x0D | 0x20);
            let lo = if start {
                bytes.iter().position(|b| !ws(b)).unwrap_or(bytes.len())
            } else {
                0
            };
            let hi = if end {
                bytes.iter().rposition(|b| !ws(b)).map_or(lo, |i| i + 1)
            } else {
                bytes.len()
            };
            (lo, hi)
        } else {
            let (s, _) = receiver_str_info(vm, this)?;
            trim_range(&s, start, end)
        }
    };
    alloc_substring(vm, this, lo, hi)
}

pub(crate) fn str_to_lower(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    convert_case(vm, this, false)
}

fn str_to_upper(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    convert_case(vm, this, true)
}

fn has_lone_surrogate_u16(units: &[u16]) -> bool {
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if crate::heap::is_high_surrogate(u) {
            if i + 1 < units.len() && crate::heap::is_low_surrogate(units[i + 1]) {
                i += 2;
                continue;
            }
            return true;
        }
        if crate::heap::is_low_surrogate(u) {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn value_has_lone_surrogate(vm: &Vm, val: JsValue) -> bool {
    val.as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .is_some_and(|h| vm.heap.string_has_lone_surrogate(h))
}

fn map_utf16_scalar_chunks(units: &[u16], map_fn: impl Fn(&str) -> String) -> Vec<u16> {
    let mut out = Vec::with_capacity(units.len());
    let mut chunk = Vec::new();
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if crate::heap::is_high_surrogate(u) {
            if i + 1 < units.len() && crate::heap::is_low_surrogate(units[i + 1]) {
                chunk.push(u);
                chunk.push(units[i + 1]);
                i += 2;
                continue;
            }
            if !chunk.is_empty() {
                let mapped = map_fn(&String::from_utf16_lossy(&chunk));
                out.extend(mapped.encode_utf16());
                chunk.clear();
            }
            out.push(u);
            i += 1;
        } else if crate::heap::is_low_surrogate(u) {
            if !chunk.is_empty() {
                let mapped = map_fn(&String::from_utf16_lossy(&chunk));
                out.extend(mapped.encode_utf16());
                chunk.clear();
            }
            out.push(u);
            i += 1;
        } else {
            chunk.push(u);
            i += 1;
        }
    }
    if !chunk.is_empty() {
        let mapped = map_fn(&String::from_utf16_lossy(&chunk));
        out.extend(mapped.encode_utf16());
    }
    out
}

fn escape_lone_surrogates_for_regexp(units: &[u16]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(units.len());
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if crate::heap::is_high_surrogate(u) {
            if i + 1 < units.len() && crate::heap::is_low_surrogate(units[i + 1]) {
                let hi = u as u32 - 0xD800;
                let lo = units[i + 1] as u32 - 0xDC00;
                if let Some(ch) = char::from_u32(0x10000 + ((hi << 10) | lo)) {
                    out.push(ch);
                }
                i += 2;
                continue;
            }
            let _ = write!(out, "\\u{u:04x}");
            i += 1;
        } else if crate::heap::is_low_surrogate(u) {
            let _ = write!(out, "\\u{u:04x}");
            i += 1;
        } else if let Some(ch) = char::from_u32(u as u32) {
            out.push(ch);
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

fn convert_case(vm: &mut Vm, this: JsValue, upper: bool) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    let this_h = string_handle(this)?;
    if let Some(s) = vm.heap.string_as_flat_str(this_h)
        && s.is_ascii()
        && !vm.heap.string_has_lone_surrogate(this_h)
    {
        let bytes = s.as_bytes();
        let needs_convert = if upper {
            bytes.iter().any(|&b| b.is_ascii_lowercase())
        } else {
            bytes.iter().any(|&b| b.is_ascii_uppercase())
        };
        if !needs_convert {
            return Ok(this);
        }
        if bytes.len() <= 32 {
            let mut buf = [0u8; 32];
            let len = bytes.len();
            buf[..len].copy_from_slice(bytes);
            if upper {
                buf[..len].make_ascii_uppercase();
            } else {
                buf[..len].make_ascii_lowercase();
            }
            return vm
                .heap
                .alloc_inline_ascii(&buf[..len])
                .map(JsValue::from_handle);
        }
    }
    if vm.heap.string_has_lone_surrogate(this_h) {
        let units = vm.heap.collect_utf16_units(this_h);
        let out = map_utf16_scalar_chunks(&units, |chunk| {
            if upper {
                chunk.to_uppercase()
            } else {
                chunk.to_lowercase()
            }
        });
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let (len, is_ascii) = {
        let (bytes, is_ascii) = receiver_bytes(vm, this)?;
        (bytes.len(), is_ascii)
    };
    if is_ascii && len <= INLINE {
        let mut buf = [0u8; INLINE];
        let changed = {
            let (bytes, _) = receiver_bytes(vm, this)?;
            buf[..len].copy_from_slice(&bytes);
            if upper {
                buf[..len].make_ascii_uppercase();
            } else {
                buf[..len].make_ascii_lowercase();
            }
            buf[..len] != *bytes
        };
        return if changed {
            alloc_short(vm, &buf[..len])
        } else {
            Ok(this)
        };
    }
    let out = {
        let (s, _) = receiver_str_info(vm, this)?;
        if is_ascii {
            SmallStrBuf::Heap(if upper {
                s.to_ascii_uppercase()
            } else {
                s.to_ascii_lowercase()
            })
        } else if len <= INLINE && (upper || !s.contains('\u{3A3}')) {
            // Only capital sigma maps by context, so other text maps one character at a time.
            let mut out = SmallStrBuf::new();
            let mut enc = [0u8; 4];
            for c in s.chars() {
                if upper {
                    for m in c.to_uppercase() {
                        out.push_str(m.encode_utf8(&mut enc));
                    }
                } else {
                    for m in c.to_lowercase() {
                        out.push_str(m.encode_utf8(&mut enc));
                    }
                }
            }
            out
        } else {
            SmallStrBuf::Heap(if upper {
                s.to_uppercase()
            } else {
                s.to_lowercase()
            })
        }
    };
    out.alloc_in(&mut vm.heap)
}

/// Buckets a character's Unicode `Canonical_Combining_Class` for SpecialCasing
/// context checks: `230` for Above, `1` for any other non-zero combining class,
/// and `0` for starters.
fn combining_class_bucket(c: char) -> u8 {
    match c {
        '\u{0300}'..='\u{0314}'
        | '\u{033D}'..='\u{0344}'
        | '\u{0346}'
        | '\u{034A}'..='\u{034C}'
        | '\u{0350}'..='\u{0352}'
        | '\u{0357}'
        | '\u{035B}'
        | '\u{0363}'..='\u{036F}'
        | '\u{0483}'..='\u{0487}'
        | '\u{1DC0}'..='\u{1DC9}'
        | '\u{1DCB}'..='\u{1DCC}'
        | '\u{1DD1}'..='\u{1DF5}'
        | '\u{1DFC}'
        | '\u{20D0}'..='\u{20DC}'
        | '\u{20E1}'
        | '\u{20E7}'
        | '\u{20E9}'
        | '\u{20F0}'
        | '\u{FE20}'..='\u{FE26}'
        | '\u{1D185}'..='\u{1D189}'
        | '\u{1D1AA}'..='\u{1D1AD}' => 230,
        '\u{0315}'..='\u{033C}'
        | '\u{0345}'
        | '\u{0347}'..='\u{0349}'
        | '\u{034D}'..='\u{034F}'
        | '\u{0353}'..='\u{0356}'
        | '\u{0358}'..='\u{035A}'
        | '\u{035C}'..='\u{0362}'
        | '\u{101FD}'
        | '\u{1D17B}'..='\u{1D182}'
        | '\u{1D18A}'..='\u{1D18B}' => 1,
        _ => 0,
    }
}

fn is_soft_dotted(c: char) -> bool {
    matches!(
        c,
        '\u{0069}'
            | '\u{006A}'
            | '\u{012F}'
            | '\u{0249}'
            | '\u{0268}'
            | '\u{029D}'
            | '\u{02B2}'
            | '\u{03F3}'
            | '\u{0456}'
            | '\u{0458}'
            | '\u{1D62}'
            | '\u{1D96}'
            | '\u{1DA4}'
            | '\u{1DA8}'
            | '\u{1E2D}'
            | '\u{1ECB}'
            | '\u{2071}'
            | '\u{2148}'
            | '\u{2149}'
            | '\u{2C7C}'
            | '\u{1D422}'
            | '\u{1D423}'
            | '\u{1D456}'
            | '\u{1D457}'
            | '\u{1D48A}'
            | '\u{1D48B}'
            | '\u{1D4BE}'
            | '\u{1D4BF}'
            | '\u{1D4F2}'
            | '\u{1D4F3}'
            | '\u{1D526}'
            | '\u{1D527}'
            | '\u{1D55A}'
            | '\u{1D55B}'
            | '\u{1D58E}'
            | '\u{1D58F}'
            | '\u{1D5C2}'
            | '\u{1D5C3}'
            | '\u{1D5F6}'
            | '\u{1D5F7}'
            | '\u{1D62A}'
            | '\u{1D62B}'
            | '\u{1D65E}'
            | '\u{1D65F}'
            | '\u{1D692}'
            | '\u{1D693}'
    )
}

fn has_more_above(chars: &[char], idx: usize) -> bool {
    for &c in &chars[idx + 1..] {
        match combining_class_bucket(c) {
            230 => return true,
            0 => return false,
            _ => {}
        }
    }
    false
}

fn is_before_dot(chars: &[char], idx: usize) -> bool {
    for &c in &chars[idx + 1..] {
        if c == '\u{0307}' {
            return true;
        }
        if matches!(combining_class_bucket(c), 0 | 230) {
            return false;
        }
    }
    false
}

fn is_after_i(chars: &[char], idx: usize) -> bool {
    for &c in chars[..idx].iter().rev() {
        if c == 'I' {
            return true;
        }
        if matches!(combining_class_bucket(c), 0 | 230) {
            return false;
        }
    }
    false
}

fn is_after_soft_dotted(chars: &[char], idx: usize) -> bool {
    for &c in chars[..idx].iter().rev() {
        if is_soft_dotted(c) {
            return true;
        }
        if matches!(combining_class_bucket(c), 0 | 230) {
            return false;
        }
    }
    false
}

fn to_locale_lower_str(s: &str, lang: &str) -> String {
    match lang {
        "tr" | "az" => {
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::with_capacity(s.len());
            for (idx, &c) in chars.iter().enumerate() {
                match c {
                    '\u{0130}' => out.push('i'),
                    '\u{0307}' if is_after_i(&chars, idx) => {}
                    'I' if is_before_dot(&chars, idx) => out.push('i'),
                    'I' => out.push('\u{0131}'),
                    _ => {
                        for lc in c.to_lowercase() {
                            out.push(lc);
                        }
                    }
                }
            }
            out
        }
        "lt" => {
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::with_capacity(s.len());
            for (idx, &c) in chars.iter().enumerate() {
                match c {
                    '\u{00CC}' => out.push_str("i\u{0307}\u{0300}"),
                    '\u{00CD}' => out.push_str("i\u{0307}\u{0301}"),
                    '\u{0128}' => out.push_str("i\u{0307}\u{0303}"),
                    'I' if has_more_above(&chars, idx) => out.push_str("i\u{0307}"),
                    'J' if has_more_above(&chars, idx) => out.push_str("j\u{0307}"),
                    '\u{012E}' if has_more_above(&chars, idx) => out.push_str("\u{012F}\u{0307}"),
                    _ => {
                        for lc in c.to_lowercase() {
                            out.push(lc);
                        }
                    }
                }
            }
            out
        }
        _ => s.to_lowercase(),
    }
}

fn to_locale_upper_str(s: &str, lang: &str) -> String {
    match lang {
        "tr" | "az" => {
            let mut out = String::with_capacity(s.len());
            for c in s.chars() {
                if c == 'i' {
                    out.push('\u{0130}');
                } else {
                    for uc in c.to_uppercase() {
                        out.push(uc);
                    }
                }
            }
            out
        }
        "lt" => {
            let chars: Vec<char> = s.chars().collect();
            let mut out = String::with_capacity(s.len());
            for (idx, &c) in chars.iter().enumerate() {
                if c == '\u{0307}' && is_after_soft_dotted(&chars, idx) {
                    continue;
                }
                for uc in c.to_uppercase() {
                    out.push(uc);
                }
            }
            out
        }
        _ => s.to_uppercase(),
    }
}

fn str_to_locale_lower(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
    let requested = crate::builtins::intl::parse_requested_locales(vm, locales)?;
    let lang = requested
        .first()
        .and_then(|tag| tag.split('-').next())
        .unwrap_or("und");
    let this_h = string_handle(this)?;
    if vm.heap.string_has_lone_surrogate(this_h) {
        let units = vm.heap.collect_utf16_units(this_h);
        let out = map_utf16_scalar_chunks(&units, |chunk| to_locale_lower_str(chunk, lang));
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let out = {
        let (s, _) = receiver_str_info(vm, this)?;
        to_locale_lower_str(&s, lang)
    };
    vm.heap.alloc_string(out)
}

fn str_to_locale_upper(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
    let requested = crate::builtins::intl::parse_requested_locales(vm, locales)?;
    let lang = requested
        .first()
        .and_then(|tag| tag.split('-').next())
        .unwrap_or("und");
    let this_h = string_handle(this)?;
    if vm.heap.string_has_lone_surrogate(this_h) {
        let units = vm.heap.collect_utf16_units(this_h);
        let out = map_utf16_scalar_chunks(&units, |chunk| to_locale_upper_str(chunk, lang));
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let out = {
        let (s, _) = receiver_str_info(vm, this)?;
        to_locale_upper_str(&s, lang)
    };
    vm.heap.alloc_string(out)
}

fn str_locale_compare(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_str = require_string_this(vm, this)?;
    vm.push_root(this_str);
    let that = args.first().copied().unwrap_or_else(JsValue::undefined);
    let locales = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let options = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let this_h = string_handle(this_str)?;
    if locales.is_undefined()
        && options.is_undefined()
        && let Some(that_h) = that.as_handle()
        && that_h.kind() == HeapKind::String
        && let (Some((a, a_ascii)), Some((b, b_ascii))) = (
            vm.heap.get_string_info(this_h),
            vm.heap.get_string_info(that_h),
        )
    {
        return Ok(JsValue::from_int(
            crate::builtins::intl::compare_default_strings(&a, a_ascii, &b, b_ascii),
        ));
    }
    let (that_units, that_is_ascii) = to_utf16_units_checked(vm, that)?;
    let this_lone = vm.heap.string_has_lone_surrogate(this_h);
    let that_lone = !that_is_ascii && crate::heap::has_lone_surrogate_u16(&that_units);
    if this_lone || that_lone {
        let this_units = vm.heap.collect_utf16_units(this_h);
        let ord = match this_units.cmp(&that_units) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        return Ok(JsValue::from_int(ord));
    }
    let that_str = String::from_utf16_lossy(&that_units);
    let s = receiver_str_info(vm, this_str)?.0.into_owned();
    crate::builtins::intl::compare_locale(vm, &s, &that_str, locales, options)
}

#[inline]
fn clamp_to_len(n: f64, len: usize) -> usize {
    if n.is_nan() || n <= 0.0 {
        0
    } else if n.is_infinite() || n >= len as f64 {
        len
    } else {
        n.trunc() as usize
    }
}

fn is_regexp_arg(vm: &mut Vm, val: JsValue) -> EcmaResult<bool> {
    let Some(h) = val.as_handle() else {
        return Ok(false);
    };
    if !matches!(
        h.kind(),
        HeapKind::Object
            | HeapKind::Array
            | HeapKind::RegExp
            | HeapKind::Function
            | HeapKind::NativeFn
    ) {
        return Ok(false);
    }
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(sym) = vm.get_property(sym_ctor, "match")
        && sym
            .as_handle()
            .is_some_and(|sh| sh.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(sym).into_owned();
        let matcher = vm.get_property(val, &key)?;
        if !matcher.is_undefined() {
            return Ok(vm.is_truthy(matcher));
        }
    }
    Ok(h.kind() == HeapKind::RegExp)
}

fn to_utf16_units_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<(Vec<u16>, bool)> {
    let prim = vm.to_primitive_hint(val, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    if let Some(h) = prim.as_handle().filter(|h| h.kind() == HeapKind::String) {
        let is_ascii = vm.heap.string_is_ascii(h);
        return Ok((vm.heap.collect_utf16_units(h), is_ascii));
    }
    let s = vm.format_value(prim);
    let is_ascii = s.is_ascii();
    Ok((s.encode_utf16().collect(), is_ascii))
}

fn find_u16_subslice(haystack: &[u16], needle: &[u16]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind_u16_subslice(haystack: &[u16], needle: &[u16]) -> Option<usize> {
    if needle.is_empty() {
        return Some(haystack.len());
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn str_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    if is_regexp_arg(vm, search)? {
        return Err(EcmaError::TypeError(
            "First argument to String.prototype.includes must not be a regular expression".into(),
        ));
    }
    let this_h = string_handle(this)?;
    let (this_len, this_is_ascii) = string_len(vm, this_h)?;
    let pos_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (needle_units, needle_is_ascii) = to_utf16_units_checked(vm, search)?;
    let raw_pos = if pos_arg.is_undefined() {
        0.0
    } else {
        vm.to_number_checked(pos_arg)?
    };
    let pos = clamp_to_len(raw_pos, this_len);
    if !this_is_ascii || !needle_is_ascii {
        let hay = vm.heap.collect_utf16_units(this_h);
        return Ok(JsValue::from_bool(
            find_u16_subslice(&hay[pos..], &needle_units).is_some(),
        ));
    }
    let needle_bytes: Vec<u8> = needle_units.iter().map(|&u| u as u8).collect();
    let (s, _) = receiver_bytes(vm, this)?;
    let tail = s.get(pos..).unwrap_or_default();
    Ok(JsValue::from_bool(
        find_bytes(tail, &needle_bytes).is_some(),
    ))
}

fn is_callable(val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn))
}

enum SmallStrBuf {
    Inline {
        buf: [u8; crate::heap::INLINE_STR_MAX_BYTES],
        len: usize,
    },
    Heap(String),
}

impl SmallStrBuf {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            buf: [0u8; crate::heap::INLINE_STR_MAX_BYTES],
            len: 0,
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        match self {
            Self::Inline { buf, len } => {
                let new_len = *len + s.len();
                if new_len <= crate::heap::INLINE_STR_MAX_BYTES {
                    buf[*len..new_len].copy_from_slice(s.as_bytes());
                    *len = new_len;
                } else {
                    let mut heap = String::with_capacity(new_len.max(32));
                    if let Ok(prefix) = std::str::from_utf8(&buf[..*len]) {
                        heap.push_str(prefix);
                    }
                    heap.push_str(s);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(heap) => heap.push_str(s),
        }
    }

    #[inline]
    fn alloc_in(self, heap: &mut crate::heap::Heap) -> EcmaResult<JsValue> {
        match self {
            Self::Inline { buf, len } => {
                let s = std::str::from_utf8(&buf[..len])
                    .map_err(|_| EcmaError::RangeError("Invalid UTF-8 string".into()))?;
                heap.alloc_str(s).map(JsValue::from_handle)
            }
            Self::Heap(s) => {
                if s.len() <= crate::heap::INLINE_STR_MAX_BYTES {
                    heap.alloc_str(&s).map(JsValue::from_handle)
                } else {
                    heap.alloc_string(s)
                }
            }
        }
    }
}

pub(crate) fn lookup_symbol_replace(vm: &mut Vm, search: JsValue) -> Option<JsValue> {
    let sh = search.as_handle()?;
    let kind = sh.kind();
    if !matches!(
        kind,
        HeapKind::Object | HeapKind::RegExp | HeapKind::Function
    ) {
        return None;
    }
    if kind == HeapKind::RegExp {
        let has_own_props = vm.array_props_len > 0 && vm.array_props.contains_key(&sh);
        let is_default_proto =
            vm.effective_builtin_proto(sh, vm.cur_realm.regexp_proto) == vm.cur_realm.regexp_proto;
        let rp_ver = vm
            .cur_realm
            .regexp_proto
            .map(|rp| vm.validity_cell_for(rp).version())
            .unwrap_or(0);
        if !has_own_props
            && is_default_proto
            && rp_ver != 0
            && vm.cur_realm.regexp_proto_replace_ver == rp_ver
            && !vm.cur_realm.regexp_proto_has_custom_replace
        {
            return None;
        }
        let key = vm.symbol_replace_key.clone()?;
        if rp_ver == 0 || vm.cur_realm.regexp_proto_replace_ver != rp_ver {
            let default_sym_replace =
                vm.cur_realm.builtin_fn_bits[crate::ic::BuiltinId::RegExpSymbolReplace.index()];
            let default_exec =
                vm.cur_realm.builtin_fn_bits[crate::ic::BuiltinId::RegExpExec.index()];
            let is_default = vm
                .cur_realm
                .regexp_proto
                .and_then(|proto| {
                    let proto_val = JsValue::from_handle(proto);
                    let sym_rep = vm.get_property(proto_val, &key).ok()?;
                    let exec_fn = vm.get_property(proto_val, "exec").ok()?;
                    Some(
                        default_sym_replace != 0
                            && sym_rep.to_bits() == default_sym_replace
                            && default_exec != 0
                            && exec_fn.to_bits() == default_exec,
                    )
                })
                .unwrap_or(false);
            vm.cur_realm.regexp_proto_has_custom_replace = !is_default;
            vm.cur_realm.regexp_proto_replace_ver = rp_ver;
        }
        if !has_own_props && is_default_proto && !vm.cur_realm.regexp_proto_has_custom_replace {
            return None;
        }
        let val = vm.get_property(search, &key).ok()?;
        return if is_callable(val) { Some(val) } else { None };
    }
    let key = vm.symbol_replace_key.clone()?;
    let val = vm.get_property(search, &key).ok()?;
    if is_callable(val) { Some(val) } else { None }
}

fn lookup_symbol_method(
    vm: &mut Vm,
    target: JsValue,
    symbol_name: &str,
) -> EcmaResult<Option<JsValue>> {
    let Some(sh) = target.as_handle() else {
        return Ok(None);
    };
    if matches!(
        sh.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(None);
    }
    let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() else {
        return Ok(None);
    };
    let Ok(sym) = vm.get_property(sym_ctor, symbol_name) else {
        return Ok(None);
    };
    if !sym
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Ok(None);
    }
    let key = vm.to_property_key(sym).into_owned();
    let val = vm.get_property(target, &key)?;
    if val.is_undefined() || val.is_null() {
        Ok(None)
    } else if is_callable(val) {
        Ok(Some(val))
    } else {
        Err(EcmaError::TypeError(format!(
            "Symbol.{symbol_name} property is not callable"
        )))
    }
}

fn attach_match_meta(
    vm: &mut Vm,
    arr_handle: Handle,
    index: i32,
    input: JsValue,
) -> EcmaResult<()> {
    let bag = vm.resolve_prop_target(arr_handle)?;
    let desc = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        true, true, true,
    ));
    let _ =
        vm.heap
            .define_property(bag, "index", JsValue::from_int(index), desc, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(bag, "input", input, desc, &mut vm.shapes)?;
    Ok(())
}

pub(crate) fn str_replace(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    let rep_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !search.is_undefined() && !search.is_null() {
        let is_regexp = search
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::RegExp);
        if is_regexp {
            if let Some(replacer_fn) = lookup_symbol_replace(vm, search) {
                return vm.call_value(replacer_fn, search, &[this, rep_arg]);
            }
        } else if let Some(replacer_fn) = lookup_symbol_method(vm, search, "replace")? {
            return vm.call_value(replacer_fn, search, &[this, rep_arg]);
        }
    }
    str_replace_plain(vm, this, search, rep_arg)
}

#[inline(always)]
fn call_str_cb(
    vm: &mut Vm,
    cb: JsValue,
    #[cfg(feature = "jit")] fast_cb: &mut Option<Box<crate::vm::FastJsComparator>>,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    #[cfg(feature = "jit")]
    if let Some(fast) = fast_cb.as_deref_mut() {
        return vm.call_fast_callback(fast, cb, args);
    }
    vm.call_value(cb, JsValue::undefined(), args)
}

pub(crate) fn str_replace_plain(
    vm: &mut Vm,
    this: JsValue,
    search: JsValue,
    rep_arg: JsValue,
) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let receiver_handle = this
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
    if search
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::RegExp)
    {
        return super::date_symbol_regex::regexp_symbol_replace(vm, search, &[this, rep_arg]);
    }
    if vm.heap.string_has_lone_surrogate(receiver_handle)
        || value_has_lone_surrogate(vm, search)
        || (!is_callable(rep_arg) && value_has_lone_surrogate(vm, rep_arg))
    {
        return str_replace_plain_utf16(vm, this, receiver_handle, search, rep_arg);
    }
    if is_callable(rep_arg) {
        let search_is_str = search
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::String);
        let owned_needle = if search_is_str {
            None
        } else {
            Some(to_string_checked(vm, search)?)
        };
        let fast_match = if let (None, Some(sh)) = (
            owned_needle.as_ref(),
            search.as_handle().filter(|h| h.kind() == HeapKind::String),
        ) {
            if let (Some(s_str), Some(n_str)) = (
                vm.heap.string_as_flat_str(receiver_handle),
                vm.heap.string_as_flat_str(sh),
            ) {
                let sb = s_str.as_bytes();
                let nb = n_str.as_bytes();
                let s_ascii = vm.heap.string_is_ascii(receiver_handle);
                Some(find_bytes(sb, nb).map(|pos| {
                    let char_idx = if s_ascii {
                        pos
                    } else {
                        std::str::from_utf8(&sb[..pos]).map_or(pos, |prefix| prefix.chars().count())
                    } as i32;
                    (pos, nb.len(), char_idx)
                }))
            } else {
                None
            }
        } else {
            None
        };
        let match_info: Option<(usize, usize, i32)> = match fast_match {
            Some(info) => info,
            None => {
                let (s, is_ascii) = receiver_str_info(vm, this)?;
                let needle_cow = if owned_needle.is_none() {
                    vm.heap.as_str(search)
                } else {
                    None
                };
                let needle = owned_needle
                    .as_deref()
                    .or(needle_cow.as_deref())
                    .unwrap_or("");
                s.find(needle).map(|pos| {
                    let char_idx = if is_ascii {
                        pos
                    } else {
                        s[..pos].chars().count()
                    } as i32;
                    (pos, needle.len(), char_idx)
                })
            }
        };
        let Some((pos, needle_len, char_idx)) = match_info else {
            return Ok(this);
        };
        let m_val = if let Some(n) = owned_needle {
            vm.heap.alloc_string(n)?
        } else {
            search
        };
        let call_args = [m_val, JsValue::from_int(char_idx), this];
        let res = vm.with_temp_roots(&[this, rep_arg, m_val], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(rep_arg, JsValue::undefined(), 3, 4);
            let out = call_str_cb(
                vm,
                rep_arg,
                #[cfg(feature = "jit")]
                &mut fast_cb,
                &call_args,
            );
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            out
        })?;
        if res == m_val {
            return Ok(this);
        }
        if value_has_lone_surrogate(vm, res) {
            let (rep_u16, _) = to_utf16_units_checked(vm, res)?;
            let (s, _) = receiver_str_info(vm, this)?;
            let mut out = Vec::with_capacity(s.len() + rep_u16.len());
            out.extend(s[..pos].encode_utf16());
            out.extend_from_slice(&rep_u16);
            out.extend(s[pos + needle_len..].encode_utf16());
            return vm
                .heap
                .alloc_utf16_string_vec(out)
                .map(JsValue::from_handle);
        }
        let rep_is_str = res
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::String);
        let owned_rep = if rep_is_str {
            None
        } else {
            Some(to_string_checked(vm, res)?)
        };
        let out: SmallStrBuf = {
            let (s, _) = receiver_str_info(vm, this)?;
            let rep_cow = if owned_rep.is_none() {
                vm.heap.as_str(res)
            } else {
                None
            };
            let rep_str = owned_rep.as_deref().or(rep_cow.as_deref()).unwrap_or("");
            let new_len = (s.len() - needle_len).saturating_add(rep_str.len());
            if new_len <= crate::heap::INLINE_STR_MAX_BYTES {
                let mut buf = SmallStrBuf::new();
                buf.push_str(&s[..pos]);
                buf.push_str(rep_str);
                buf.push_str(&s[pos + needle_len..]);
                buf
            } else {
                let mut buf = String::with_capacity(new_len);
                buf.push_str(&s[..pos]);
                buf.push_str(rep_str);
                buf.push_str(&s[pos + needle_len..]);
                SmallStrBuf::Heap(buf)
            }
        };
        return out.alloc_in(&mut vm.heap);
    }
    let search_is_str = search
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::String);
    let rep_is_str = rep_arg
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::String);
    let owned_needle = if search_is_str {
        None
    } else {
        Some(to_string_checked(vm, search)?)
    };
    let owned_rep = if rep_is_str {
        None
    } else {
        Some(to_string_checked(vm, rep_arg)?)
    };
    let max_len = vm.heap.max_heap_bytes();
    if owned_needle.is_none()
        && owned_rep.is_none()
        && let (Some(sh), Some(rh)) = (search.as_handle(), rep_arg.as_handle())
    {
        match replace_literal_inline(&vm.heap, receiver_handle, sh, rh) {
            Some(LiteralReplace::Unchanged) => return Ok(this),
            Some(LiteralReplace::Inline(buf, len, ..)) => return alloc_short(vm, &buf[..len]),
            None => {}
        }
    }
    let out: EcmaResult<Option<SmallStrBuf>> = (|| {
        let (s, _) = receiver_str_info(vm, this)?;
        let needle_cow = if owned_needle.is_none() {
            vm.heap.as_str(search)
        } else {
            None
        };
        let rep_cow = if owned_rep.is_none() {
            vm.heap.as_str(rep_arg)
        } else {
            None
        };
        let needle: &str = owned_needle
            .as_deref()
            .or(needle_cow.as_deref())
            .unwrap_or("");
        let replacement: &str = owned_rep.as_deref().or(rep_cow.as_deref()).unwrap_or("");
        match s.find(needle) {
            None => Ok(None),
            Some(pos) => {
                let new_len = (s.len() - needle.len()).saturating_add(replacement.len());
                if new_len > max_len && !replacement.contains('$') {
                    Err(EcmaError::RangeError("Invalid string length".into()))
                } else if new_len <= crate::heap::INLINE_STR_MAX_BYTES && !replacement.contains('$')
                {
                    let mut buf = SmallStrBuf::new();
                    buf.push_str(&s[..pos]);
                    buf.push_str(replacement);
                    buf.push_str(&s[pos + needle.len()..]);
                    Ok(Some(buf))
                } else {
                    let mut buf = String::with_capacity(new_len);
                    buf.push_str(&s[..pos]);
                    expand_replacement(
                        &mut buf,
                        replacement,
                        &s,
                        &[Some((pos, pos + needle.len()))],
                        None,
                        max_len,
                    )?;
                    buf.push_str(&s[pos + needle.len()..]);
                    Ok(Some(SmallStrBuf::Heap(buf)))
                }
            }
        }
    })();
    let out = out?;
    match out {
        Some(buf) => buf.alloc_in(&mut vm.heap),
        None => Ok(this),
    }
}

fn is_regexp_value(vm: &mut Vm, target: JsValue) -> EcmaResult<bool> {
    let Some(h) = target.as_handle() else {
        return Ok(false);
    };
    if matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(false);
    }
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(sym) = vm.get_property(sym_ctor, "match")
        && sym
            .as_handle()
            .is_some_and(|sh| sh.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(sym).into_owned();
        let matcher = vm.get_property(target, &key)?;
        if !matcher.is_undefined() {
            return Ok(vm.is_truthy(matcher));
        }
    }
    Ok(target
        .as_handle()
        .is_some_and(|h| vm.heap.regexp(h).is_some()))
}

fn check_regexp_global_flags(vm: &mut Vm, target: JsValue, method_name: &str) -> EcmaResult<()> {
    let flags = vm.get_property(target, "flags")?;
    if flags.is_null() || flags.is_undefined() {
        return Err(EcmaError::TypeError(format!(
            "String.prototype.{method_name} called with a RegExp with null/undefined flags"
        )));
    }
    let flags_str = to_string_checked(vm, flags)?;
    if !flags_str.contains('g') {
        return Err(EcmaError::TypeError(format!(
            "String.prototype.{method_name} called with a non-global RegExp"
        )));
    }
    Ok(())
}

fn str_is_well_formed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let prim = vm.to_primitive_hint(this, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let well_formed = match prim.as_handle().filter(|h| h.kind() == HeapKind::String) {
        Some(h) => !vm.heap.string_has_lone_surrogate(h),
        None => true,
    };
    Ok(JsValue::from_bool(well_formed))
}

fn str_to_well_formed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let prim = vm.to_primitive_hint(this, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let s = vm.format_value(prim);
    vm.heap.alloc_string(s)
}

fn str_replace_plain_utf16(
    vm: &mut Vm,
    this: JsValue,
    receiver_handle: Handle,
    search: JsValue,
    rep_arg: JsValue,
) -> EcmaResult<JsValue> {
    let hay = vm.heap.collect_utf16_units(receiver_handle);
    let (needle, _) = to_utf16_units_checked(vm, search)?;
    if is_callable(rep_arg) {
        let Some(pos) = find_u16_subslice(&hay, &needle) else {
            return Ok(this);
        };
        let m_val = if search
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::String)
        {
            search
        } else {
            vm.heap
                .alloc_utf16_string(&needle)
                .map(JsValue::from_handle)?
        };
        let call_args = [m_val, JsValue::from_int(pos as i32), this];
        let res = vm.with_temp_roots(&[this, rep_arg, m_val], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(rep_arg, JsValue::undefined(), 3, 4);
            let out = call_str_cb(
                vm,
                rep_arg,
                #[cfg(feature = "jit")]
                &mut fast_cb,
                &call_args,
            );
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            out
        })?;
        if res == m_val {
            return Ok(this);
        }
        let (rep_u16, _) = to_utf16_units_checked(vm, res)?;
        let mut out = Vec::with_capacity((hay.len() - needle.len()).saturating_add(rep_u16.len()));
        out.extend_from_slice(&hay[..pos]);
        out.extend_from_slice(&rep_u16);
        out.extend_from_slice(&hay[pos + needle.len()..]);
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let (rep_u16, _) = to_utf16_units_checked(vm, rep_arg)?;
    let Some(pos) = find_u16_subslice(&hay, &needle) else {
        return Ok(this);
    };
    let max_len = vm.heap.max_heap_bytes();
    let new_len = (hay.len() - needle.len()).saturating_add(rep_u16.len());
    if new_len > max_len && !rep_u16.contains(&(b'$' as u16)) {
        return Err(EcmaError::RangeError("Invalid string length".into()));
    }
    let mut out = Vec::with_capacity(new_len);
    out.extend_from_slice(&hay[..pos]);
    expand_replacement_utf16(
        &mut out,
        &rep_u16,
        None,
        false,
        false,
        &hay,
        &[Some((pos, pos + needle.len()))],
        None,
        max_len,
    )?;
    out.extend_from_slice(&hay[pos + needle.len()..]);
    vm.heap
        .alloc_utf16_string_vec(out)
        .map(JsValue::from_handle)
}

fn str_replace_all_utf16(
    vm: &mut Vm,
    this: JsValue,
    this_h: Handle,
    search: JsValue,
    rep_arg: JsValue,
) -> EcmaResult<JsValue> {
    let hay = vm.heap.collect_utf16_units(this_h);
    let (needle, _) = to_utf16_units_checked(vm, search)?;
    if is_callable(rep_arg) {
        if needle.is_empty() {
            let empty_val = vm.heap.alloc_string("")?;
            #[cfg(feature = "jit")]
            let estimated = hay.len().saturating_add(1);
            let out = vm.with_temp_roots(&[this, rep_arg, empty_val], |vm| {
                #[cfg(feature = "jit")]
                let mut fast_cb =
                    vm.prepare_fast_callback(rep_arg, JsValue::undefined(), 3, estimated);
                let res = (|| -> EcmaResult<Vec<u16>> {
                    let mut out = Vec::with_capacity(hay.len());
                    for (iter, &u) in hay.iter().enumerate() {
                        if iter & 0x3FF == 0 {
                            vm.check_stop_signal()?;
                        }
                        let call_args = [empty_val, JsValue::from_int(iter as i32), this];
                        let val = call_str_cb(
                            vm,
                            rep_arg,
                            #[cfg(feature = "jit")]
                            &mut fast_cb,
                            &call_args,
                        )?;
                        let (rep_u16, _) = to_utf16_units_checked(vm, val)?;
                        out.extend_from_slice(&rep_u16);
                        out.push(u);
                    }
                    let call_args = [empty_val, JsValue::from_int(hay.len() as i32), this];
                    let val = call_str_cb(
                        vm,
                        rep_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &call_args,
                    )?;
                    let (rep_u16, _) = to_utf16_units_checked(vm, val)?;
                    out.extend_from_slice(&rep_u16);
                    Ok(out)
                })();
                #[cfg(feature = "jit")]
                if let Some(fast) = fast_cb {
                    vm.finish_fast_callback(fast);
                }
                res
            })?;
            return vm
                .heap
                .alloc_utf16_string_vec(out)
                .map(JsValue::from_handle);
        }
        let Some(first_rel) = find_u16_subslice(&hay, &needle) else {
            return Ok(this);
        };
        let m_val = if search
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::String)
        {
            search
        } else {
            vm.heap
                .alloc_utf16_string(&needle)
                .map(JsValue::from_handle)?
        };
        #[cfg(feature = "jit")]
        let estimated = (hay.len() / needle.len()).max(4);
        let out = vm.with_temp_roots(&[this, rep_arg, m_val], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(rep_arg, JsValue::undefined(), 3, estimated);
            let res = (|| -> EcmaResult<Vec<u16>> {
                let mut out = Vec::with_capacity(hay.len());
                let mut pos = 0usize;
                let mut iter = 0usize;
                let mut next_rel = Some(first_rel);
                while let Some(rel) = next_rel {
                    if iter & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    iter += 1;
                    let abs = pos + rel;
                    out.extend_from_slice(&hay[pos..abs]);
                    let call_args = [m_val, JsValue::from_int(abs as i32), this];
                    let val = call_str_cb(
                        vm,
                        rep_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &call_args,
                    )?;
                    let (rep_u16, _) = to_utf16_units_checked(vm, val)?;
                    out.extend_from_slice(&rep_u16);
                    pos = abs + needle.len();
                    next_rel = find_u16_subslice(&hay[pos..], &needle);
                }
                out.extend_from_slice(&hay[pos..]);
                Ok(out)
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        })?;
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let (rep_u16, _) = to_utf16_units_checked(vm, rep_arg)?;
    let max_len = vm.heap.max_heap_bytes();
    let has_dollar = rep_u16.contains(&(b'$' as u16));
    let mut out = Vec::with_capacity(hay.len());
    if needle.is_empty() {
        for idx in 0..hay.len() {
            if has_dollar {
                expand_replacement_utf16(
                    &mut out,
                    &rep_u16,
                    None,
                    false,
                    false,
                    &hay,
                    &[Some((idx, idx))],
                    None,
                    max_len,
                )?;
            } else {
                out.extend_from_slice(&rep_u16);
            }
            out.push(hay[idx]);
        }
        if has_dollar {
            expand_replacement_utf16(
                &mut out,
                &rep_u16,
                None,
                false,
                false,
                &hay,
                &[Some((hay.len(), hay.len()))],
                None,
                max_len,
            )?;
        } else {
            out.extend_from_slice(&rep_u16);
        }
    } else {
        let mut pos = 0usize;
        let mut iters = 0usize;
        while let Some(rel) = find_u16_subslice(&hay[pos..], &needle) {
            if iters & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            iters += 1;
            let abs = pos + rel;
            let end = abs + needle.len();
            out.extend_from_slice(&hay[pos..abs]);
            if has_dollar {
                expand_replacement_utf16(
                    &mut out,
                    &rep_u16,
                    None,
                    false,
                    false,
                    &hay,
                    &[Some((abs, end))],
                    None,
                    max_len,
                )?;
            } else {
                out.extend_from_slice(&rep_u16);
            }
            pos = end;
        }
        out.extend_from_slice(&hay[pos..]);
    }
    vm.heap
        .alloc_utf16_string_vec(out)
        .map(JsValue::from_handle)
}

fn str_replace_all(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    let rep_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !search.is_undefined() && !search.is_null() {
        if is_regexp_value(vm, search)? {
            check_regexp_global_flags(vm, search, "replaceAll")?;
        }
        if let Some(replacer_fn) = lookup_symbol_method(vm, search, "replace")? {
            return vm.call_value(replacer_fn, search, &[this, rep_arg]);
        }
    }
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let this_h = string_handle(this)?;
    if vm.heap.string_has_lone_surrogate(this_h)
        || value_has_lone_surrogate(vm, search)
        || (!is_callable(rep_arg) && value_has_lone_surrogate(vm, rep_arg))
    {
        return str_replace_all_utf16(vm, this, this_h, search, rep_arg);
    }
    let needle = to_string_checked(vm, search)?;
    if is_callable(rep_arg) {
        let (s, is_ascii) = {
            let (s, a) = receiver_str_info(vm, this)?;
            (s.into_owned(), a)
        };
        if needle.is_empty() {
            let empty_val = vm.heap.alloc_string("")?;
            #[cfg(feature = "jit")]
            let estimated = s.len().saturating_add(1);
            let out = vm.with_temp_roots(&[this, rep_arg, empty_val], |vm| {
                #[cfg(feature = "jit")]
                let mut fast_cb =
                    vm.prepare_fast_callback(rep_arg, JsValue::undefined(), 3, estimated);
                let res = (|| -> EcmaResult<String> {
                    let mut out = String::with_capacity(s.len());
                    let mut char_idx = 0i32;
                    for (iter, ch) in s.chars().enumerate() {
                        if iter & 0x3FF == 0 {
                            vm.check_stop_signal()?;
                        }
                        let call_args = [empty_val, JsValue::from_int(char_idx), this];
                        let val = call_str_cb(
                            vm,
                            rep_arg,
                            #[cfg(feature = "jit")]
                            &mut fast_cb,
                            &call_args,
                        )?;
                        if let Some(rs) = vm.heap.as_str(val) {
                            out.push_str(&rs);
                        } else {
                            out.push_str(&to_string_checked(vm, val)?);
                        }
                        out.push(ch);
                        char_idx += 1;
                    }
                    let call_args = [empty_val, JsValue::from_int(char_idx), this];
                    let val = call_str_cb(
                        vm,
                        rep_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &call_args,
                    )?;
                    if let Some(rs) = vm.heap.as_str(val) {
                        out.push_str(&rs);
                    } else {
                        out.push_str(&to_string_checked(vm, val)?);
                    }
                    Ok(out)
                })();
                #[cfg(feature = "jit")]
                if let Some(fast) = fast_cb {
                    vm.finish_fast_callback(fast);
                }
                res
            })?;
            return vm.heap.alloc_string(out);
        }
        let Some(first_rel) = s.find(&needle) else {
            return Ok(this);
        };
        let m_val = if search
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::String)
        {
            search
        } else {
            vm.heap.alloc_string(&needle)?
        };
        #[cfg(feature = "jit")]
        let estimated = (s.len() / needle.len()).max(4);
        let out = vm.with_temp_roots(&[this, rep_arg, m_val], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(rep_arg, JsValue::undefined(), 3, estimated);
            let res = (|| -> EcmaResult<String> {
                let mut out = String::with_capacity(s.len());
                let mut pos = 0usize;
                let mut last_char_byte = 0usize;
                let mut last_char_idx = 0usize;
                let mut iter = 0usize;
                let mut next_rel = Some(first_rel);
                while let Some(rel) = next_rel {
                    if iter & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    iter += 1;
                    let abs = pos + rel;
                    out.push_str(&s[pos..abs]);
                    let char_idx = if is_ascii {
                        abs
                    } else {
                        last_char_idx += s[last_char_byte..abs].chars().count();
                        last_char_byte = abs;
                        last_char_idx
                    } as i32;
                    let call_args = [m_val, JsValue::from_int(char_idx), this];
                    let val = call_str_cb(
                        vm,
                        rep_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &call_args,
                    )?;
                    if let Some(rs) = vm.heap.as_str(val) {
                        out.push_str(&rs);
                    } else {
                        out.push_str(&to_string_checked(vm, val)?);
                    }
                    pos = abs + needle.len();
                    next_rel = s[pos..].find(&needle);
                }
                out.push_str(&s[pos..]);
                Ok(out)
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        })?;
        return vm.heap.alloc_string(out);
    }
    let replacement = to_string_checked(vm, rep_arg)?;
    let max_len = vm.heap.max_heap_bytes();
    let out: EcmaResult<String> = (|| {
        let (s, _) = receiver_str_info(vm, this)?;
        if !replacement.contains('$') {
            Ok(s.replace(&needle, &replacement))
        } else if needle.is_empty() {
            let mut buf = String::with_capacity(
                s.len()
                    .saturating_add(replacement.len().saturating_mul(s.len().saturating_add(1))),
            );
            for (byte_idx, ch) in s.char_indices() {
                expand_replacement(
                    &mut buf,
                    &replacement,
                    &s,
                    &[Some((byte_idx, byte_idx))],
                    None,
                    max_len,
                )?;
                buf.push(ch);
            }
            expand_replacement(
                &mut buf,
                &replacement,
                &s,
                &[Some((s.len(), s.len()))],
                None,
                max_len,
            )?;
            Ok(buf)
        } else {
            let mut buf = String::with_capacity(s.len());
            let mut pos = 0usize;
            let mut iters = 0usize;
            while let Some(rel) = s[pos..].find(&needle) {
                if iters & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                iters += 1;
                let abs = pos + rel;
                let end = abs + needle.len();
                buf.push_str(&s[pos..abs]);
                expand_replacement(
                    &mut buf,
                    &replacement,
                    &s,
                    &[Some((abs, end))],
                    None,
                    max_len,
                )?;
                pos = end;
            }
            buf.push_str(&s[pos..]);
            Ok(buf)
        }
    })();
    vm.heap.alloc_string(out?)
}

fn str_match(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if unmodified(vm, arg).is_some() {
        return super::date_symbol_regex::regexp_symbol_match(vm, arg, &[this]);
    }
    if !arg.is_undefined()
        && !arg.is_null()
        && let Some(matcher) = lookup_symbol_method(vm, arg, "match")?
    {
        return vm.call_value(matcher, arg, &[this]);
    }
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let rx_val = if arg.as_handle().is_some_and(|h| vm.heap.regexp(h).is_some()) {
        arg
    } else {
        let pat = if arg.is_undefined() {
            String::new()
        } else {
            to_string_checked(vm, arg)?
        };
        alloc_regexp(vm, &pat, "")?
    };
    vm.push_root(rx_val);
    if let Some(matcher) = lookup_symbol_method(vm, rx_val, "match")? {
        return vm.call_value(matcher, rx_val, &[this]);
    }
    if let Some((regex, global, _, handle)) = extract_regexp(vm, rx_val)? {
        if global {
            set_regexp_last_index(vm, handle, 0);
            let matched = {
                let (s, _) = receiver_str_info(vm, this)?;
                let mut results = Vec::new();
                let mut pos = 0usize;
                loop {
                    let slice = &s[pos..];
                    match regex.try_find(slice) {
                        Ok(Some(m)) => {
                            let abs_start = pos + m.start();
                            let abs_end = pos + m.end();
                            results.push(m.as_str().to_owned());
                            if abs_start == abs_end {
                                if abs_end >= s.len() {
                                    break;
                                }
                                pos = ceil_char_boundary(&s, abs_end.saturating_add(1));
                            } else {
                                pos = abs_end;
                            }
                        }
                        Ok(None) => break,
                        Err(_) => {
                            return Err(EcmaError::RangeError(
                                "RegExp backtracking limit exceeded".into(),
                            ));
                        }
                    }
                }
                results
            };
            if matched.is_empty() {
                return Ok(JsValue::null());
            }
            let mut results = vm.rooted_vec_with_capacity(matched.len());
            for m in matched {
                let s = vm.heap.alloc_string(m)?;
                results.push(vm, s);
            }
            let items = results.take(vm);
            let h = vm.heap.alloc_array(items)?;
            return Ok(JsValue::from_handle(h));
        }
        let matched = {
            let (s, is_ascii) = receiver_str_info(vm, this)?;
            match regex.try_captures(&s) {
                Ok(Some(caps)) => {
                    let byte_idx = caps.get(0).map_or(0, |m| m.start());
                    let char_idx = if is_ascii {
                        byte_idx
                    } else {
                        s[..byte_idx].chars().count()
                    } as i32;
                    let mut items = Vec::with_capacity(caps.len());
                    for i in 0..caps.len() {
                        items.push(caps.get(i).map(|m| m.as_str().to_owned()));
                    }
                    Some((char_idx, items))
                }
                Ok(None) => None,
                Err(_) => {
                    return Err(EcmaError::RangeError(
                        "RegExp backtracking limit exceeded".into(),
                    ));
                }
            }
        };
        let Some((char_idx, matched_items)) = matched else {
            return Ok(JsValue::null());
        };
        let mut items = vm.rooted_vec_with_capacity(matched_items.len());
        for m in matched_items {
            let v = match m {
                Some(text) => vm.heap.alloc_string(text)?,
                None => JsValue::undefined(),
            };
            items.push(vm, v);
        }
        let arr_items = items.take(vm);
        let h = vm.heap.alloc_array(arr_items)?;
        attach_match_meta(vm, h, char_idx, this)?;
        return Ok(JsValue::from_handle(h));
    }
    let matched = {
        let (s, _) = receiver_str_info(vm, this)?;
        let needle = value_as_cow(vm, arg);
        if s.contains(needle.as_ref()) {
            Some(needle.into_owned())
        } else {
            None
        }
    };
    if let Some(m) = matched {
        let v = vm.heap.alloc_string(m)?;
        let h = vm.heap.alloc_array(vec![v])?;
        Ok(JsValue::from_handle(h))
    } else {
        Ok(JsValue::null())
    }
}

fn str_match_all(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !arg.is_undefined() && !arg.is_null() {
        if is_regexp_value(vm, arg)? {
            check_regexp_global_flags(vm, arg, "matchAll")?;
        }
        if let Some(matcher) = lookup_symbol_method(vm, arg, "matchAll")? {
            return vm.call_value(matcher, arg, &[this]);
        }
    }
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let pat = if arg.is_undefined() {
        String::new()
    } else {
        let (units, _) = to_utf16_units_checked(vm, arg)?;
        if has_lone_surrogate_u16(&units) {
            escape_lone_surrogates_for_regexp(&units)
        } else {
            String::from_utf16_lossy(&units)
        }
    };
    let rx_val = alloc_regexp(vm, &pat, "g")?;
    vm.push_root(rx_val);
    let Some(matcher) = lookup_symbol_method(vm, rx_val, "matchAll")? else {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.matchAll] is not a function".into(),
        ));
    };
    vm.call_value(matcher, rx_val, &[this])
}

fn str_search(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_null() || this.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if unmodified(vm, arg).is_some() {
        return super::date_symbol_regex::regexp_symbol_search(vm, arg, &[this]);
    }
    if !arg.is_undefined()
        && !arg.is_null()
        && let Some(searcher) = lookup_symbol_method(vm, arg, "search")?
    {
        return vm.call_value(searcher, arg, &[this]);
    }
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let rx_val = if let Some(handle) = arg.as_handle().filter(|&h| vm.heap.regexp(h).is_some()) {
        let (source, flags) = match vm.heap.regexp(handle) {
            Some(re) => (re.source.clone(), re.flags.clone()),
            _ => (String::new(), String::new()),
        };
        alloc_regexp(vm, &source, &flags)?
    } else {
        let pat = if arg.is_undefined() {
            String::new()
        } else {
            let (units, _) = to_utf16_units_checked(vm, arg)?;
            if has_lone_surrogate_u16(&units) {
                escape_lone_surrogates_for_regexp(&units)
            } else {
                String::from_utf16_lossy(&units)
            }
        };
        alloc_regexp(vm, &pat, "")?
    };
    vm.push_root(rx_val);
    if let Some(searcher) = lookup_symbol_method(vm, rx_val, "search")? {
        return vm.call_value(searcher, rx_val, &[this]);
    }
    let (s, is_ascii) = receiver_str_info(vm, this)?;
    if let Some((regex, _, _, _)) = extract_regexp(vm, rx_val)? {
        return match regex.try_find(&s) {
            Ok(Some(m)) => {
                let char_idx = if is_ascii {
                    m.start()
                } else {
                    s[..m.start()].chars().count()
                } as i32;
                Ok(JsValue::from_int(char_idx))
            }
            Ok(None) => Ok(JsValue::from_int(-1)),
            Err(_) => Err(EcmaError::RangeError(
                "RegExp backtracking limit exceeded".into(),
            )),
        };
    }
    Ok(JsValue::from_int(-1))
}

pub(crate) fn str_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let this_h = string_handle(this)?;
    let (len, this_is_ascii) = string_len(vm, this_h)?;
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (needle_units, needle_is_ascii) = to_utf16_units_checked(vm, search)?;
    let pos_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let raw_pos = if pos_arg.is_undefined() {
        0.0
    } else {
        vm.to_number_checked(pos_arg)?
    };
    let pos = clamp_to_len(raw_pos, len);
    if needle_units.is_empty() {
        return Ok(JsValue::from_int(pos as i32));
    }
    if !this_is_ascii || !needle_is_ascii {
        let hay: Cow<'_, [u16]> = match vm.heap.flat_utf16_units(this_h) {
            Some(units) => Cow::Borrowed(units),
            None => Cow::Owned(vm.heap.collect_utf16_units(this_h)),
        };
        let idx =
            find_u16_subslice(&hay[pos..], &needle_units).map_or(-1, |rel| (pos + rel) as i32);
        return Ok(JsValue::from_int(idx));
    }
    let needle_bytes: Vec<u8> = needle_units.iter().map(|&u| u as u8).collect();
    let (s, _) = receiver_bytes(vm, this)?;
    let tail = s.get(pos..).unwrap_or_default();
    let idx = find_bytes(tail, &needle_bytes).map_or(-1, |rel| (pos + rel) as i32);
    Ok(JsValue::from_int(idx))
}

fn str_starts_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    if is_regexp_arg(vm, search)? {
        return Err(EcmaError::TypeError(
            "First argument to String.prototype.startsWith must not be a regular expression".into(),
        ));
    }
    let this_h = string_handle(this)?;
    let (len, this_is_ascii) = string_len(vm, this_h)?;
    let (needle_units, needle_is_ascii) = to_utf16_units_checked(vm, search)?;
    let pos_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let raw_pos = if pos_arg.is_undefined() {
        0.0
    } else {
        vm.to_number_checked(pos_arg)?
    };
    let pos = clamp_to_len(raw_pos, len);
    if !this_is_ascii || !needle_is_ascii {
        let hay: Cow<'_, [u16]> = match vm.heap.flat_utf16_units(this_h) {
            Some(units) => Cow::Borrowed(units),
            None => Cow::Owned(vm.heap.collect_utf16_units(this_h)),
        };
        return Ok(JsValue::from_bool(hay[pos..].starts_with(&needle_units)));
    }
    let needle_bytes: Vec<u8> = needle_units.iter().map(|&u| u as u8).collect();
    let (s, _) = receiver_bytes(vm, this)?;
    let tail = s.get(pos..).unwrap_or_default();
    Ok(JsValue::from_bool(tail.starts_with(&needle_bytes)))
}

fn str_ends_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    if is_regexp_arg(vm, search)? {
        return Err(EcmaError::TypeError(
            "First argument to String.prototype.endsWith must not be a regular expression".into(),
        ));
    }
    let this_h = string_handle(this)?;
    let (len, this_is_ascii) = string_len(vm, this_h)?;
    let (needle_units, needle_is_ascii) = to_utf16_units_checked(vm, search)?;
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let raw_end = if end_arg.is_undefined() {
        None
    } else {
        Some(vm.to_number_checked(end_arg)?)
    };
    let end_pos = raw_end.map_or(len, |n| clamp_to_len(n, len));
    if !this_is_ascii || !needle_is_ascii {
        let hay = vm.heap.collect_utf16_units(this_h);
        return Ok(JsValue::from_bool(hay[..end_pos].ends_with(&needle_units)));
    }
    let needle_bytes: Vec<u8> = needle_units.iter().map(|&u| u as u8).collect();
    let (s, _) = receiver_bytes(vm, this)?;
    let head = s.get(..end_pos).unwrap_or_default();
    Ok(JsValue::from_bool(head.ends_with(&needle_bytes)))
}

fn str_char_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let n = match args.first().copied() {
        Some(v) => vm.to_number_checked(v)?,
        None => 0.0,
    };
    let t = n.trunc();
    let idx = if t.is_nan() {
        0usize
    } else if t.is_infinite() || t < 0.0 {
        return vm.heap.alloc_string(String::new());
    } else {
        t as usize
    };
    let h = string_handle(this)?;
    match vm.heap.string_code_unit_at(h, idx) {
        Some(unit) if unit < 128 => vm.get_or_alloc_ascii_char(unit as u8),
        Some(unit) => vm
            .heap
            .alloc_utf16_string(&[unit])
            .map(JsValue::from_handle),
        None => vm.heap.alloc_str("").map(JsValue::from_handle),
    }
}

fn str_trim_start(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    trim_string(vm, this, true, false)
}

fn str_trim_end(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    trim_string(vm, this, false, true)
}

fn str_pad(vm: &mut Vm, this: JsValue, args: &[JsValue], is_start: bool) -> EcmaResult<JsValue> {
    const MAX_PAD_CHARS: usize = 16 * 1024 * 1024;
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let target_f = match args.first().copied() {
        Some(v) => vm.to_number_checked(v)?,
        None => 0.0,
    };
    let target_len = if target_f.is_nan() || target_f <= 0.0 {
        0usize
    } else if target_f.is_infinite() || target_f > MAX_PAD_CHARS as f64 {
        return Err(EcmaError::RangeError("Invalid string length".into()));
    } else {
        target_f.trunc() as usize
    };
    let this_h = string_handle(this)?;
    let (current_len, this_is_ascii) = string_len(vm, this_h)?;
    if target_len <= current_len {
        return Ok(this);
    }
    let fill_len = target_len - current_len;
    let pad_units: Vec<u16> = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let prim = vm.to_primitive_hint(v, "string")?;
            if prim
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
            {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a string".into(),
                ));
            }
            if let Some(h) = prim.as_handle().filter(|h| h.kind() == HeapKind::String) {
                vm.heap.collect_utf16_units(h)
            } else {
                vm.format_value(prim).encode_utf16().collect()
            }
        }
        _ => vec![b' ' as u16],
    };
    if pad_units.is_empty() {
        return Ok(this);
    }
    if this_is_ascii && pad_units.iter().all(|&u| u < 128) {
        let (s, _) = receiver_bytes(vm, this)?;
        let total = s.len() + fill_len;
        let (fill_at, text_at) = if is_start {
            (0, fill_len)
        } else {
            (s.len(), 0)
        };
        let write = |out: &mut [u8]| {
            out[text_at..text_at + s.len()].copy_from_slice(&s);
            for (dst, &u) in out[fill_at..fill_at + fill_len]
                .iter_mut()
                .zip(pad_units.iter().cycle())
            {
                *dst = u as u8;
            }
        };
        if total <= INLINE {
            let mut out = [0u8; INLINE];
            write(&mut out);
            return alloc_short(vm, &out[..total]);
        }
        let mut out = vec![0u8; total];
        write(&mut out);
        let out = String::from_utf8(out)
            .map_err(|_| EcmaError::RangeError("Invalid UTF-8 string".into()))?;
        return vm.heap.alloc_string(out);
    }
    let this_units = vm.heap.collect_utf16_units(this_h);
    let mut out = Vec::with_capacity(target_len);
    if is_start {
        out.extend(pad_units.iter().copied().cycle().take(fill_len));
        out.extend_from_slice(&this_units);
    } else {
        out.extend_from_slice(&this_units);
        out.extend(pad_units.iter().copied().cycle().take(fill_len));
    }
    vm.heap
        .alloc_utf16_string_vec(out)
        .map(JsValue::from_handle)
}

fn str_pad_start(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    str_pad(vm, this, args, true)
}

fn str_pad_end(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    str_pad(vm, this, args, false)
}

fn str_repeat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    const MAX_REPEAT_BYTES: usize = 64 * 1024 * 1024;
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let n = match args.first().copied() {
        Some(v) => vm.to_number_checked(v)?,
        None => 0.0,
    };
    let n = if n.is_nan() { 0.0 } else { n };
    if n < 0.0 || n.is_infinite() {
        return Err(EcmaError::RangeError("Invalid count value".into()));
    }
    let count = n.trunc() as usize;
    let this_h = string_handle(this)?;
    let (u16_len, is_ascii) = string_len(vm, this_h)?;
    if u16_len == 0 || count == 0 {
        return vm.heap.alloc_str("").map(JsValue::from_handle);
    }
    if !is_ascii && vm.heap.string_has_lone_surrogate(this_h) {
        let units = vm.heap.collect_utf16_units(this_h);
        let total_u16 = units
            .len()
            .checked_mul(count)
            .filter(|&t| t.saturating_mul(2) <= MAX_REPEAT_BYTES)
            .ok_or_else(|| EcmaError::RangeError("Invalid string length".into()))?;
        let mut out = Vec::with_capacity(total_u16);
        for i in 0..count {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            out.extend_from_slice(&units);
        }
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let (bytes, _) = receiver_bytes(vm, this)?;
    let total = bytes
        .len()
        .checked_mul(count)
        .filter(|&total| total <= MAX_REPEAT_BYTES)
        .ok_or_else(|| EcmaError::RangeError("Invalid string length".into()))?;
    if total <= INLINE {
        let mut out = [0u8; INLINE];
        for chunk in out[..total].chunks_exact_mut(bytes.len()) {
            chunk.copy_from_slice(&bytes);
        }
        return alloc_short(vm, &out[..total]);
    }
    vm.check_stop_signal()?;
    let unit = receiver_str_info(vm, this)?.0.into_owned();
    let out = if count > 1024 && total > 65_536 {
        let mut buf = String::with_capacity(total);
        for i in 0..count {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            buf.push_str(&unit);
        }
        buf
    } else {
        unit.repeat(count)
    };
    vm.heap.alloc_string(out)
}

fn str_substring(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let a0 = match args.first().copied() {
        Some(v) if !v.is_undefined() => Some(vm.to_number_checked(v)?),
        _ => None,
    };
    let a1 = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(vm.to_number_checked(v)?),
        _ => None,
    };
    let h = string_handle(this)?;
    let (len, is_ascii) = string_len(vm, h)?;
    let clamp = |val: Option<f64>, default: usize| -> usize {
        val.map_or(default, |n| clamp_to_len(n, len))
    };
    let start = clamp(a0, 0);
    let end = clamp(a1, len);
    substring_utf16(vm, this, start.min(end), start.max(end), is_ascii)
}

fn str_substr(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let a0 = match args.first().copied() {
        Some(v) if !v.is_undefined() => Some(vm.to_number_checked(v)?),
        _ => None,
    };
    let a1 = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => Some(vm.to_number_checked(v)?),
        _ => None,
    };
    let h = string_handle(this)?;
    let (len, is_ascii) = string_len(vm, h)?;
    let len_i = len as isize;
    let raw_start = match a0 {
        None => 0isize,
        Some(n) => {
            if n.is_nan() {
                0
            } else if n.is_infinite() {
                if n < 0.0 { 0 } else { len_i }
            } else {
                n.trunc().clamp(-(len_i as f64), len_i as f64) as isize
            }
        }
    };
    let start = if raw_start < 0 {
        (len_i + raw_start).max(0) as usize
    } else {
        raw_start.min(len_i) as usize
    };
    let count = match a1 {
        None => len,
        Some(n) => {
            if n.is_nan() || n <= 0.0 {
                0
            } else if n.is_infinite() || n >= len as f64 {
                len
            } else {
                n.trunc() as usize
            }
        }
    };
    let end = start.saturating_add(count).min(len);
    substring_utf16(vm, this, start, end, is_ascii)
}

fn str_char_code_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let n = match args.first().copied() {
        Some(v) => vm.to_number_checked(v)?,
        None => 0.0,
    };
    let t = n.trunc();
    let idx = if t.is_nan() {
        0usize
    } else if t.is_infinite() || t < 0.0 {
        return Ok(JsValue::from_f64(f64::NAN));
    } else {
        t as usize
    };
    let h = string_handle(this)?;
    match vm.heap.string_code_unit_at(h, idx) {
        Some(u) => Ok(JsValue::from_int(i32::from(u))),
        None => Ok(JsValue::from_f64(f64::NAN)),
    }
}

fn str_code_point_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let n = match args.first().copied() {
        Some(v) => vm.to_number_checked(v)?,
        None => 0.0,
    };
    let t = n.trunc();
    let idx = if t.is_nan() {
        0usize
    } else if t.is_infinite() || t < 0.0 {
        return Ok(JsValue::undefined());
    } else {
        t as usize
    };
    let h = string_handle(this)?;
    let Some(first) = vm.heap.string_code_unit_at(h, idx) else {
        return Ok(JsValue::undefined());
    };
    if crate::heap::is_high_surrogate(first)
        && let Some(second) = vm.heap.string_code_unit_at(h, idx + 1)
        && crate::heap::is_low_surrogate(second)
    {
        let cp = ((u32::from(first) - 0xD800) << 10) + (u32::from(second) - 0xDC00) + 0x10000;
        return Ok(JsValue::from_int(cp as i32));
    }
    Ok(JsValue::from_int(i32::from(first)))
}

fn str_last_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let this_h = string_handle(this)?;
    let (s_len, this_is_ascii) = string_len(vm, this_h)?;
    let search = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (needle_units, needle_is_ascii) = to_utf16_units_checked(vm, search)?;
    let pos_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let raw_pos = if pos_arg.is_undefined() {
        None
    } else {
        Some(vm.to_number_checked(pos_arg)?)
    };
    let max_pos = match raw_pos {
        None => s_len,
        Some(n) if n.is_nan() || (n.is_infinite() && n > 0.0) => s_len,
        Some(n) if n <= 0.0 => 0,
        Some(n) if n >= s_len as f64 => s_len,
        Some(n) => n.trunc() as usize,
    };
    if needle_units.is_empty() {
        return Ok(JsValue::from_int(max_pos as i32));
    }
    if !this_is_ascii || !needle_is_ascii {
        let hay: Cow<'_, [u16]> = match vm.heap.flat_utf16_units(this_h) {
            Some(units) => Cow::Borrowed(units),
            None => Cow::Owned(vm.heap.collect_utf16_units(this_h)),
        };
        if needle_units.len() > hay.len() {
            return Ok(JsValue::from_int(-1));
        }
        let search_end = max_pos.saturating_add(needle_units.len()).min(hay.len());
        let idx = rfind_u16_subslice(&hay[..search_end], &needle_units).map_or(-1, |i| i as i32);
        return Ok(JsValue::from_int(idx));
    }
    let needle_str = String::from_utf16_lossy(&needle_units);
    let (s, _) = receiver_str_info(vm, this)?;
    if needle_str.len() > s.len() {
        return Ok(JsValue::from_int(-1));
    }
    let search_end = max_pos.saturating_add(needle_str.len()).min(s.len());
    let idx = s[..search_end]
        .rfind(&needle_str)
        .map(|i| i as i32)
        .unwrap_or(-1);
    Ok(JsValue::from_int(idx))
}

fn str_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let index_val = args.first().copied().unwrap_or(JsValue::undefined());
    let n = to_integer_or_infinity(vm, index_val)?;
    let rel = if n == 0.0 {
        0isize
    } else if n.is_infinite() {
        return Ok(JsValue::undefined());
    } else {
        n as isize
    };
    let h = string_handle(this)?;
    let len = vm.heap.str_utf16_len(h).unwrap_or(0) as isize;
    let k = if rel >= 0 { rel } else { len + rel };
    if k < 0 || k >= len {
        return Ok(JsValue::undefined());
    }
    let idx = k as usize;
    match vm.heap.string_code_unit_at(h, idx) {
        Some(unit) if unit < 128 => vm.get_or_alloc_ascii_char(unit as u8),
        Some(unit) => vm
            .heap
            .alloc_utf16_string(&[unit])
            .map(JsValue::from_handle),
        None => Ok(JsValue::undefined()),
    }
}

fn str_concat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let mut acc = string_handle(this)?;
    for &v in args {
        let s_val = vm.to_primitive_hint(v, "string")?;
        if s_val
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        }
        let rhs = if let Some(h) = s_val.as_handle().filter(|h| h.kind() == HeapKind::String) {
            h
        } else {
            let formatted = vm.format_value(s_val);
            vm.heap.alloc_str(&formatted)?
        };
        acc = vm.heap.alloc_cons_string(acc, rhs)?;
        vm.push_root(JsValue::from_handle(acc));
    }
    Ok(JsValue::from_handle(acc))
}

#[derive(Clone, Copy)]
pub(crate) enum NormForm {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

const NORM_CCC: &[(u32, u32, u8)] = &[
    (0x0300, 0x0314, 230),
    (0x0315, 0x0315, 232),
    (0x0316, 0x0319, 220),
    (0x031A, 0x031A, 232),
    (0x031B, 0x031B, 216),
    (0x031C, 0x0320, 220),
    (0x0321, 0x0322, 202),
    (0x0323, 0x0326, 220),
    (0x0327, 0x0328, 202),
    (0x0329, 0x0333, 220),
    (0x0334, 0x0338, 1),
    (0x0339, 0x033C, 220),
    (0x033D, 0x0344, 230),
    (0x0345, 0x0345, 240),
    (0x0346, 0x0346, 230),
    (0x0347, 0x0349, 220),
    (0x034A, 0x034C, 230),
    (0x034D, 0x034E, 220),
    (0x0350, 0x0352, 230),
    (0x0353, 0x0356, 220),
    (0x0357, 0x0357, 230),
    (0x0358, 0x0358, 232),
    (0x0359, 0x035A, 220),
    (0x035B, 0x035B, 230),
    (0x035C, 0x035C, 233),
    (0x035D, 0x035E, 234),
    (0x035F, 0x035F, 233),
    (0x0360, 0x0361, 234),
    (0x0362, 0x0362, 233),
    (0x0363, 0x036F, 230),
    (0x0483, 0x0487, 230),
    (0x093C, 0x093C, 7),
    (0x094D, 0x094D, 9),
    (0x0951, 0x0951, 230),
    (0x0952, 0x0952, 220),
    (0x0953, 0x0954, 230),
];

const NORM_CANON_DECOMP: &[(u32, u32, u32)] = &[
    (0x00C0, 0x0041, 0x0300),
    (0x00C1, 0x0041, 0x0301),
    (0x00C2, 0x0041, 0x0302),
    (0x00C3, 0x0041, 0x0303),
    (0x00C4, 0x0041, 0x0308),
    (0x00C5, 0x0041, 0x030A),
    (0x00C7, 0x0043, 0x0327),
    (0x00C8, 0x0045, 0x0300),
    (0x00C9, 0x0045, 0x0301),
    (0x00CA, 0x0045, 0x0302),
    (0x00CB, 0x0045, 0x0308),
    (0x00CC, 0x0049, 0x0300),
    (0x00CD, 0x0049, 0x0301),
    (0x00CE, 0x0049, 0x0302),
    (0x00CF, 0x0049, 0x0308),
    (0x00D1, 0x004E, 0x0303),
    (0x00D2, 0x004F, 0x0300),
    (0x00D3, 0x004F, 0x0301),
    (0x00D4, 0x004F, 0x0302),
    (0x00D5, 0x004F, 0x0303),
    (0x00D6, 0x004F, 0x0308),
    (0x00D9, 0x0055, 0x0300),
    (0x00DA, 0x0055, 0x0301),
    (0x00DB, 0x0055, 0x0302),
    (0x00DC, 0x0055, 0x0308),
    (0x00DD, 0x0059, 0x0301),
    (0x00E0, 0x0061, 0x0300),
    (0x00E1, 0x0061, 0x0301),
    (0x00E2, 0x0061, 0x0302),
    (0x00E3, 0x0061, 0x0303),
    (0x00E4, 0x0061, 0x0308),
    (0x00E5, 0x0061, 0x030A),
    (0x00E7, 0x0063, 0x0327),
    (0x00E8, 0x0065, 0x0300),
    (0x00E9, 0x0065, 0x0301),
    (0x00EA, 0x0065, 0x0302),
    (0x00EB, 0x0065, 0x0308),
    (0x00EC, 0x0069, 0x0300),
    (0x00ED, 0x0069, 0x0301),
    (0x00EE, 0x0069, 0x0302),
    (0x00EF, 0x0069, 0x0308),
    (0x00F1, 0x006E, 0x0303),
    (0x00F2, 0x006F, 0x0300),
    (0x00F3, 0x006F, 0x0301),
    (0x00F4, 0x006F, 0x0302),
    (0x00F5, 0x006F, 0x0303),
    (0x00F6, 0x006F, 0x0308),
    (0x00F9, 0x0075, 0x0300),
    (0x00FA, 0x0075, 0x0301),
    (0x00FB, 0x0075, 0x0302),
    (0x00FC, 0x0075, 0x0308),
    (0x00FD, 0x0079, 0x0301),
    (0x00FF, 0x0079, 0x0308),
    (0x0100, 0x0041, 0x0304),
    (0x0101, 0x0061, 0x0304),
    (0x0102, 0x0041, 0x0306),
    (0x0103, 0x0061, 0x0306),
    (0x0104, 0x0041, 0x0328),
    (0x0105, 0x0061, 0x0328),
    (0x0106, 0x0043, 0x0301),
    (0x0107, 0x0063, 0x0301),
    (0x0108, 0x0043, 0x0302),
    (0x0109, 0x0063, 0x0302),
    (0x010A, 0x0043, 0x0307),
    (0x010B, 0x0063, 0x0307),
    (0x010C, 0x0043, 0x030C),
    (0x010D, 0x0063, 0x030C),
    (0x010E, 0x0044, 0x030C),
    (0x010F, 0x0064, 0x030C),
    (0x0112, 0x0045, 0x0304),
    (0x0113, 0x0065, 0x0304),
    (0x0114, 0x0045, 0x0306),
    (0x0115, 0x0065, 0x0306),
    (0x0116, 0x0045, 0x0307),
    (0x0117, 0x0065, 0x0307),
    (0x0118, 0x0045, 0x0328),
    (0x0119, 0x0065, 0x0328),
    (0x011A, 0x0045, 0x030C),
    (0x011B, 0x0065, 0x030C),
    (0x011C, 0x0047, 0x0302),
    (0x011D, 0x0067, 0x0302),
    (0x011E, 0x0047, 0x0306),
    (0x011F, 0x0067, 0x0306),
    (0x0120, 0x0047, 0x0307),
    (0x0121, 0x0067, 0x0307),
    (0x0122, 0x0047, 0x0327),
    (0x0123, 0x0067, 0x0327),
    (0x0124, 0x0048, 0x0302),
    (0x0125, 0x0068, 0x0302),
    (0x0128, 0x0049, 0x0303),
    (0x0129, 0x0069, 0x0303),
    (0x012A, 0x0049, 0x0304),
    (0x012B, 0x0069, 0x0304),
    (0x012C, 0x0049, 0x0306),
    (0x012D, 0x0069, 0x0306),
    (0x012E, 0x0049, 0x0328),
    (0x012F, 0x0069, 0x0328),
    (0x0130, 0x0049, 0x0307),
    (0x0134, 0x004A, 0x0302),
    (0x0135, 0x006A, 0x0302),
    (0x0136, 0x004B, 0x0327),
    (0x0137, 0x006B, 0x0327),
    (0x0139, 0x004C, 0x0301),
    (0x013A, 0x006C, 0x0301),
    (0x013B, 0x004C, 0x0327),
    (0x013C, 0x006C, 0x0327),
    (0x013D, 0x004C, 0x030C),
    (0x013E, 0x006C, 0x030C),
    (0x0143, 0x004E, 0x0301),
    (0x0144, 0x006E, 0x0301),
    (0x0145, 0x004E, 0x0327),
    (0x0146, 0x006E, 0x0327),
    (0x0147, 0x004E, 0x030C),
    (0x0148, 0x006E, 0x030C),
    (0x014C, 0x004F, 0x0304),
    (0x014D, 0x006F, 0x0304),
    (0x014E, 0x004F, 0x0306),
    (0x014F, 0x006F, 0x0306),
    (0x0150, 0x004F, 0x030B),
    (0x0151, 0x006F, 0x030B),
    (0x0154, 0x0052, 0x0301),
    (0x0155, 0x0072, 0x0301),
    (0x0156, 0x0052, 0x0327),
    (0x0157, 0x0072, 0x0327),
    (0x0158, 0x0052, 0x030C),
    (0x0159, 0x0072, 0x030C),
    (0x015A, 0x0053, 0x0301),
    (0x015B, 0x0073, 0x0301),
    (0x015C, 0x0053, 0x0302),
    (0x015D, 0x0073, 0x0302),
    (0x015E, 0x0053, 0x0327),
    (0x015F, 0x0073, 0x0327),
    (0x0160, 0x0053, 0x030C),
    (0x0161, 0x0073, 0x030C),
    (0x0162, 0x0054, 0x0327),
    (0x0163, 0x0074, 0x0327),
    (0x0164, 0x0054, 0x030C),
    (0x0165, 0x0074, 0x030C),
    (0x0168, 0x0055, 0x0303),
    (0x0169, 0x0075, 0x0303),
    (0x016A, 0x0055, 0x0304),
    (0x016B, 0x0075, 0x0304),
    (0x016C, 0x0055, 0x0306),
    (0x016D, 0x0075, 0x0306),
    (0x016E, 0x0055, 0x030A),
    (0x016F, 0x0075, 0x030A),
    (0x0170, 0x0055, 0x030B),
    (0x0171, 0x0075, 0x030B),
    (0x0172, 0x0055, 0x0328),
    (0x0173, 0x0075, 0x0328),
    (0x0174, 0x0057, 0x0302),
    (0x0175, 0x0077, 0x0302),
    (0x0176, 0x0059, 0x0302),
    (0x0177, 0x0079, 0x0302),
    (0x0178, 0x0059, 0x0308),
    (0x0179, 0x005A, 0x0301),
    (0x017A, 0x007A, 0x0301),
    (0x017B, 0x005A, 0x0307),
    (0x017C, 0x007A, 0x0307),
    (0x017D, 0x005A, 0x030C),
    (0x017E, 0x007A, 0x030C),
    (0x01A0, 0x004F, 0x031B),
    (0x01A1, 0x006F, 0x031B),
    (0x01AF, 0x0055, 0x031B),
    (0x01B0, 0x0075, 0x031B),
    (0x01CD, 0x0041, 0x030C),
    (0x01CE, 0x0061, 0x030C),
    (0x01CF, 0x0049, 0x030C),
    (0x01D0, 0x0069, 0x030C),
    (0x01D1, 0x004F, 0x030C),
    (0x01D2, 0x006F, 0x030C),
    (0x01D3, 0x0055, 0x030C),
    (0x01D4, 0x0075, 0x030C),
    (0x01D5, 0x00DC, 0x0304),
    (0x01D6, 0x00FC, 0x0304),
    (0x01D7, 0x00DC, 0x0301),
    (0x01D8, 0x00FC, 0x0301),
    (0x01D9, 0x00DC, 0x030C),
    (0x01DA, 0x00FC, 0x030C),
    (0x01DB, 0x00DC, 0x0300),
    (0x01DC, 0x00FC, 0x0300),
    (0x01DE, 0x00C4, 0x0304),
    (0x01DF, 0x00E4, 0x0304),
    (0x01E0, 0x0226, 0x0304),
    (0x01E1, 0x0227, 0x0304),
    (0x01E2, 0x00C6, 0x0304),
    (0x01E3, 0x00E6, 0x0304),
    (0x01E6, 0x0047, 0x030C),
    (0x01E7, 0x0067, 0x030C),
    (0x01E8, 0x004B, 0x030C),
    (0x01E9, 0x006B, 0x030C),
    (0x01EA, 0x004F, 0x0328),
    (0x01EB, 0x006F, 0x0328),
    (0x01EC, 0x01EA, 0x0304),
    (0x01ED, 0x01EB, 0x0304),
    (0x01EE, 0x01B7, 0x030C),
    (0x01EF, 0x0292, 0x030C),
    (0x01F0, 0x006A, 0x030C),
    (0x01F4, 0x0047, 0x0301),
    (0x01F5, 0x0067, 0x0301),
    (0x01F8, 0x004E, 0x0300),
    (0x01F9, 0x006E, 0x0300),
    (0x01FA, 0x00C5, 0x0301),
    (0x01FB, 0x00E5, 0x0301),
    (0x01FC, 0x00C6, 0x0301),
    (0x01FD, 0x00E6, 0x0301),
    (0x01FE, 0x00D8, 0x0301),
    (0x01FF, 0x00F8, 0x0301),
    (0x0200, 0x0041, 0x030F),
    (0x0201, 0x0061, 0x030F),
    (0x0202, 0x0041, 0x0311),
    (0x0203, 0x0061, 0x0311),
    (0x0204, 0x0045, 0x030F),
    (0x0205, 0x0065, 0x030F),
    (0x0206, 0x0045, 0x0311),
    (0x0207, 0x0065, 0x0311),
    (0x0208, 0x0049, 0x030F),
    (0x0209, 0x0069, 0x030F),
    (0x020A, 0x0049, 0x0311),
    (0x020B, 0x0069, 0x0311),
    (0x020C, 0x004F, 0x030F),
    (0x020D, 0x006F, 0x030F),
    (0x020E, 0x004F, 0x0311),
    (0x020F, 0x006F, 0x0311),
    (0x0210, 0x0052, 0x030F),
    (0x0211, 0x0072, 0x030F),
    (0x0212, 0x0052, 0x0311),
    (0x0213, 0x0072, 0x0311),
    (0x0214, 0x0055, 0x030F),
    (0x0215, 0x0075, 0x030F),
    (0x0216, 0x0055, 0x0311),
    (0x0217, 0x0075, 0x0311),
    (0x0218, 0x0053, 0x0326),
    (0x0219, 0x0073, 0x0326),
    (0x021A, 0x0054, 0x0326),
    (0x021B, 0x0074, 0x0326),
    (0x021E, 0x0048, 0x030C),
    (0x021F, 0x0068, 0x030C),
    (0x0226, 0x0041, 0x0307),
    (0x0227, 0x0061, 0x0307),
    (0x0228, 0x0045, 0x0327),
    (0x0229, 0x0065, 0x0327),
    (0x022A, 0x00D6, 0x0304),
    (0x022B, 0x00F6, 0x0304),
    (0x022C, 0x00D5, 0x0304),
    (0x022D, 0x00F5, 0x0304),
    (0x022E, 0x004F, 0x0307),
    (0x022F, 0x006F, 0x0307),
    (0x0230, 0x022E, 0x0304),
    (0x0231, 0x022F, 0x0304),
    (0x0232, 0x0059, 0x0304),
    (0x0233, 0x0079, 0x0304),
    (0x0340, 0x0300, 0x0000),
    (0x0341, 0x0301, 0x0000),
    (0x0343, 0x0313, 0x0000),
    (0x0344, 0x0308, 0x0301),
    (0x0374, 0x02B9, 0x0000),
    (0x037E, 0x003B, 0x0000),
    (0x0385, 0x00A8, 0x0301),
    (0x0386, 0x0391, 0x0301),
    (0x0387, 0x00B7, 0x0000),
    (0x0388, 0x0395, 0x0301),
    (0x0389, 0x0397, 0x0301),
    (0x038A, 0x0399, 0x0301),
    (0x038C, 0x039F, 0x0301),
    (0x038E, 0x03A5, 0x0301),
    (0x038F, 0x03A9, 0x0301),
    (0x0390, 0x03CA, 0x0301),
    (0x03AA, 0x0399, 0x0308),
    (0x03AB, 0x03A5, 0x0308),
    (0x03AC, 0x03B1, 0x0301),
    (0x03AD, 0x03B5, 0x0301),
    (0x03AE, 0x03B7, 0x0301),
    (0x03AF, 0x03B9, 0x0301),
    (0x03B0, 0x03CB, 0x0301),
    (0x03CA, 0x03B9, 0x0308),
    (0x03CB, 0x03C5, 0x0308),
    (0x03CC, 0x03BF, 0x0301),
    (0x03CD, 0x03C5, 0x0301),
    (0x03CE, 0x03C9, 0x0301),
    (0x03D3, 0x03D2, 0x0301),
    (0x03D4, 0x03D2, 0x0308),
    (0x0400, 0x0415, 0x0300),
    (0x0401, 0x0415, 0x0308),
    (0x0403, 0x0413, 0x0301),
    (0x0407, 0x0406, 0x0308),
    (0x040C, 0x041A, 0x0301),
    (0x040D, 0x0418, 0x0300),
    (0x040E, 0x0423, 0x0306),
    (0x0419, 0x0418, 0x0306),
    (0x0439, 0x0438, 0x0306),
    (0x0450, 0x0435, 0x0300),
    (0x0451, 0x0435, 0x0308),
    (0x0453, 0x0433, 0x0301),
    (0x0457, 0x0456, 0x0308),
    (0x045C, 0x043A, 0x0301),
    (0x045D, 0x0438, 0x0300),
    (0x045E, 0x0443, 0x0306),
    (0x0476, 0x0474, 0x030F),
    (0x0477, 0x0475, 0x030F),
    (0x04C1, 0x0416, 0x0306),
    (0x04C2, 0x0436, 0x0306),
    (0x04D0, 0x0410, 0x0306),
    (0x04D1, 0x0430, 0x0306),
    (0x04D2, 0x0410, 0x0308),
    (0x04D3, 0x0430, 0x0308),
    (0x04D6, 0x0415, 0x0306),
    (0x04D7, 0x0435, 0x0306),
    (0x04DA, 0x04D8, 0x0308),
    (0x04DB, 0x04D9, 0x0308),
    (0x04DC, 0x0416, 0x0308),
    (0x04DD, 0x0436, 0x0308),
    (0x04DE, 0x0417, 0x0308),
    (0x04DF, 0x0437, 0x0308),
    (0x04E2, 0x0418, 0x0304),
    (0x04E3, 0x0438, 0x0304),
    (0x04E4, 0x0418, 0x0308),
    (0x04E5, 0x0438, 0x0308),
    (0x04E6, 0x041E, 0x0308),
    (0x04E7, 0x043E, 0x0308),
    (0x04EA, 0x04E8, 0x0308),
    (0x04EB, 0x04E9, 0x0308),
    (0x04EC, 0x042D, 0x0308),
    (0x04ED, 0x044D, 0x0308),
    (0x04EE, 0x0423, 0x0304),
    (0x04EF, 0x0443, 0x0304),
    (0x04F0, 0x0423, 0x0308),
    (0x04F1, 0x0443, 0x0308),
    (0x04F2, 0x0423, 0x030B),
    (0x04F3, 0x0443, 0x030B),
    (0x04F4, 0x0427, 0x0308),
    (0x04F5, 0x0447, 0x0308),
    (0x04F8, 0x042B, 0x0308),
    (0x04F9, 0x044B, 0x0308),
    (0x0929, 0x0928, 0x093C),
    (0x0931, 0x0930, 0x093C),
    (0x0934, 0x0933, 0x093C),
    (0x0958, 0x0915, 0x093C),
    (0x0959, 0x0916, 0x093C),
    (0x095A, 0x0917, 0x093C),
    (0x095B, 0x091C, 0x093C),
    (0x095C, 0x0921, 0x093C),
    (0x095D, 0x0922, 0x093C),
    (0x095E, 0x092B, 0x093C),
    (0x095F, 0x092F, 0x093C),
    (0x1E00, 0x0041, 0x0325),
    (0x1E01, 0x0061, 0x0325),
    (0x1E02, 0x0042, 0x0307),
    (0x1E03, 0x0062, 0x0307),
    (0x1E04, 0x0042, 0x0323),
    (0x1E05, 0x0062, 0x0323),
    (0x1E06, 0x0042, 0x0331),
    (0x1E07, 0x0062, 0x0331),
    (0x1E08, 0x00C7, 0x0301),
    (0x1E09, 0x00E7, 0x0301),
    (0x1E0A, 0x0044, 0x0307),
    (0x1E0B, 0x0064, 0x0307),
    (0x1E0C, 0x0044, 0x0323),
    (0x1E0D, 0x0064, 0x0323),
    (0x1E0E, 0x0044, 0x0331),
    (0x1E0F, 0x0064, 0x0331),
    (0x1E10, 0x0044, 0x0327),
    (0x1E11, 0x0064, 0x0327),
    (0x1E12, 0x0044, 0x032D),
    (0x1E13, 0x0064, 0x032D),
    (0x1E14, 0x0112, 0x0300),
    (0x1E15, 0x0113, 0x0300),
    (0x1E16, 0x0112, 0x0301),
    (0x1E17, 0x0113, 0x0301),
    (0x1E18, 0x0045, 0x032D),
    (0x1E19, 0x0065, 0x032D),
    (0x1E1A, 0x0045, 0x0330),
    (0x1E1B, 0x0065, 0x0330),
    (0x1E1C, 0x0228, 0x0306),
    (0x1E1D, 0x0229, 0x0306),
    (0x1E1E, 0x0046, 0x0307),
    (0x1E1F, 0x0066, 0x0307),
    (0x1E20, 0x0047, 0x0304),
    (0x1E21, 0x0067, 0x0304),
    (0x1E22, 0x0048, 0x0307),
    (0x1E23, 0x0068, 0x0307),
    (0x1E24, 0x0048, 0x0323),
    (0x1E25, 0x0068, 0x0323),
    (0x1E26, 0x0048, 0x0308),
    (0x1E27, 0x0068, 0x0308),
    (0x1E28, 0x0048, 0x0327),
    (0x1E29, 0x0068, 0x0327),
    (0x1E2A, 0x0048, 0x032E),
    (0x1E2B, 0x0068, 0x032E),
    (0x1E2C, 0x0049, 0x0330),
    (0x1E2D, 0x0069, 0x0330),
    (0x1E2E, 0x00CF, 0x0301),
    (0x1E2F, 0x00EF, 0x0301),
    (0x1E30, 0x004B, 0x0301),
    (0x1E31, 0x006B, 0x0301),
    (0x1E32, 0x004B, 0x0323),
    (0x1E33, 0x006B, 0x0323),
    (0x1E34, 0x004B, 0x0331),
    (0x1E35, 0x006B, 0x0331),
    (0x1E36, 0x004C, 0x0323),
    (0x1E37, 0x006C, 0x0323),
    (0x1E38, 0x1E36, 0x0304),
    (0x1E39, 0x1E37, 0x0304),
    (0x1E3A, 0x004C, 0x0331),
    (0x1E3B, 0x006C, 0x0331),
    (0x1E3C, 0x004C, 0x032D),
    (0x1E3D, 0x006C, 0x032D),
    (0x1E3E, 0x004D, 0x0301),
    (0x1E3F, 0x006D, 0x0301),
    (0x1E40, 0x004D, 0x0307),
    (0x1E41, 0x006D, 0x0307),
    (0x1E42, 0x004D, 0x0323),
    (0x1E43, 0x006D, 0x0323),
    (0x1E44, 0x004E, 0x0307),
    (0x1E45, 0x006E, 0x0307),
    (0x1E46, 0x004E, 0x0323),
    (0x1E47, 0x006E, 0x0323),
    (0x1E48, 0x004E, 0x0331),
    (0x1E49, 0x006E, 0x0331),
    (0x1E4A, 0x004E, 0x032D),
    (0x1E4B, 0x006E, 0x032D),
    (0x1E4C, 0x00D5, 0x0301),
    (0x1E4D, 0x00F5, 0x0301),
    (0x1E4E, 0x00D5, 0x0308),
    (0x1E4F, 0x00F5, 0x0308),
    (0x1E50, 0x014C, 0x0300),
    (0x1E51, 0x014D, 0x0300),
    (0x1E52, 0x014C, 0x0301),
    (0x1E53, 0x014D, 0x0301),
    (0x1E54, 0x0050, 0x0301),
    (0x1E55, 0x0070, 0x0301),
    (0x1E56, 0x0050, 0x0307),
    (0x1E57, 0x0070, 0x0307),
    (0x1E58, 0x0052, 0x0307),
    (0x1E59, 0x0072, 0x0307),
    (0x1E5A, 0x0052, 0x0323),
    (0x1E5B, 0x0072, 0x0323),
    (0x1E5C, 0x1E5A, 0x0304),
    (0x1E5D, 0x1E5B, 0x0304),
    (0x1E5E, 0x0052, 0x0331),
    (0x1E5F, 0x0072, 0x0331),
    (0x1E60, 0x0053, 0x0307),
    (0x1E61, 0x0073, 0x0307),
    (0x1E62, 0x0053, 0x0323),
    (0x1E63, 0x0073, 0x0323),
    (0x1E64, 0x015A, 0x0307),
    (0x1E65, 0x015B, 0x0307),
    (0x1E66, 0x0160, 0x0307),
    (0x1E67, 0x0161, 0x0307),
    (0x1E68, 0x1E62, 0x0307),
    (0x1E69, 0x1E63, 0x0307),
    (0x1E6A, 0x0054, 0x0307),
    (0x1E6B, 0x0074, 0x0307),
    (0x1E6C, 0x0054, 0x0323),
    (0x1E6D, 0x0074, 0x0323),
    (0x1E6E, 0x0054, 0x0331),
    (0x1E6F, 0x0074, 0x0331),
    (0x1E70, 0x0054, 0x032D),
    (0x1E71, 0x0074, 0x032D),
    (0x1E72, 0x0055, 0x0324),
    (0x1E73, 0x0075, 0x0324),
    (0x1E74, 0x0055, 0x0330),
    (0x1E75, 0x0075, 0x0330),
    (0x1E76, 0x0055, 0x032D),
    (0x1E77, 0x0075, 0x032D),
    (0x1E78, 0x0168, 0x0301),
    (0x1E79, 0x0169, 0x0301),
    (0x1E7A, 0x016A, 0x0308),
    (0x1E7B, 0x016B, 0x0308),
    (0x1E7C, 0x0056, 0x0303),
    (0x1E7D, 0x0076, 0x0303),
    (0x1E7E, 0x0056, 0x0323),
    (0x1E7F, 0x0076, 0x0323),
    (0x1E80, 0x0057, 0x0300),
    (0x1E81, 0x0077, 0x0300),
    (0x1E82, 0x0057, 0x0301),
    (0x1E83, 0x0077, 0x0301),
    (0x1E84, 0x0057, 0x0308),
    (0x1E85, 0x0077, 0x0308),
    (0x1E86, 0x0057, 0x0307),
    (0x1E87, 0x0077, 0x0307),
    (0x1E88, 0x0057, 0x0323),
    (0x1E89, 0x0077, 0x0323),
    (0x1E8A, 0x0058, 0x0307),
    (0x1E8B, 0x0078, 0x0307),
    (0x1E8C, 0x0058, 0x0308),
    (0x1E8D, 0x0078, 0x0308),
    (0x1E8E, 0x0059, 0x0307),
    (0x1E8F, 0x0079, 0x0307),
    (0x1E90, 0x005A, 0x0302),
    (0x1E91, 0x007A, 0x0302),
    (0x1E92, 0x005A, 0x0323),
    (0x1E93, 0x007A, 0x0323),
    (0x1E94, 0x005A, 0x0331),
    (0x1E95, 0x007A, 0x0331),
    (0x1E96, 0x0068, 0x0331),
    (0x1E97, 0x0074, 0x0308),
    (0x1E98, 0x0077, 0x030A),
    (0x1E99, 0x0079, 0x030A),
    (0x1E9B, 0x017F, 0x0307),
    (0x1EA0, 0x0041, 0x0323),
    (0x1EA1, 0x0061, 0x0323),
    (0x1EA2, 0x0041, 0x0309),
    (0x1EA3, 0x0061, 0x0309),
    (0x1EA4, 0x00C2, 0x0301),
    (0x1EA5, 0x00E2, 0x0301),
    (0x1EA6, 0x00C2, 0x0300),
    (0x1EA7, 0x00E2, 0x0300),
    (0x1EA8, 0x00C2, 0x0309),
    (0x1EA9, 0x00E2, 0x0309),
    (0x1EAA, 0x00C2, 0x0303),
    (0x1EAB, 0x00E2, 0x0303),
    (0x1EAC, 0x1EA0, 0x0302),
    (0x1EAD, 0x1EA1, 0x0302),
    (0x1EAE, 0x0102, 0x0301),
    (0x1EAF, 0x0103, 0x0301),
    (0x1EB0, 0x0102, 0x0300),
    (0x1EB1, 0x0103, 0x0300),
    (0x1EB2, 0x0102, 0x0309),
    (0x1EB3, 0x0103, 0x0309),
    (0x1EB4, 0x0102, 0x0303),
    (0x1EB5, 0x0103, 0x0303),
    (0x1EB6, 0x1EA0, 0x0306),
    (0x1EB7, 0x1EA1, 0x0306),
    (0x1EB8, 0x0045, 0x0323),
    (0x1EB9, 0x0065, 0x0323),
    (0x1EBA, 0x0045, 0x0309),
    (0x1EBB, 0x0065, 0x0309),
    (0x1EBC, 0x0045, 0x0303),
    (0x1EBD, 0x0065, 0x0303),
    (0x1EBE, 0x00CA, 0x0301),
    (0x1EBF, 0x00EA, 0x0301),
    (0x1EC0, 0x00CA, 0x0300),
    (0x1EC1, 0x00EA, 0x0300),
    (0x1EC2, 0x00CA, 0x0309),
    (0x1EC3, 0x00EA, 0x0309),
    (0x1EC4, 0x00CA, 0x0303),
    (0x1EC5, 0x00EA, 0x0303),
    (0x1EC6, 0x1EB8, 0x0302),
    (0x1EC7, 0x1EB9, 0x0302),
    (0x1EC8, 0x0049, 0x0309),
    (0x1EC9, 0x0069, 0x0309),
    (0x1ECA, 0x0049, 0x0323),
    (0x1ECB, 0x0069, 0x0323),
    (0x1ECC, 0x004F, 0x0323),
    (0x1ECD, 0x006F, 0x0323),
    (0x1ECE, 0x004F, 0x0309),
    (0x1ECF, 0x006F, 0x0309),
    (0x1ED0, 0x00D4, 0x0301),
    (0x1ED1, 0x00F4, 0x0301),
    (0x1ED2, 0x00D4, 0x0300),
    (0x1ED3, 0x00F4, 0x0300),
    (0x1ED4, 0x00D4, 0x0309),
    (0x1ED5, 0x00F4, 0x0309),
    (0x1ED6, 0x00D4, 0x0303),
    (0x1ED7, 0x00F4, 0x0303),
    (0x1ED8, 0x1ECC, 0x0302),
    (0x1ED9, 0x1ECD, 0x0302),
    (0x1EDA, 0x01A0, 0x0301),
    (0x1EDB, 0x01A1, 0x0301),
    (0x1EDC, 0x01A0, 0x0300),
    (0x1EDD, 0x01A1, 0x0300),
    (0x1EDE, 0x01A0, 0x0309),
    (0x1EDF, 0x01A1, 0x0309),
    (0x1EE0, 0x01A0, 0x0303),
    (0x1EE1, 0x01A1, 0x0303),
    (0x1EE2, 0x01A0, 0x0323),
    (0x1EE3, 0x01A1, 0x0323),
    (0x1EE4, 0x0055, 0x0323),
    (0x1EE5, 0x0075, 0x0323),
    (0x1EE6, 0x0055, 0x0309),
    (0x1EE7, 0x0075, 0x0309),
    (0x1EE8, 0x01AF, 0x0301),
    (0x1EE9, 0x01B0, 0x0301),
    (0x1EEA, 0x01AF, 0x0300),
    (0x1EEB, 0x01B0, 0x0300),
    (0x1EEC, 0x01AF, 0x0309),
    (0x1EED, 0x01B0, 0x0309),
    (0x1EEE, 0x01AF, 0x0303),
    (0x1EEF, 0x01B0, 0x0303),
    (0x1EF0, 0x01AF, 0x0323),
    (0x1EF1, 0x01B0, 0x0323),
    (0x1EF2, 0x0059, 0x0300),
    (0x1EF3, 0x0079, 0x0300),
    (0x1EF4, 0x0059, 0x0323),
    (0x1EF5, 0x0079, 0x0323),
    (0x1EF6, 0x0059, 0x0309),
    (0x1EF7, 0x0079, 0x0309),
    (0x1EF8, 0x0059, 0x0303),
    (0x1EF9, 0x0079, 0x0303),
    (0x2126, 0x03A9, 0x0000),
    (0x212A, 0x004B, 0x0000),
    (0x212B, 0x00C5, 0x0000),
    (0x2ADC, 0x2ADD, 0x0338),
    (0x1D15E, 0x1D157, 0x1D165),
    (0x2F82B, 0x5317, 0x0000),
];

const NORM_COMPAT_DECOMP: &[(u32, [u32; 3])] = &[
    (0x00A0, [0x0020, 0x0000, 0x0000]),
    (0x00A8, [0x0020, 0x0308, 0x0000]),
    (0x00AA, [0x0061, 0x0000, 0x0000]),
    (0x00AF, [0x0020, 0x0304, 0x0000]),
    (0x00B2, [0x0032, 0x0000, 0x0000]),
    (0x00B3, [0x0033, 0x0000, 0x0000]),
    (0x00B4, [0x0020, 0x0301, 0x0000]),
    (0x00B5, [0x03BC, 0x0000, 0x0000]),
    (0x00B8, [0x0020, 0x0327, 0x0000]),
    (0x00B9, [0x0031, 0x0000, 0x0000]),
    (0x00BA, [0x006F, 0x0000, 0x0000]),
    (0x00BC, [0x0031, 0x2044, 0x0034]),
    (0x00BD, [0x0031, 0x2044, 0x0032]),
    (0x00BE, [0x0033, 0x2044, 0x0034]),
    (0x0132, [0x0049, 0x004A, 0x0000]),
    (0x0133, [0x0069, 0x006A, 0x0000]),
    (0x013F, [0x004C, 0x00B7, 0x0000]),
    (0x0140, [0x006C, 0x00B7, 0x0000]),
    (0x0149, [0x02BC, 0x006E, 0x0000]),
    (0x017F, [0x0073, 0x0000, 0x0000]),
    (0x01C4, [0x0044, 0x017D, 0x0000]),
    (0x01C5, [0x0044, 0x017E, 0x0000]),
    (0x01C6, [0x0064, 0x017E, 0x0000]),
    (0x01C7, [0x004C, 0x004A, 0x0000]),
    (0x01C8, [0x004C, 0x006A, 0x0000]),
    (0x01C9, [0x006C, 0x006A, 0x0000]),
    (0x01CA, [0x004E, 0x004A, 0x0000]),
    (0x01CB, [0x004E, 0x006A, 0x0000]),
    (0x01CC, [0x006E, 0x006A, 0x0000]),
    (0x01F1, [0x0044, 0x005A, 0x0000]),
    (0x01F2, [0x0044, 0x007A, 0x0000]),
    (0x01F3, [0x0064, 0x007A, 0x0000]),
    (0x037A, [0x0020, 0x0345, 0x0000]),
    (0x0384, [0x0020, 0x0301, 0x0000]),
    (0x03D0, [0x03B2, 0x0000, 0x0000]),
    (0x03D1, [0x03B8, 0x0000, 0x0000]),
    (0x03D2, [0x03A5, 0x0000, 0x0000]),
    (0x03D5, [0x03C6, 0x0000, 0x0000]),
    (0x03D6, [0x03C0, 0x0000, 0x0000]),
    (0x03F0, [0x03BA, 0x0000, 0x0000]),
    (0x03F1, [0x03C1, 0x0000, 0x0000]),
    (0x03F2, [0x03C2, 0x0000, 0x0000]),
    (0x03F4, [0x0398, 0x0000, 0x0000]),
    (0x03F5, [0x03B5, 0x0000, 0x0000]),
    (0x03F9, [0x03A3, 0x0000, 0x0000]),
    (0x1E9A, [0x0061, 0x02BE, 0x0000]),
    (0x2120, [0x0053, 0x004D, 0x0000]),
    (0x2121, [0x0054, 0x0045, 0x004C]),
    (0x2122, [0x0054, 0x004D, 0x0000]),
    (0x2124, [0x005A, 0x0000, 0x0000]),
    (0x2128, [0x005A, 0x0000, 0x0000]),
    (0x212C, [0x0042, 0x0000, 0x0000]),
    (0x212D, [0x0043, 0x0000, 0x0000]),
    (0x212F, [0x0065, 0x0000, 0x0000]),
    (0xFB00, [0x0066, 0x0066, 0x0000]),
    (0xFB01, [0x0066, 0x0069, 0x0000]),
    (0xFB02, [0x0066, 0x006C, 0x0000]),
    (0xFB03, [0x0066, 0x0066, 0x0069]),
    (0xFB04, [0x0066, 0x0066, 0x006C]),
    (0xFB05, [0x017F, 0x0074, 0x0000]),
    (0xFB06, [0x0073, 0x0074, 0x0000]),
];

const NORM_CANON_COMP: &[(u32, u32, u32)] = &[
    (0x0041, 0x0300, 0x00C0),
    (0x0041, 0x0301, 0x00C1),
    (0x0041, 0x0302, 0x00C2),
    (0x0041, 0x0303, 0x00C3),
    (0x0041, 0x0304, 0x0100),
    (0x0041, 0x0306, 0x0102),
    (0x0041, 0x0307, 0x0226),
    (0x0041, 0x0308, 0x00C4),
    (0x0041, 0x0309, 0x1EA2),
    (0x0041, 0x030A, 0x00C5),
    (0x0041, 0x030C, 0x01CD),
    (0x0041, 0x030F, 0x0200),
    (0x0041, 0x0311, 0x0202),
    (0x0041, 0x0323, 0x1EA0),
    (0x0041, 0x0325, 0x1E00),
    (0x0041, 0x0328, 0x0104),
    (0x0042, 0x0307, 0x1E02),
    (0x0042, 0x0323, 0x1E04),
    (0x0042, 0x0331, 0x1E06),
    (0x0043, 0x0301, 0x0106),
    (0x0043, 0x0302, 0x0108),
    (0x0043, 0x0307, 0x010A),
    (0x0043, 0x030C, 0x010C),
    (0x0043, 0x0327, 0x00C7),
    (0x0044, 0x0307, 0x1E0A),
    (0x0044, 0x030C, 0x010E),
    (0x0044, 0x0323, 0x1E0C),
    (0x0044, 0x0327, 0x1E10),
    (0x0044, 0x032D, 0x1E12),
    (0x0044, 0x0331, 0x1E0E),
    (0x0045, 0x0300, 0x00C8),
    (0x0045, 0x0301, 0x00C9),
    (0x0045, 0x0302, 0x00CA),
    (0x0045, 0x0303, 0x1EBC),
    (0x0045, 0x0304, 0x0112),
    (0x0045, 0x0306, 0x0114),
    (0x0045, 0x0307, 0x0116),
    (0x0045, 0x0308, 0x00CB),
    (0x0045, 0x0309, 0x1EBA),
    (0x0045, 0x030C, 0x011A),
    (0x0045, 0x030F, 0x0204),
    (0x0045, 0x0311, 0x0206),
    (0x0045, 0x0323, 0x1EB8),
    (0x0045, 0x0327, 0x0228),
    (0x0045, 0x0328, 0x0118),
    (0x0045, 0x032D, 0x1E18),
    (0x0045, 0x0330, 0x1E1A),
    (0x0046, 0x0307, 0x1E1E),
    (0x0047, 0x0301, 0x01F4),
    (0x0047, 0x0302, 0x011C),
    (0x0047, 0x0304, 0x1E20),
    (0x0047, 0x0306, 0x011E),
    (0x0047, 0x0307, 0x0120),
    (0x0047, 0x030C, 0x01E6),
    (0x0047, 0x0327, 0x0122),
    (0x0048, 0x0302, 0x0124),
    (0x0048, 0x0307, 0x1E22),
    (0x0048, 0x0308, 0x1E26),
    (0x0048, 0x030C, 0x021E),
    (0x0048, 0x0323, 0x1E24),
    (0x0048, 0x0327, 0x1E28),
    (0x0048, 0x032E, 0x1E2A),
    (0x0049, 0x0300, 0x00CC),
    (0x0049, 0x0301, 0x00CD),
    (0x0049, 0x0302, 0x00CE),
    (0x0049, 0x0303, 0x0128),
    (0x0049, 0x0304, 0x012A),
    (0x0049, 0x0306, 0x012C),
    (0x0049, 0x0307, 0x0130),
    (0x0049, 0x0308, 0x00CF),
    (0x0049, 0x0309, 0x1EC8),
    (0x0049, 0x030C, 0x01CF),
    (0x0049, 0x030F, 0x0208),
    (0x0049, 0x0311, 0x020A),
    (0x0049, 0x0323, 0x1ECA),
    (0x0049, 0x0328, 0x012E),
    (0x0049, 0x0330, 0x1E2C),
    (0x004A, 0x0302, 0x0134),
    (0x004B, 0x0301, 0x1E30),
    (0x004B, 0x030C, 0x01E8),
    (0x004B, 0x0323, 0x1E32),
    (0x004B, 0x0327, 0x0136),
    (0x004B, 0x0331, 0x1E34),
    (0x004C, 0x0301, 0x0139),
    (0x004C, 0x030C, 0x013D),
    (0x004C, 0x0323, 0x1E36),
    (0x004C, 0x0327, 0x013B),
    (0x004C, 0x032D, 0x1E3C),
    (0x004C, 0x0331, 0x1E3A),
    (0x004D, 0x0301, 0x1E3E),
    (0x004D, 0x0307, 0x1E40),
    (0x004D, 0x0323, 0x1E42),
    (0x004E, 0x0300, 0x01F8),
    (0x004E, 0x0301, 0x0143),
    (0x004E, 0x0303, 0x00D1),
    (0x004E, 0x0307, 0x1E44),
    (0x004E, 0x030C, 0x0147),
    (0x004E, 0x0323, 0x1E46),
    (0x004E, 0x0327, 0x0145),
    (0x004E, 0x032D, 0x1E4A),
    (0x004E, 0x0331, 0x1E48),
    (0x004F, 0x0300, 0x00D2),
    (0x004F, 0x0301, 0x00D3),
    (0x004F, 0x0302, 0x00D4),
    (0x004F, 0x0303, 0x00D5),
    (0x004F, 0x0304, 0x014C),
    (0x004F, 0x0306, 0x014E),
    (0x004F, 0x0307, 0x022E),
    (0x004F, 0x0308, 0x00D6),
    (0x004F, 0x0309, 0x1ECE),
    (0x004F, 0x030B, 0x0150),
    (0x004F, 0x030C, 0x01D1),
    (0x004F, 0x030F, 0x020C),
    (0x004F, 0x0311, 0x020E),
    (0x004F, 0x031B, 0x01A0),
    (0x004F, 0x0323, 0x1ECC),
    (0x004F, 0x0328, 0x01EA),
    (0x0050, 0x0301, 0x1E54),
    (0x0050, 0x0307, 0x1E56),
    (0x0052, 0x0301, 0x0154),
    (0x0052, 0x0307, 0x1E58),
    (0x0052, 0x030C, 0x0158),
    (0x0052, 0x030F, 0x0210),
    (0x0052, 0x0311, 0x0212),
    (0x0052, 0x0323, 0x1E5A),
    (0x0052, 0x0327, 0x0156),
    (0x0052, 0x0331, 0x1E5E),
    (0x0053, 0x0301, 0x015A),
    (0x0053, 0x0302, 0x015C),
    (0x0053, 0x0307, 0x1E60),
    (0x0053, 0x030C, 0x0160),
    (0x0053, 0x0323, 0x1E62),
    (0x0053, 0x0326, 0x0218),
    (0x0053, 0x0327, 0x015E),
    (0x0054, 0x0307, 0x1E6A),
    (0x0054, 0x030C, 0x0164),
    (0x0054, 0x0323, 0x1E6C),
    (0x0054, 0x0326, 0x021A),
    (0x0054, 0x0327, 0x0162),
    (0x0054, 0x032D, 0x1E70),
    (0x0054, 0x0331, 0x1E6E),
    (0x0055, 0x0300, 0x00D9),
    (0x0055, 0x0301, 0x00DA),
    (0x0055, 0x0302, 0x00DB),
    (0x0055, 0x0303, 0x0168),
    (0x0055, 0x0304, 0x016A),
    (0x0055, 0x0306, 0x016C),
    (0x0055, 0x0308, 0x00DC),
    (0x0055, 0x0309, 0x1EE6),
    (0x0055, 0x030A, 0x016E),
    (0x0055, 0x030B, 0x0170),
    (0x0055, 0x030C, 0x01D3),
    (0x0055, 0x030F, 0x0214),
    (0x0055, 0x0311, 0x0216),
    (0x0055, 0x031B, 0x01AF),
    (0x0055, 0x0323, 0x1EE4),
    (0x0055, 0x0324, 0x1E72),
    (0x0055, 0x0328, 0x0172),
    (0x0055, 0x032D, 0x1E76),
    (0x0055, 0x0330, 0x1E74),
    (0x0056, 0x0303, 0x1E7C),
    (0x0056, 0x0323, 0x1E7E),
    (0x0057, 0x0300, 0x1E80),
    (0x0057, 0x0301, 0x1E82),
    (0x0057, 0x0302, 0x0174),
    (0x0057, 0x0307, 0x1E86),
    (0x0057, 0x0308, 0x1E84),
    (0x0057, 0x0323, 0x1E88),
    (0x0058, 0x0307, 0x1E8A),
    (0x0058, 0x0308, 0x1E8C),
    (0x0059, 0x0300, 0x1EF2),
    (0x0059, 0x0301, 0x00DD),
    (0x0059, 0x0302, 0x0176),
    (0x0059, 0x0303, 0x1EF8),
    (0x0059, 0x0304, 0x0232),
    (0x0059, 0x0307, 0x1E8E),
    (0x0059, 0x0308, 0x0178),
    (0x0059, 0x0309, 0x1EF6),
    (0x0059, 0x0323, 0x1EF4),
    (0x005A, 0x0301, 0x0179),
    (0x005A, 0x0302, 0x1E90),
    (0x005A, 0x0307, 0x017B),
    (0x005A, 0x030C, 0x017D),
    (0x005A, 0x0323, 0x1E92),
    (0x005A, 0x0331, 0x1E94),
    (0x0061, 0x0300, 0x00E0),
    (0x0061, 0x0301, 0x00E1),
    (0x0061, 0x0302, 0x00E2),
    (0x0061, 0x0303, 0x00E3),
    (0x0061, 0x0304, 0x0101),
    (0x0061, 0x0306, 0x0103),
    (0x0061, 0x0307, 0x0227),
    (0x0061, 0x0308, 0x00E4),
    (0x0061, 0x0309, 0x1EA3),
    (0x0061, 0x030A, 0x00E5),
    (0x0061, 0x030C, 0x01CE),
    (0x0061, 0x030F, 0x0201),
    (0x0061, 0x0311, 0x0203),
    (0x0061, 0x0323, 0x1EA1),
    (0x0061, 0x0325, 0x1E01),
    (0x0061, 0x0328, 0x0105),
    (0x0062, 0x0307, 0x1E03),
    (0x0062, 0x0323, 0x1E05),
    (0x0062, 0x0331, 0x1E07),
    (0x0063, 0x0301, 0x0107),
    (0x0063, 0x0302, 0x0109),
    (0x0063, 0x0307, 0x010B),
    (0x0063, 0x030C, 0x010D),
    (0x0063, 0x0327, 0x00E7),
    (0x0064, 0x0307, 0x1E0B),
    (0x0064, 0x030C, 0x010F),
    (0x0064, 0x0323, 0x1E0D),
    (0x0064, 0x0327, 0x1E11),
    (0x0064, 0x032D, 0x1E13),
    (0x0064, 0x0331, 0x1E0F),
    (0x0065, 0x0300, 0x00E8),
    (0x0065, 0x0301, 0x00E9),
    (0x0065, 0x0302, 0x00EA),
    (0x0065, 0x0303, 0x1EBD),
    (0x0065, 0x0304, 0x0113),
    (0x0065, 0x0306, 0x0115),
    (0x0065, 0x0307, 0x0117),
    (0x0065, 0x0308, 0x00EB),
    (0x0065, 0x0309, 0x1EBB),
    (0x0065, 0x030C, 0x011B),
    (0x0065, 0x030F, 0x0205),
    (0x0065, 0x0311, 0x0207),
    (0x0065, 0x0323, 0x1EB9),
    (0x0065, 0x0327, 0x0229),
    (0x0065, 0x0328, 0x0119),
    (0x0065, 0x032D, 0x1E19),
    (0x0065, 0x0330, 0x1E1B),
    (0x0066, 0x0307, 0x1E1F),
    (0x0067, 0x0301, 0x01F5),
    (0x0067, 0x0302, 0x011D),
    (0x0067, 0x0304, 0x1E21),
    (0x0067, 0x0306, 0x011F),
    (0x0067, 0x0307, 0x0121),
    (0x0067, 0x030C, 0x01E7),
    (0x0067, 0x0327, 0x0123),
    (0x0068, 0x0302, 0x0125),
    (0x0068, 0x0307, 0x1E23),
    (0x0068, 0x0308, 0x1E27),
    (0x0068, 0x030C, 0x021F),
    (0x0068, 0x0323, 0x1E25),
    (0x0068, 0x0327, 0x1E29),
    (0x0068, 0x032E, 0x1E2B),
    (0x0068, 0x0331, 0x1E96),
    (0x0069, 0x0300, 0x00EC),
    (0x0069, 0x0301, 0x00ED),
    (0x0069, 0x0302, 0x00EE),
    (0x0069, 0x0303, 0x0129),
    (0x0069, 0x0304, 0x012B),
    (0x0069, 0x0306, 0x012D),
    (0x0069, 0x0308, 0x00EF),
    (0x0069, 0x0309, 0x1EC9),
    (0x0069, 0x030C, 0x01D0),
    (0x0069, 0x030F, 0x0209),
    (0x0069, 0x0311, 0x020B),
    (0x0069, 0x0323, 0x1ECB),
    (0x0069, 0x0328, 0x012F),
    (0x0069, 0x0330, 0x1E2D),
    (0x006A, 0x0302, 0x0135),
    (0x006A, 0x030C, 0x01F0),
    (0x006B, 0x0301, 0x1E31),
    (0x006B, 0x030C, 0x01E9),
    (0x006B, 0x0323, 0x1E33),
    (0x006B, 0x0327, 0x0137),
    (0x006B, 0x0331, 0x1E35),
    (0x006C, 0x0301, 0x013A),
    (0x006C, 0x030C, 0x013E),
    (0x006C, 0x0323, 0x1E37),
    (0x006C, 0x0327, 0x013C),
    (0x006C, 0x032D, 0x1E3D),
    (0x006C, 0x0331, 0x1E3B),
    (0x006D, 0x0301, 0x1E3F),
    (0x006D, 0x0307, 0x1E41),
    (0x006D, 0x0323, 0x1E43),
    (0x006E, 0x0300, 0x01F9),
    (0x006E, 0x0301, 0x0144),
    (0x006E, 0x0303, 0x00F1),
    (0x006E, 0x0307, 0x1E45),
    (0x006E, 0x030C, 0x0148),
    (0x006E, 0x0323, 0x1E47),
    (0x006E, 0x0327, 0x0146),
    (0x006E, 0x032D, 0x1E4B),
    (0x006E, 0x0331, 0x1E49),
    (0x006F, 0x0300, 0x00F2),
    (0x006F, 0x0301, 0x00F3),
    (0x006F, 0x0302, 0x00F4),
    (0x006F, 0x0303, 0x00F5),
    (0x006F, 0x0304, 0x014D),
    (0x006F, 0x0306, 0x014F),
    (0x006F, 0x0307, 0x022F),
    (0x006F, 0x0308, 0x00F6),
    (0x006F, 0x0309, 0x1ECF),
    (0x006F, 0x030B, 0x0151),
    (0x006F, 0x030C, 0x01D2),
    (0x006F, 0x030F, 0x020D),
    (0x006F, 0x0311, 0x020F),
    (0x006F, 0x031B, 0x01A1),
    (0x006F, 0x0323, 0x1ECD),
    (0x006F, 0x0328, 0x01EB),
    (0x0070, 0x0301, 0x1E55),
    (0x0070, 0x0307, 0x1E57),
    (0x0072, 0x0301, 0x0155),
    (0x0072, 0x0307, 0x1E59),
    (0x0072, 0x030C, 0x0159),
    (0x0072, 0x030F, 0x0211),
    (0x0072, 0x0311, 0x0213),
    (0x0072, 0x0323, 0x1E5B),
    (0x0072, 0x0327, 0x0157),
    (0x0072, 0x0331, 0x1E5F),
    (0x0073, 0x0301, 0x015B),
    (0x0073, 0x0302, 0x015D),
    (0x0073, 0x0307, 0x1E61),
    (0x0073, 0x030C, 0x0161),
    (0x0073, 0x0323, 0x1E63),
    (0x0073, 0x0326, 0x0219),
    (0x0073, 0x0327, 0x015F),
    (0x0074, 0x0307, 0x1E6B),
    (0x0074, 0x0308, 0x1E97),
    (0x0074, 0x030C, 0x0165),
    (0x0074, 0x0323, 0x1E6D),
    (0x0074, 0x0326, 0x021B),
    (0x0074, 0x0327, 0x0163),
    (0x0074, 0x032D, 0x1E71),
    (0x0074, 0x0331, 0x1E6F),
    (0x0075, 0x0300, 0x00F9),
    (0x0075, 0x0301, 0x00FA),
    (0x0075, 0x0302, 0x00FB),
    (0x0075, 0x0303, 0x0169),
    (0x0075, 0x0304, 0x016B),
    (0x0075, 0x0306, 0x016D),
    (0x0075, 0x0308, 0x00FC),
    (0x0075, 0x0309, 0x1EE7),
    (0x0075, 0x030A, 0x016F),
    (0x0075, 0x030B, 0x0171),
    (0x0075, 0x030C, 0x01D4),
    (0x0075, 0x030F, 0x0215),
    (0x0075, 0x0311, 0x0217),
    (0x0075, 0x031B, 0x01B0),
    (0x0075, 0x0323, 0x1EE5),
    (0x0075, 0x0324, 0x1E73),
    (0x0075, 0x0328, 0x0173),
    (0x0075, 0x032D, 0x1E77),
    (0x0075, 0x0330, 0x1E75),
    (0x0076, 0x0303, 0x1E7D),
    (0x0076, 0x0323, 0x1E7F),
    (0x0077, 0x0300, 0x1E81),
    (0x0077, 0x0301, 0x1E83),
    (0x0077, 0x0302, 0x0175),
    (0x0077, 0x0307, 0x1E87),
    (0x0077, 0x0308, 0x1E85),
    (0x0077, 0x030A, 0x1E98),
    (0x0077, 0x0323, 0x1E89),
    (0x0078, 0x0307, 0x1E8B),
    (0x0078, 0x0308, 0x1E8D),
    (0x0079, 0x0300, 0x1EF3),
    (0x0079, 0x0301, 0x00FD),
    (0x0079, 0x0302, 0x0177),
    (0x0079, 0x0303, 0x1EF9),
    (0x0079, 0x0304, 0x0233),
    (0x0079, 0x0307, 0x1E8F),
    (0x0079, 0x0308, 0x00FF),
    (0x0079, 0x0309, 0x1EF7),
    (0x0079, 0x030A, 0x1E99),
    (0x0079, 0x0323, 0x1EF5),
    (0x007A, 0x0301, 0x017A),
    (0x007A, 0x0302, 0x1E91),
    (0x007A, 0x0307, 0x017C),
    (0x007A, 0x030C, 0x017E),
    (0x007A, 0x0323, 0x1E93),
    (0x007A, 0x0331, 0x1E95),
    (0x00A8, 0x0301, 0x0385),
    (0x00C2, 0x0300, 0x1EA6),
    (0x00C2, 0x0301, 0x1EA4),
    (0x00C2, 0x0303, 0x1EAA),
    (0x00C2, 0x0309, 0x1EA8),
    (0x00C4, 0x0304, 0x01DE),
    (0x00C5, 0x0301, 0x01FA),
    (0x00C6, 0x0301, 0x01FC),
    (0x00C6, 0x0304, 0x01E2),
    (0x00C7, 0x0301, 0x1E08),
    (0x00CA, 0x0300, 0x1EC0),
    (0x00CA, 0x0301, 0x1EBE),
    (0x00CA, 0x0303, 0x1EC4),
    (0x00CA, 0x0309, 0x1EC2),
    (0x00CF, 0x0301, 0x1E2E),
    (0x00D4, 0x0300, 0x1ED2),
    (0x00D4, 0x0301, 0x1ED0),
    (0x00D4, 0x0303, 0x1ED6),
    (0x00D4, 0x0309, 0x1ED4),
    (0x00D5, 0x0301, 0x1E4C),
    (0x00D5, 0x0304, 0x022C),
    (0x00D5, 0x0308, 0x1E4E),
    (0x00D6, 0x0304, 0x022A),
    (0x00D8, 0x0301, 0x01FE),
    (0x00DC, 0x0300, 0x01DB),
    (0x00DC, 0x0301, 0x01D7),
    (0x00DC, 0x0304, 0x01D5),
    (0x00DC, 0x030C, 0x01D9),
    (0x00E2, 0x0300, 0x1EA7),
    (0x00E2, 0x0301, 0x1EA5),
    (0x00E2, 0x0303, 0x1EAB),
    (0x00E2, 0x0309, 0x1EA9),
    (0x00E4, 0x0304, 0x01DF),
    (0x00E5, 0x0301, 0x01FB),
    (0x00E6, 0x0301, 0x01FD),
    (0x00E6, 0x0304, 0x01E3),
    (0x00E7, 0x0301, 0x1E09),
    (0x00EA, 0x0300, 0x1EC1),
    (0x00EA, 0x0301, 0x1EBF),
    (0x00EA, 0x0303, 0x1EC5),
    (0x00EA, 0x0309, 0x1EC3),
    (0x00EF, 0x0301, 0x1E2F),
    (0x00F4, 0x0300, 0x1ED3),
    (0x00F4, 0x0301, 0x1ED1),
    (0x00F4, 0x0303, 0x1ED7),
    (0x00F4, 0x0309, 0x1ED5),
    (0x00F5, 0x0301, 0x1E4D),
    (0x00F5, 0x0304, 0x022D),
    (0x00F5, 0x0308, 0x1E4F),
    (0x00F6, 0x0304, 0x022B),
    (0x00F8, 0x0301, 0x01FF),
    (0x00FC, 0x0300, 0x01DC),
    (0x00FC, 0x0301, 0x01D8),
    (0x00FC, 0x0304, 0x01D6),
    (0x00FC, 0x030C, 0x01DA),
    (0x0102, 0x0300, 0x1EB0),
    (0x0102, 0x0301, 0x1EAE),
    (0x0102, 0x0303, 0x1EB4),
    (0x0102, 0x0309, 0x1EB2),
    (0x0103, 0x0300, 0x1EB1),
    (0x0103, 0x0301, 0x1EAF),
    (0x0103, 0x0303, 0x1EB5),
    (0x0103, 0x0309, 0x1EB3),
    (0x0112, 0x0300, 0x1E14),
    (0x0112, 0x0301, 0x1E16),
    (0x0113, 0x0300, 0x1E15),
    (0x0113, 0x0301, 0x1E17),
    (0x014C, 0x0300, 0x1E50),
    (0x014C, 0x0301, 0x1E52),
    (0x014D, 0x0300, 0x1E51),
    (0x014D, 0x0301, 0x1E53),
    (0x015A, 0x0307, 0x1E64),
    (0x015B, 0x0307, 0x1E65),
    (0x0160, 0x0307, 0x1E66),
    (0x0161, 0x0307, 0x1E67),
    (0x0168, 0x0301, 0x1E78),
    (0x0169, 0x0301, 0x1E79),
    (0x016A, 0x0308, 0x1E7A),
    (0x016B, 0x0308, 0x1E7B),
    (0x017F, 0x0307, 0x1E9B),
    (0x01A0, 0x0300, 0x1EDC),
    (0x01A0, 0x0301, 0x1EDA),
    (0x01A0, 0x0303, 0x1EE0),
    (0x01A0, 0x0309, 0x1EDE),
    (0x01A0, 0x0323, 0x1EE2),
    (0x01A1, 0x0300, 0x1EDD),
    (0x01A1, 0x0301, 0x1EDB),
    (0x01A1, 0x0303, 0x1EE1),
    (0x01A1, 0x0309, 0x1EDF),
    (0x01A1, 0x0323, 0x1EE3),
    (0x01AF, 0x0300, 0x1EEA),
    (0x01AF, 0x0301, 0x1EE8),
    (0x01AF, 0x0303, 0x1EEE),
    (0x01AF, 0x0309, 0x1EEC),
    (0x01AF, 0x0323, 0x1EF0),
    (0x01B0, 0x0300, 0x1EEB),
    (0x01B0, 0x0301, 0x1EE9),
    (0x01B0, 0x0303, 0x1EEF),
    (0x01B0, 0x0309, 0x1EED),
    (0x01B0, 0x0323, 0x1EF1),
    (0x01B7, 0x030C, 0x01EE),
    (0x01EA, 0x0304, 0x01EC),
    (0x01EB, 0x0304, 0x01ED),
    (0x0226, 0x0304, 0x01E0),
    (0x0227, 0x0304, 0x01E1),
    (0x0228, 0x0306, 0x1E1C),
    (0x0229, 0x0306, 0x1E1D),
    (0x022E, 0x0304, 0x0230),
    (0x022F, 0x0304, 0x0231),
    (0x0292, 0x030C, 0x01EF),
    (0x0391, 0x0301, 0x0386),
    (0x0395, 0x0301, 0x0388),
    (0x0397, 0x0301, 0x0389),
    (0x0399, 0x0301, 0x038A),
    (0x0399, 0x0308, 0x03AA),
    (0x039F, 0x0301, 0x038C),
    (0x03A5, 0x0301, 0x038E),
    (0x03A5, 0x0308, 0x03AB),
    (0x03A9, 0x0301, 0x038F),
    (0x03B1, 0x0301, 0x03AC),
    (0x03B5, 0x0301, 0x03AD),
    (0x03B7, 0x0301, 0x03AE),
    (0x03B9, 0x0301, 0x03AF),
    (0x03B9, 0x0308, 0x03CA),
    (0x03BF, 0x0301, 0x03CC),
    (0x03C5, 0x0301, 0x03CD),
    (0x03C5, 0x0308, 0x03CB),
    (0x03C9, 0x0301, 0x03CE),
    (0x03CA, 0x0301, 0x0390),
    (0x03CB, 0x0301, 0x03B0),
    (0x03D2, 0x0301, 0x03D3),
    (0x03D2, 0x0308, 0x03D4),
    (0x0406, 0x0308, 0x0407),
    (0x0410, 0x0306, 0x04D0),
    (0x0410, 0x0308, 0x04D2),
    (0x0413, 0x0301, 0x0403),
    (0x0415, 0x0300, 0x0400),
    (0x0415, 0x0306, 0x04D6),
    (0x0415, 0x0308, 0x0401),
    (0x0416, 0x0306, 0x04C1),
    (0x0416, 0x0308, 0x04DC),
    (0x0417, 0x0308, 0x04DE),
    (0x0418, 0x0300, 0x040D),
    (0x0418, 0x0304, 0x04E2),
    (0x0418, 0x0306, 0x0419),
    (0x0418, 0x0308, 0x04E4),
    (0x041A, 0x0301, 0x040C),
    (0x041E, 0x0308, 0x04E6),
    (0x0423, 0x0304, 0x04EE),
    (0x0423, 0x0306, 0x040E),
    (0x0423, 0x0308, 0x04F0),
    (0x0423, 0x030B, 0x04F2),
    (0x0427, 0x0308, 0x04F4),
    (0x042B, 0x0308, 0x04F8),
    (0x042D, 0x0308, 0x04EC),
    (0x0430, 0x0306, 0x04D1),
    (0x0430, 0x0308, 0x04D3),
    (0x0433, 0x0301, 0x0453),
    (0x0435, 0x0300, 0x0450),
    (0x0435, 0x0306, 0x04D7),
    (0x0435, 0x0308, 0x0451),
    (0x0436, 0x0306, 0x04C2),
    (0x0436, 0x0308, 0x04DD),
    (0x0437, 0x0308, 0x04DF),
    (0x0438, 0x0300, 0x045D),
    (0x0438, 0x0304, 0x04E3),
    (0x0438, 0x0306, 0x0439),
    (0x0438, 0x0308, 0x04E5),
    (0x043A, 0x0301, 0x045C),
    (0x043E, 0x0308, 0x04E7),
    (0x0443, 0x0304, 0x04EF),
    (0x0443, 0x0306, 0x045E),
    (0x0443, 0x0308, 0x04F1),
    (0x0443, 0x030B, 0x04F3),
    (0x0447, 0x0308, 0x04F5),
    (0x044B, 0x0308, 0x04F9),
    (0x044D, 0x0308, 0x04ED),
    (0x0456, 0x0308, 0x0457),
    (0x0474, 0x030F, 0x0476),
    (0x0475, 0x030F, 0x0477),
    (0x04D8, 0x0308, 0x04DA),
    (0x04D9, 0x0308, 0x04DB),
    (0x04E8, 0x0308, 0x04EA),
    (0x04E9, 0x0308, 0x04EB),
    (0x0928, 0x093C, 0x0929),
    (0x0930, 0x093C, 0x0931),
    (0x0933, 0x093C, 0x0934),
    (0x1E36, 0x0304, 0x1E38),
    (0x1E37, 0x0304, 0x1E39),
    (0x1E5A, 0x0304, 0x1E5C),
    (0x1E5B, 0x0304, 0x1E5D),
    (0x1E62, 0x0307, 0x1E68),
    (0x1E63, 0x0307, 0x1E69),
    (0x1EA0, 0x0302, 0x1EAC),
    (0x1EA0, 0x0306, 0x1EB6),
    (0x1EA1, 0x0302, 0x1EAD),
    (0x1EA1, 0x0306, 0x1EB7),
    (0x1EB8, 0x0302, 0x1EC6),
    (0x1EB9, 0x0302, 0x1EC7),
    (0x1ECC, 0x0302, 0x1ED8),
    (0x1ECD, 0x0302, 0x1ED9),
];

fn norm_ccc(cp: u32) -> u8 {
    let mut lo = 0usize;
    let mut hi = NORM_CCC.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let (start, end, ccc) = NORM_CCC[mid];
        if cp < start {
            hi = mid;
        } else if cp > end {
            lo = mid + 1;
        } else {
            return ccc;
        }
    }
    0
}

fn norm_decompose_cp(cp: u32, compat: bool, out: &mut Vec<u32>) {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const V_COUNT: u32 = 21;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = V_COUNT * T_COUNT;
    const S_COUNT: u32 = 19 * N_COUNT;

    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let s_index = cp - S_BASE;
        let l = L_BASE + s_index / N_COUNT;
        let v = V_BASE + (s_index % N_COUNT) / T_COUNT;
        let t = s_index % T_COUNT;
        out.push(l);
        out.push(v);
        if t != 0 {
            out.push(T_BASE + t);
        }
        return;
    }
    if compat && (0xFF01..=0xFF5E).contains(&cp) {
        out.push(cp - 0xFEE0);
        return;
    }
    if let Ok(idx) = NORM_CANON_DECOMP.binary_search_by_key(&cp, |entry| entry.0) {
        let (_, a, b) = NORM_CANON_DECOMP[idx];
        norm_decompose_cp(a, compat, out);
        if b != 0 {
            norm_decompose_cp(b, compat, out);
        }
        return;
    }
    if compat && let Ok(idx) = NORM_COMPAT_DECOMP.binary_search_by_key(&cp, |entry| entry.0) {
        let (_, targets) = NORM_COMPAT_DECOMP[idx];
        for t in targets {
            if t != 0 {
                norm_decompose_cp(t, compat, out);
            }
        }
        return;
    }
    out.push(cp);
}

fn norm_reorder(buf: &mut [u32]) {
    let mut i = 0usize;
    while i < buf.len() {
        if norm_ccc(buf[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < buf.len() && norm_ccc(buf[i]) != 0 {
            i += 1;
        }
        for j in (start + 1)..i {
            let key = buf[j];
            let key_ccc = norm_ccc(key);
            let mut k = j;
            while k > start && norm_ccc(buf[k - 1]) > key_ccc {
                buf[k] = buf[k - 1];
                k -= 1;
            }
            buf[k] = key;
        }
    }
}

fn norm_compose_pair(a: u32, b: u32) -> Option<u32> {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const L_COUNT: u32 = 19;
    const V_COUNT: u32 = 21;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = V_COUNT * T_COUNT;
    const S_COUNT: u32 = L_COUNT * N_COUNT;

    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        let l_index = a - L_BASE;
        let v_index = b - V_BASE;
        return Some(S_BASE + (l_index * V_COUNT + v_index) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && (a - S_BASE).is_multiple_of(T_COUNT)
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return Some(a + (b - T_BASE));
    }
    NORM_CANON_COMP
        .binary_search_by_key(&(a, b), |entry| (entry.0, entry.1))
        .ok()
        .map(|idx| NORM_CANON_COMP[idx].2)
}

fn norm_compose(buf: &mut Vec<u32>) {
    if buf.len() < 2 {
        return;
    }
    let mut starter_idx = 0usize;
    let mut starter_cp = buf[0];
    let mut last_ccc = norm_ccc(starter_cp);
    let mut write_idx = 1usize;

    for read_idx in 1..buf.len() {
        let ch = buf[read_idx];
        let ccc = norm_ccc(ch);
        if (last_ccc == 0 || last_ccc < ccc)
            && norm_ccc(starter_cp) == 0
            && let Some(composed) = norm_compose_pair(starter_cp, ch)
        {
            buf[starter_idx] = composed;
            starter_cp = composed;
            continue;
        }
        if ccc == 0 {
            starter_idx = write_idx;
            starter_cp = ch;
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        buf[write_idx] = ch;
        write_idx += 1;
    }
    buf.truncate(write_idx);
}

pub(crate) fn unicode_normalize(s: &str, form: NormForm) -> String {
    let compat = matches!(form, NormForm::Nfkc | NormForm::Nfkd);
    let compose = matches!(form, NormForm::Nfc | NormForm::Nfkc);
    let mut buf = Vec::with_capacity(s.len());
    for ch in s.chars() {
        norm_decompose_cp(ch as u32, compat, &mut buf);
    }
    norm_reorder(&mut buf);
    if compose {
        norm_compose(&mut buf);
    }
    let mut out = String::with_capacity(s.len());
    for cp in buf {
        if let Some(ch) = char::from_u32(cp) {
            out.push(ch);
        }
    }
    out
}

fn str_normalize(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = require_string_this(vm, this)?;
    vm.push_root(this);
    let form_arg = args.first().copied().unwrap_or(JsValue::undefined());
    let form = if form_arg.is_undefined() {
        NormForm::Nfc
    } else {
        match to_string_checked(vm, form_arg)?.as_str() {
            "NFC" => NormForm::Nfc,
            "NFD" => NormForm::Nfd,
            "NFKC" => NormForm::Nfkc,
            "NFKD" => NormForm::Nfkd,
            _ => {
                return Err(EcmaError::RangeError(
                    "The normalization form should be one of NFC, NFD, NFKC, NFKD.".into(),
                ));
            }
        }
    };
    let this_h = string_handle(this)?;
    if vm.heap.string_has_lone_surrogate(this_h) {
        let units = vm.heap.collect_utf16_units(this_h);
        let mut out = Vec::with_capacity(units.len());
        let mut chunk = Vec::new();
        let mut i = 0;
        while i < units.len() {
            let u = units[i];
            if crate::heap::is_high_surrogate(u) {
                if i + 1 < units.len() && crate::heap::is_low_surrogate(units[i + 1]) {
                    chunk.push(u);
                    chunk.push(units[i + 1]);
                    i += 2;
                    continue;
                }
                if !chunk.is_empty() {
                    let norm = unicode_normalize(&String::from_utf16_lossy(&chunk), form);
                    out.extend(norm.encode_utf16());
                    chunk.clear();
                }
                out.push(u);
                i += 1;
            } else if crate::heap::is_low_surrogate(u) {
                if !chunk.is_empty() {
                    let norm = unicode_normalize(&String::from_utf16_lossy(&chunk), form);
                    out.extend(norm.encode_utf16());
                    chunk.clear();
                }
                out.push(u);
                i += 1;
            } else {
                chunk.push(u);
                i += 1;
            }
        }
        if !chunk.is_empty() {
            let norm = unicode_normalize(&String::from_utf16_lossy(&chunk), form);
            out.extend(norm.encode_utf16());
        }
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    let (s, is_ascii) = receiver_str_info(vm, this)?;
    if is_ascii || s.is_ascii() {
        return Ok(this);
    }
    let normalized = unicode_normalize(&s, form);
    vm.heap.alloc_string(normalized)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    fn eval_str(src: &str) -> String {
        let mut realm = Realm::new().expect("realm init");
        let val = realm.eval(src).expect("eval ok");
        realm.format_value(val)
    }

    #[test]
    fn ascii_string_methods_and_boundaries() {
        assert_eq!(eval_str("'hello'.length"), "5");
        assert_eq!(
            eval_str(
                "'hello'.charCodeAt(0) + ',' + 'hello'.charCodeAt(4) + ',' + 'hello'.charCodeAt(5) + ',' + 'hello'.charCodeAt(-1)"
            ),
            "104,111,NaN,NaN"
        );
        assert_eq!(
            eval_str("'hello'.codePointAt(1) + ',' + 'hello'.codePointAt(5)"),
            "101,undefined"
        );
        assert_eq!(
            eval_str(
                "'hello'.charAt(0) + '|' + 'hello'.charAt(4) + '|' + 'hello'.charAt(5) + '|' + 'hello'.charAt(-1)"
            ),
            "h|o||"
        );
        assert_eq!(
            eval_str(
                "'hello'.at(0) + '|' + 'hello'.at(-1) + '|' + 'hello'.at(5) + '|' + 'hello'.at(-6)"
            ),
            "h|o|undefined|undefined"
        );
        assert_eq!(
            eval_str("'hello'.slice(1, 4) + '|' + 'hello'.slice(-3) + '|' + 'hello'.slice(3, 1)"),
            "ell|llo|"
        );
        assert_eq!(
            eval_str("'hello'.substring(4, 1) + '|' + 'hello'.substring(-2, 2)"),
            "ell|he"
        );
        assert_eq!(
            eval_str("'hello'.substr(1, 3) + '|' + 'hello'.substr(-2, 2)"),
            "ell|lo"
        );
        assert_eq!(
            eval_str(
                "'ababa'.indexOf('ba') + ',' + 'ababa'.indexOf('ba', 2) + ',' + 'ababa'.indexOf('z') + ',' + 'ababa'.indexOf('', 10)"
            ),
            "1,3,-1,5"
        );
        assert_eq!(
            eval_str(
                "'ababa'.lastIndexOf('ba') + ',' + 'ababa'.lastIndexOf('ba', 2) + ',' + 'ababa'.lastIndexOf('z') + ',' + 'ababa'.lastIndexOf('', 3)"
            ),
            "3,1,-1,3"
        );
        assert_eq!(
            eval_str(
                "'hello'.startsWith('he') + ',' + 'hello'.endsWith('lo') + ',' + 'hello'.includes('ell') + ',' + 'hello'.includes('xyz')"
            ),
            "true,true,true,false"
        );
    }

    #[test]
    fn unicode_surrogate_pair_utf16_indices() {
        assert_eq!(eval_str("'a😀b'.length"), "4");
        assert_eq!(
            eval_str(
                "'a😀b'.charCodeAt(0) + ',' + 'a😀b'.charCodeAt(1) + ',' + 'a😀b'.charCodeAt(2) + ',' + 'a😀b'.charCodeAt(3) + ',' + 'a😀b'.charCodeAt(4)"
            ),
            "97,55357,56832,98,NaN"
        );
        assert_eq!(
            eval_str(
                "'a😀b'.codePointAt(0) + ',' + 'a😀b'.codePointAt(1) + ',' + 'a😀b'.codePointAt(2) + ',' + 'a😀b'.codePointAt(3)"
            ),
            "97,128512,56832,98"
        );
        assert_eq!(
            eval_str(
                "'a😀b'.charAt(0) + '|' + 'a😀b'.charAt(1).charCodeAt(0) + '|' + 'a😀b'.charAt(2).charCodeAt(0) + '|' + 'a😀b'.charAt(3) + '|' + 'a😀b'.charAt(4)"
            ),
            "a|55357|56832|b|"
        );
        assert_eq!(
            eval_str(
                "'a😀b'.at(0) + '|' + 'a😀b'.at(1).charCodeAt(0) + '|' + 'a😀b'.at(-2).charCodeAt(0) + '|' + 'a😀b'.at(-1) + '|' + 'a😀b'.at(4)"
            ),
            "a|55357|56832|b|undefined"
        );
        assert_eq!(
            eval_str(
                "'a😀b'.slice(0, 3) + '|' + 'a😀b'.slice(1, 3) + '|' + 'a😀b'.slice(3, 4) + '|' + 'a😀b'.slice(-1)"
            ),
            "a😀|😀|b|b"
        );
        assert_eq!(
            eval_str("'a😀b'.substring(3, 1) + '|' + 'a😀b'.substring(0, 1)"),
            "😀|a"
        );
        assert_eq!(
            eval_str(
                "'a😀b😀c'.indexOf('b') + ',' + 'a😀b😀c'.indexOf('😀', 2) + ',' + 'a😀b😀c'.lastIndexOf('😀') + ',' + 'a😀b😀c'.lastIndexOf('😀', 2)"
            ),
            "3,4,4,1"
        );
        assert_eq!(
            eval_str(
                "'a😀b'.startsWith('a😀') + ',' + 'a😀b'.endsWith('😀b') + ',' + 'a😀b'.includes('😀')"
            ),
            "true,true,true"
        );
    }

    #[test]
    fn large_ascii_loop_completes_without_quadratic_cloning() {
        let src = r#"
            const s = "a,b,c,d,e,".repeat(10000);
            let sum = 0;
            for (let i = 0; i < s.length; i++) {
                sum += s.charCodeAt(i);
            }
            sum + ":" + s.slice(99990, 100000) + ":" + s.indexOf("d,e,") + ":" + s.lastIndexOf("d,e,")
        "#;
        // Each "a,b,c,d,e," (10 bytes): a=97, b=98, c=99, d=100, e=101, 5 commas=5*44=220 -> sum = 715
        // 10000 * 715 = 7_150_000
        assert_eq!(eval_str(src), "7150000:a,b,c,d,e,:6:99996");
    }

    #[test]
    fn string_replace_plain_and_dollar_patterns() {
        let src = r#"
            const a = "foo123bar456".replace(/\d+/g, "X");
            const b = "a-1 b-2".replace(/([a-z])-(\d)/g, "$2:$1");
            const c = "hi".replace(/hi/, "$$[$&]");
            const d = "foo123".replace(/(\d+)/, "[$1/$2]");
            [a, b, c, d].join("|")
        "#;
        assert_eq!(eval_str(src), "fooXbarX|1:a 2:b|$[hi]|foo[123/$2]");
    }

    #[test]
    fn string_replace_regex_captures_and_symbol_replace() {
        let src = r#"
            const a = "item-42".replace(/([a-z]+)-(\d+)/, "$1:$2");
            const b = "unchanged".replace(/zzz/, "X");
            const custom = {
                [Symbol.replace](s, r) {
                    return s + "::" + r;
                }
            };
            const c = "hello".replace(custom, "world");
            [a, b, c].join("|")
        "#;
        assert_eq!(eval_str(src), "item:42|unchanged|hello::world");
    }

    #[test]
    fn regexp_sticky_word_boundary_is_linear_and_exact() {
        let src = r#"
            const text = "foo bar baz ".repeat(500);
            const re = /\b[a-z]+\b/y;
            let count = 0;
            let pos = 0;
            while (pos < text.length) {
                re.lastIndex = pos;
                const m = re.exec(text);
                if (m) {
                    count++;
                    pos = re.lastIndex;
                } else {
                    pos++;
                }
            }
            const caretRe = /^abc/y;
            caretRe.lastIndex = 3;
            const caretAt3 = caretRe.test("xxxabc");
            const multiRe = /^abc/my;
            multiRe.lastIndex = 4;
            const multiAt4 = multiRe.test("xxx\nabc");
            const splitB = "a b".split(/\b/).join("|");
            count + ":" + caretAt3 + ":" + multiAt4 + ":" + splitB
        "#;
        assert_eq!(eval_str(src), "1500:false:true:a| |b");
    }

    #[test]
    fn string_replace_respects_regexp_proto_exec_override() {
        let src = r#"
            const origExec = RegExp.prototype.exec;
            let calls = 0;
            RegExp.prototype.exec = function(s) {
                calls++;
                return origExec.call(this, s);
            };
            const out = "item-42".replace(/([a-z]+)-(\d+)/, "$1:$2");
            RegExp.prototype.exec = origExec;
            out + ":" + calls
        "#;
        assert_eq!(eval_str(src), "item:42:1");
    }

    #[test]
    fn regexp_sticky_negated_class_is_linear_and_exact() {
        let src = r#"
            const text = "word1 word2 ".repeat(850);
            const re = /[^\s]+/y;
            let count = 0;
            let pos = 0;
            while (pos < text.length) {
                re.lastIndex = pos;
                const m = re.exec(text);
                if (m) {
                    count++;
                    pos = re.lastIndex;
                } else {
                    pos++;
                }
            }
            count
        "#;
        assert_eq!(eval_str(src), "1700");
    }

    #[test]
    fn string_split_regex_captures_limit_and_exec_override() {
        let src = r#"
            const full = "a1b22c".split(/(\d+)/).join("|");
            const limited = "a1b22c".split(/(\d+)/, 3).join("|");
            const zero = "a1b22c".split(/(\d+)/, 0).length;
            const origExec = RegExp.prototype.exec;
            let calls = 0;
            RegExp.prototype.exec = function(s) {
                calls++;
                return origExec.call(this, s);
            };
            const overridden = "a1b22c".split(/(\d+)/).join("|");
            RegExp.prototype.exec = origExec;
            [full, limited, zero, overridden, calls > 0].join(";")
        "#;
        assert_eq!(eval_str(src), "a|1|b|22|c;a|1|b;0;a|1|b|22|c;true");
    }

    #[test]
    fn string_split_and_sticky_unicode_zero_length_and_custom_symbol() {
        let src = r#"
            const unicodeSplit = "a😀b😀c".split(/😀/).join("|");
            const zeroLenSplit = "abc".split(/(?:)/).join("|");
            const res = "a1b".split(/(x)?(\d)/);
            const optCaptureOk = res.length === 4 && res[0] === "a" && res[1] === undefined && res[2] === "1" && res[3] === "b";
            const r = /a/;
            r[Symbol.split] = () => ["custom"];
            const customSplit = "aba".split(r).join("|");

            const text = "😀 foo 😀 bar";
            const stickyU = /[^\s]+/yu;
            const tokensU = [];
            let posU = 0;
            while (posU < text.length) {
                while (posU < text.length && text[posU] === " ") posU++;
                if (posU >= text.length) break;
                stickyU.lastIndex = posU;
                const m = stickyU.exec(text);
                if (!m) break;
                tokensU.push(m[0]);
                posU = stickyU.lastIndex;
            }

            const sticky = /[^\s]+/y;
            const tokens = [];
            let pos = 0;
            while (pos < text.length) {
                while (pos < text.length && text[pos] === " ") pos++;
                if (pos >= text.length) break;
                sticky.lastIndex = pos;
                const m = sticky.exec(text);
                if (!m) break;
                tokens.push(m[0]);
                pos = sticky.lastIndex;
            }

            [unicodeSplit, zeroLenSplit, optCaptureOk, customSplit, tokensU.join("|"), tokens.join("|")].join(";")
        "#;
        assert_eq!(
            eval_str(src),
            "a|b|c;a|b|c;true;custom;😀|foo|😀|bar;😀|foo|😀|bar"
        );
    }

    #[test]
    fn host_ctor_with_undefined_new_target_does_not_throw() {
        let mut realm = crate::Realm::new().expect("realm");
        let vm = realm.vm_mut();
        let _proto = vm
            .register_constructor("TestHostElem", Box::new(|_vm, this, _args| Ok(this)))
            .expect("register host ctor");
        let ctor_val = vm
            .cur_realm
            .globals
            .get("TestHostElem")
            .copied()
            .expect("ctor");
        let res = vm
            .exec_new_with_target(ctor_val, &[], Some(crate::value::JsValue::undefined()))
            .expect("construct with undefined new_target should succeed");
        assert!(res.as_handle().is_some());
    }

    #[test]
    fn byte_kernels_match_str_semantics() {
        use super::find_bytes;
        let hay = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab";
        for needle in [
            "",
            "a",
            "aab",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab",
            "b",
            "c",
        ] {
            assert_eq!(
                find_bytes(hay.as_bytes(), needle.as_bytes()),
                hay.find(needle),
                "{needle}"
            );
        }
    }

    #[test]
    fn inline_and_heap_string_fast_paths() {
        assert_eq!(
            eval_str(
                r#"var s = "  héllo🚀world  ".trim();
                   var p = s.split("🚀");
                   [s, p.join("-").toUpperCase(), p.join("-").indexOf("world"),
                    "7".padStart(6, "0"), "ab".padEnd(5, "xy"), "ab".repeat(3),
                    "abc".split(""), "a,b,".split(","), "".split(","), "".split("").length,
                    "\u039f\u03a3".toLowerCase(), "abc".substring(2, 0), "abc".slice(-2),
                    "\u0085x\u0085".trim().length].join("|")"#
            ),
            "h\u{e9}llo\u{1F680}world|H\u{c9}LLO-WORLD|6|000007|abxyx|ababab|a,b,c|a,b,||0|\
             \u{3bf}\u{3c2}|ab|bc|3"
        );
    }
}
