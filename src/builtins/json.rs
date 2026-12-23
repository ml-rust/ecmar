//! `JSON.parse` (with reviver) and `JSON.stringify` (with replacer and space).

use std::fmt::Write as _;

use crate::builtins::{
    proxy_define_property, proxy_delete_property, proxy_get_own_descriptor, proxy_own_keys,
    unwrap_array_handle,
};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Maximum nesting depth permitted in `JSON.parse` and `JSON.stringify`.
const MAX_JSON_DEPTH: usize = 256;

/// Marker `HostData` representing the `[[IsRawJSON]]` internal slot (ES2026 §25.5.3).
struct RawJsonData;

impl HostData for RawJsonData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn set_builtin_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    if let Some(h) = fn_val.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let name_val = vm.heap.alloc_string(name)?;
        let _ = vm.heap.define_property(
            bag,
            "length",
            JsValue::from_int(length),
            desc,
            &mut vm.shapes,
        )?;
        let _ = vm
            .heap
            .define_property(bag, "name", name_val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let json = vm.heap.alloc_object(Some(proto))?;
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let methods: [(&str, crate::vm::BuiltinFn, i32); 4] = [
        ("parse", json_parse, 2),
        ("stringify", json_stringify, 3),
        ("rawJSON", json_raw_json, 1),
        ("isRawJSON", json_is_raw_json, 1),
    ];
    for (name, func, len) in methods {
        let val = vm.alloc_builtin(func)?;
        set_builtin_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(json, name, val, non_enum, &mut vm.shapes)?;
    }
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
    {
        let key = vm.to_property_key(tag_sym).into_owned();
        let tag_val = vm.heap.alloc_string("JSON")?;
        let tag_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(json, &key, tag_val, tag_desc, &mut vm.shapes)?;
    }
    vm.globals.insert("JSON".into(), JsValue::from_handle(json));
    Ok(())
}

/// Parses a JSON source string directly into a [`JsValue`] without invoking `eval`.
pub(crate) fn parse_json_str(vm: &mut Vm, src: &str) -> EcmaResult<JsValue> {
    let (val, _) = parse_json_internal(vm, src, false)?;
    Ok(val)
}

fn parse_json_internal(
    vm: &mut Vm,
    src: &str,
    track_source: bool,
) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
    let mut parser = JsonParser {
        chars: src.chars().collect(),
        pos: 0,
        depth: 0,
        track_source,
    };
    let (val, node) = parser.parse_value(vm)?;
    parser.skip_ws();
    if parser.pos < parser.chars.len() {
        return Err(EcmaError::SyntaxError(
            "Unexpected trailing JSON input".into(),
        ));
    }
    Ok((val, node))
}

fn is_callable(vm: &Vm, mut val: JsValue) -> bool {
    for _ in 0..64 {
        let Some(h) = val.as_handle() else {
            return false;
        };
        match h.kind() {
            HeapKind::Function | HeapKind::NativeFn => return true,
            HeapKind::Proxy => match vm.heap.get(h) {
                Some(HeapObject::Proxy(px)) if !px.revoked => val = px.target,
                _ => return false,
            },
            _ => return false,
        }
    }
    false
}

fn json_raw_json(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let text = args.first().copied().unwrap_or_else(JsValue::undefined);
    let json_string = vm.to_js_string(text)?;
    let is_json_ws = |c: char| matches!(c, '\t' | '\n' | '\r' | ' ');
    if json_string.is_empty()
        || json_string.chars().next().is_some_and(is_json_ws)
        || json_string.chars().next_back().is_some_and(is_json_ws)
    {
        return Err(EcmaError::SyntaxError(
            "Invalid JSON text for JSON.rawJSON".into(),
        ));
    }
    let val = parse_json_str(vm, &json_string)?;
    if val
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Object | HeapKind::Array))
    {
        return Err(EcmaError::SyntaxError(
            "JSON.rawJSON cannot wrap an object or array".into(),
        ));
    }
    let obj = vm.heap.alloc_object(None)?;
    vm.heap.set_host_data(obj, Box::new(RawJsonData))?;
    let raw_val = vm.heap.alloc_string(json_string)?;
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));
    let _ = vm
        .heap
        .define_property(obj, "rawJSON", raw_val, desc, &mut vm.shapes)?;
    vm.heap.freeze_object(obj, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

fn json_is_raw_json(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_raw = args
        .first()
        .copied()
        .and_then(|v| v.as_handle())
        .is_some_and(|h| vm.heap.host_data::<RawJsonData>(h).is_some());
    Ok(JsValue::from_bool(is_raw))
}

enum ParsedSource {
    Primitive {
        expected: JsValue,
        source: String,
    },
    Array {
        expected: JsValue,
        elements: Vec<ParsedSource>,
    },
    Object {
        expected: JsValue,
        entries: Vec<(String, ParsedSource)>,
    },
}

fn json_parse(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let text = args.first().copied().unwrap_or_else(JsValue::undefined);
    let src = vm.to_js_string(text)?;
    let reviver = args.get(1).copied().filter(|v| is_callable(vm, *v));
    let (root_val, source_node) = parse_json_internal(vm, &src, reviver.is_some())?;
    if let Some(reviver) = reviver {
        let holder = vm.heap.alloc_object(vm.object_proto)?;
        let _ = vm.heap.set_property(holder, "", root_val, &mut vm.shapes)?;
        return revive_value(
            vm,
            reviver,
            JsValue::from_handle(holder),
            "",
            source_node.as_ref(),
        );
    }
    Ok(root_val)
}

fn same_value_for_reviver(a: JsValue, b: JsValue) -> bool {
    if let (Some(fa), Some(fb)) = (a.as_number(), b.as_number()) {
        if fa.is_nan() && fb.is_nan() {
            return true;
        }
        if fa == 0.0 && fb == 0.0 {
            return fa.is_sign_positive() == fb.is_sign_positive();
        }
        return fa == fb;
    }
    a.to_bits() == b.to_bits()
}

fn parse_array_index_key(key: &str) -> Option<u32> {
    if key.is_empty() {
        return None;
    }
    if key.len() > 1 && key.starts_with('0') {
        return None;
    }
    let idx: u32 = key.parse().ok()?;
    if idx == u32::MAX {
        return None;
    }
    Some(idx)
}

fn sort_property_keys(keys: &mut Vec<String>) {
    let mut indices: Vec<(u32, String)> = Vec::new();
    let mut others: Vec<String> = Vec::new();
    for k in keys.drain(..) {
        if let Some(idx) = parse_array_index_key(&k) {
            indices.push((idx, k));
        } else {
            others.push(k);
        }
    }
    indices.sort_by_key(|(idx, _)| *idx);
    keys.reserve(indices.len() + others.len());
    for (_, k) in indices {
        keys.push(k);
    }
    keys.extend(others);
}

fn create_data_property_reviver(
    vm: &mut Vm,
    h: Handle,
    key: &str,
    new_elem: JsValue,
) -> EcmaResult<()> {
    match h.kind() {
        HeapKind::Proxy => {
            let key_val = vm.heap.alloc_string(key)?;
            let desc_obj = vm.heap.alloc_object(vm.object_proto)?;
            let def = PropertyDescriptor::data_default();
            let _ = vm
                .heap
                .define_property(desc_obj, "value", new_elem, def, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                desc_obj,
                "writable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                desc_obj,
                "enumerable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                desc_obj,
                "configurable",
                JsValue::from_bool(true),
                def,
                &mut vm.shapes,
            )?;
            let _ = proxy_define_property(vm, h, key_val, JsValue::from_handle(desc_obj))?;
            Ok(())
        }
        HeapKind::Array => {
            if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied()
                && let Some((_, desc)) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
                && !desc.attrs.configurable
            {
                return Ok(());
            }
            if let Some(idx) = parse_array_index_key(key)
                && let Some(HeapObject::Array(a)) = vm.heap.get_mut(h)
            {
                let i = idx as usize;
                if i < a.len() {
                    a[i] = new_elem;
                } else {
                    a.resize(i + 1, JsValue::empty());
                    a[i] = new_elem;
                }
            } else {
                let bag = vm.resolve_prop_target(h)?;
                let _ = vm.heap.define_property(
                    bag,
                    key,
                    new_elem,
                    PropertyDescriptor::data_default(),
                    &mut vm.shapes,
                )?;
            }
            Ok(())
        }
        HeapKind::Object => {
            if let Some((_, desc)) = vm.heap.get_property_descriptor(h, key, &vm.shapes)
                && !desc.attrs.configurable
            {
                return Ok(());
            }
            let _ = vm.heap.define_property(
                h,
                key,
                new_elem,
                PropertyDescriptor::data_default(),
                &mut vm.shapes,
            )?;
            Ok(())
        }
        _ => Ok(()),
    }
}

fn delete_property_reviver(vm: &mut Vm, h: Handle, key: &str) -> EcmaResult<()> {
    match h.kind() {
        HeapKind::Proxy => {
            let key_val = vm.heap.alloc_string(key)?;
            let _ = proxy_delete_property(vm, h, key_val)?;
            Ok(())
        }
        HeapKind::Array => {
            if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied() {
                if let Some((_, desc)) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
                    && !desc.attrs.configurable
                {
                    return Ok(());
                }
                let _ = vm.heap.remove_property(bag, key, &mut vm.shapes)?;
            }
            if let Some(idx) = parse_array_index_key(key)
                && let Some(HeapObject::Array(a)) = vm.heap.get_mut(h)
                && let Some(slot) = a.get_mut(idx as usize)
            {
                *slot = JsValue::empty();
            }
            Ok(())
        }
        HeapKind::Object => {
            if let Some((_, desc)) = vm.heap.get_property_descriptor(h, key, &vm.shapes)
                && !desc.attrs.configurable
            {
                return Ok(());
            }
            let _ = vm.heap.remove_property(h, key, &mut vm.shapes)?;
            Ok(())
        }
        _ => Ok(()),
    }
}

fn revive_value(
    vm: &mut Vm,
    reviver: JsValue,
    holder: JsValue,
    name: &str,
    node: Option<&ParsedSource>,
) -> EcmaResult<JsValue> {
    let val = vm.get_prop_ic(holder, name, u32::MAX, 0)?;
    let context = vm.heap.alloc_object(vm.object_proto)?;
    let mut node_matches = false;
    if let Some(n) = node {
        match n {
            ParsedSource::Primitive { expected, source } => {
                if same_value_for_reviver(val, *expected) {
                    let s_val = vm.heap.alloc_string(source.as_str())?;
                    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, true, true));
                    let _ =
                        vm.heap
                            .define_property(context, "source", s_val, desc, &mut vm.shapes)?;
                }
            }
            ParsedSource::Array { expected, .. } | ParsedSource::Object { expected, .. } => {
                node_matches = same_value_for_reviver(val, *expected);
            }
        }
    }
    if let Some(h) = val.as_handle()
        && matches!(
            h.kind(),
            HeapKind::Array | HeapKind::Object | HeapKind::Proxy
        )
    {
        let is_array = unwrap_array_handle(vm, val)?.is_some();
        if is_array {
            let len = to_json_length(vm, val)?;
            for i in 0..len {
                let key = i.to_string();
                let child_node = if node_matches {
                    match node {
                        Some(ParsedSource::Array { elements, .. }) => elements.get(i),
                        _ => None,
                    }
                } else {
                    None
                };
                let new_elem = revive_value(vm, reviver, val, &key, child_node)?;
                if new_elem.is_undefined() {
                    delete_property_reviver(vm, h, &key)?;
                } else {
                    create_data_property_reviver(vm, h, &key, new_elem)?;
                }
            }
        } else {
            let keys = if h.kind() == HeapKind::Proxy {
                let raw_keys = proxy_own_keys(vm, h)?;
                let mut enum_keys = Vec::with_capacity(raw_keys.len());
                for k in raw_keys {
                    let key_val = vm.heap.alloc_string(k.as_str())?;
                    let desc = proxy_get_own_descriptor(vm, h, key_val)?;
                    if !desc.is_undefined() {
                        let enumerable = vm.get_property(desc, "enumerable")?;
                        if vm.is_truthy(enumerable) {
                            enum_keys.push(k);
                        }
                    }
                }
                enum_keys
            } else {
                let mut k = vm.own_keys(val);
                sort_property_keys(&mut k);
                k
            };
            for key in keys {
                let child_node = if node_matches {
                    match node {
                        Some(ParsedSource::Object { entries, .. }) => entries
                            .iter()
                            .rev()
                            .find(|(k, _)| k == &key)
                            .map(|(_, v)| v),
                        _ => None,
                    }
                } else {
                    None
                };
                let new_elem = revive_value(vm, reviver, val, &key, child_node)?;
                if new_elem.is_undefined() {
                    delete_property_reviver(vm, h, &key)?;
                } else {
                    create_data_property_reviver(vm, h, &key, new_elem)?;
                }
            }
        }
    }
    let key_val = vm.heap.alloc_string(name)?;
    vm.call_value(
        reviver,
        holder,
        &[key_val, val, JsValue::from_handle(context)],
    )
}

enum Replacer {
    None,
    Func(JsValue),
    AllowList(Vec<String>),
}

fn has_number_data(vm: &mut Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return false;
    };
    if h.kind() != HeapKind::Object {
        return false;
    }
    let Some(num_proto) = vm.number_proto else {
        return false;
    };
    if num_proto == h {
        return false;
    }
    let Ok(vo) = vm.get_property(JsValue::from_handle(num_proto), "valueOf") else {
        return false;
    };
    is_callable(vm, vo) && vm.call_value(vo, val, &[]).is_ok()
}

fn has_string_data(vm: &mut Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return false;
    };
    if h.kind() != HeapKind::Object {
        return false;
    }
    let Some(str_proto) = vm.string_proto else {
        return false;
    };
    let Ok(vo) = vm.get_property(JsValue::from_handle(str_proto), "valueOf") else {
        return false;
    };
    is_callable(vm, vo) && vm.call_value(vo, val, &[]).is_ok()
}

fn unwrap_boolean_data(vm: &mut Vm, val: JsValue) -> Option<bool> {
    let h = val.as_handle()?;
    if h.kind() != HeapKind::Object {
        return None;
    }
    let bool_proto = vm.bool_proto?;
    if bool_proto == h {
        return None;
    }
    let vo = vm
        .get_property(JsValue::from_handle(bool_proto), "valueOf")
        .ok()?;
    if !is_callable(vm, vo) {
        return None;
    }
    vm.call_value(vo, val, &[]).ok().and_then(|v| v.as_bool())
}

fn clamp_space_number(n: f64) -> String {
    let count = if n.is_nan() || n < 1.0 {
        0
    } else if n >= 10.0 {
        10
    } else {
        n.trunc() as usize
    };
    " ".repeat(count)
}

fn to_json_length(vm: &mut Vm, val: JsValue) -> EcmaResult<usize> {
    let len_val = vm.get_property(val, "length")?;
    let n = vm.to_number_checked(len_val)?;
    if n.is_nan() || n <= 0.0 {
        Ok(0)
    } else if n.is_infinite() {
        Ok(usize::MAX)
    } else {
        Ok(n.trunc() as usize)
    }
}

fn json_stringify(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let replacer = match args.get(1).copied() {
        Some(r) if is_callable(vm, r) => Replacer::Func(r),
        Some(r) if unwrap_array_handle(vm, r)?.is_some() => {
            let len = to_json_length(vm, r)?;
            let mut list = Vec::new();
            for i in 0..len {
                let key = i.to_string();
                let v = vm.get_property(r, &key)?;
                let item = if v.is_string() {
                    Some(vm.format_value(v))
                } else if v.is_number() || has_string_data(vm, v) || has_number_data(vm, v) {
                    Some(vm.to_js_string(v)?)
                } else {
                    None
                };
                if let Some(s) = item
                    && !list.contains(&s)
                {
                    list.push(s);
                }
            }
            Replacer::AllowList(list)
        }
        _ => Replacer::None,
    };
    let indent = match args.get(2).copied() {
        Some(s) if s.is_number() => clamp_space_number(vm.to_number_checked(s)?),
        Some(s) if s.is_string() => vm.format_value(s).chars().take(10).collect(),
        Some(s) if has_number_data(vm, s) => clamp_space_number(vm.to_number_checked(s)?),
        Some(s) if has_string_data(vm, s) => vm.to_js_string(s)?.chars().take(10).collect(),
        _ => String::new(),
    };
    let holder = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm.heap.set_property(holder, "", val, &mut vm.shapes)?;
    let effective = apply_replacer(vm, &replacer, JsValue::from_handle(holder), "", val)?;
    if effective.is_undefined()
        || effective
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        || is_callable(vm, effective)
    {
        return Ok(JsValue::undefined());
    }
    let mut out = String::new();
    let mut visited = Vec::new();
    stringify_value(vm, effective, 0, &mut visited, &replacer, &indent, &mut out)?;
    vm.heap.alloc_string(out)
}

fn apply_replacer(
    vm: &mut Vm,
    replacer: &Replacer,
    holder: JsValue,
    key: &str,
    mut val: JsValue,
) -> EcmaResult<JsValue> {
    if let Some(h) = val.as_handle()
        && matches!(
            h.kind(),
            HeapKind::Object | HeapKind::Array | HeapKind::Proxy | HeapKind::BigInt
        )
    {
        let to_json = vm.get_property(val, "toJSON")?;
        if is_callable(vm, to_json) {
            let k = vm.heap.alloc_string(key)?;
            val = vm.call_value(to_json, val, &[k])?;
        }
    }
    if let Replacer::Func(f) = replacer {
        let k = vm.heap.alloc_string(key)?;
        val = vm.call_value(*f, holder, &[k, val])?;
    }
    if val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Object)
    {
        if has_number_data(vm, val) {
            let n = vm.to_number_checked(val)?;
            val = JsValue::from_f64(n);
        } else if has_string_data(vm, val) {
            let s = vm.to_js_string(val)?;
            val = vm.heap.alloc_string(s)?;
        } else if let Some(b) = unwrap_boolean_data(vm, val) {
            val = JsValue::from_bool(b);
        }
    }
    Ok(val)
}

fn stringify_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn stringify_value(
    vm: &mut Vm,
    val: JsValue,
    depth: usize,
    visited: &mut Vec<Handle>,
    replacer: &Replacer,
    indent: &str,
    out: &mut String,
) -> EcmaResult<()> {
    if val.is_null() || val.is_undefined() {
        out.push_str("null");
    } else if let Some(b) = val.as_bool() {
        out.push_str(if b { "true" } else { "false" });
    } else if let Some(i) = val.as_int() {
        out.push_str(&i.to_string());
    } else if let Some(f) = val.as_f64() {
        if f.is_finite() {
            if f == 0.0 {
                out.push('0');
            } else {
                out.push_str(&vm.format_value(val));
            }
        } else {
            out.push_str("null");
        }
    } else if let Some(h) = val.as_handle() {
        match h.kind() {
            HeapKind::String => {
                if let Some(s) = vm.heap.as_str(val) {
                    stringify_string(&s, out);
                }
            }
            HeapKind::Symbol => {
                out.push_str("null");
            }
            HeapKind::BigInt => {
                return Err(EcmaError::TypeError(
                    "Do not know how to serialize a BigInt".into(),
                ));
            }
            HeapKind::Array => {
                stringify_array(vm, val, h, depth, visited, replacer, indent, out)?;
            }
            HeapKind::Proxy | HeapKind::Object => {
                if h.kind() == HeapKind::Proxy
                    && let Some(arr_h) = unwrap_array_handle(vm, val)?
                {
                    stringify_array(vm, val, arr_h, depth, visited, replacer, indent, out)?;
                    return Ok(());
                }
                if h.kind() == HeapKind::Object {
                    if vm.heap.host_data::<RawJsonData>(h).is_some()
                        && let Some(raw_v) = vm.heap.get_own_property(h, "rawJSON", &vm.shapes)
                        && let Some(raw_s) = vm.heap.as_str(raw_v)
                    {
                        out.push_str(&raw_s);
                        return Ok(());
                    }
                    if vm
                        .heap
                        .host_data::<crate::builtins::bigint::BigIntData>(h)
                        .is_some()
                    {
                        return Err(EcmaError::TypeError(
                            "Do not know how to serialize a BigInt".into(),
                        ));
                    }
                }
                if depth >= MAX_JSON_DEPTH {
                    return Err(EcmaError::RangeError(
                        "Maximum JSON stringify depth exceeded".into(),
                    ));
                }
                if visited.contains(&h) {
                    return Err(EcmaError::TypeError(
                        "Converting circular structure to JSON".into(),
                    ));
                }
                visited.push(h);
                let is_proxy = h.kind() == HeapKind::Proxy;
                let keys = match replacer {
                    Replacer::AllowList(list) => list.clone(),
                    _ if is_proxy => {
                        let raw_keys = proxy_own_keys(vm, h)?;
                        let mut enum_keys = Vec::with_capacity(raw_keys.len());
                        for k in raw_keys {
                            let key_val = vm.heap.alloc_string(k.as_str())?;
                            let desc = proxy_get_own_descriptor(vm, h, key_val)?;
                            if !desc.is_undefined() {
                                let enumerable = vm.get_property(desc, "enumerable")?;
                                if vm.is_truthy(enumerable) {
                                    enum_keys.push(k);
                                }
                            }
                        }
                        enum_keys
                    }
                    _ => {
                        let mut k = vm.own_keys(val);
                        sort_property_keys(&mut k);
                        k
                    }
                };
                out.push('{');
                let child_indent = indent.repeat(depth + 1);
                let cur_indent = indent.repeat(depth);
                let mut first = true;
                for k in keys {
                    if is_proxy || matches!(replacer, Replacer::AllowList(_)) {
                        // Proxy keys are already filtered for enumerability via [[GetOwnProperty]];
                        // PropertyList keys are always read via [[Get]] (ES2026 §25.5.2.3).
                    } else if let Some((_, desc)) =
                        vm.heap.get_property_descriptor(h, &k, &vm.shapes)
                        && !desc.attrs.enumerable
                    {
                        continue;
                    }
                    let raw_v = vm.get_property(val, &k)?;
                    let v = apply_replacer(vm, replacer, val, &k, raw_v)?;
                    if v.is_undefined()
                        || v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol)
                        || is_callable(vm, v)
                    {
                        continue;
                    }
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    if !indent.is_empty() {
                        out.push('\n');
                        out.push_str(&child_indent);
                    }
                    stringify_string(&k, out);
                    out.push(':');
                    if !indent.is_empty() {
                        out.push(' ');
                    }
                    stringify_value(vm, v, depth + 1, visited, replacer, indent, out)?;
                }
                if !first && !indent.is_empty() {
                    out.push('\n');
                    out.push_str(&cur_indent);
                }
                out.push('}');
                visited.pop();
            }
            _ => out.push_str("{}"),
        }
    } else {
        out.push_str("null");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stringify_array(
    vm: &mut Vm,
    holder: JsValue,
    h: Handle,
    depth: usize,
    visited: &mut Vec<Handle>,
    replacer: &Replacer,
    indent: &str,
    out: &mut String,
) -> EcmaResult<()> {
    if depth >= MAX_JSON_DEPTH {
        return Err(EcmaError::RangeError(
            "Maximum JSON stringify depth exceeded".into(),
        ));
    }
    if visited.contains(&h) {
        return Err(EcmaError::TypeError(
            "Converting circular structure to JSON".into(),
        ));
    }
    let len = to_json_length(vm, holder)?;
    visited.push(h);
    out.push('[');
    if len > 0 {
        let child_indent = indent.repeat(depth + 1);
        let cur_indent = indent.repeat(depth);
        for i in 0..len {
            if i > 0 {
                out.push(',');
            }
            if !indent.is_empty() {
                out.push('\n');
                out.push_str(&child_indent);
            }
            let key = i.to_string();
            let elem = vm.get_property(holder, &key)?;
            let eff = apply_replacer(vm, replacer, holder, &key, elem)?;
            if eff.is_undefined()
                || eff
                    .as_handle()
                    .is_some_and(|h| h.kind() == HeapKind::Symbol)
                || is_callable(vm, eff)
            {
                out.push_str("null");
            } else {
                stringify_value(vm, eff, depth + 1, visited, replacer, indent, out)?;
            }
        }
        if !indent.is_empty() {
            out.push('\n');
            out.push_str(&cur_indent);
        }
    }
    out.push(']');
    visited.pop();
    Ok(())
}

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
    depth: usize,
    track_source: bool,
}

impl JsonParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        Some(ch)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if matches!(ch, ' ' | '\t' | '\n' | '\r') {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn slice_from(&self, start: usize) -> String {
        self.chars[start..self.pos].iter().collect()
    }

    fn parse_value(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        self.skip_ws();
        let start = self.pos;
        match self.peek() {
            Some('"') => {
                let s = self.parse_string()?;
                let val = vm.heap.alloc_string(s)?;
                let node = self.track_source.then(|| ParsedSource::Primitive {
                    expected: val,
                    source: self.slice_from(start),
                });
                Ok((val, node))
            }
            Some('[') => self.parse_array(vm),
            Some('{') => self.parse_object(vm),
            Some('t') => {
                let val = self.expect_literal("true", JsValue::from_bool(true))?;
                let node = self.track_source.then(|| ParsedSource::Primitive {
                    expected: val,
                    source: "true".into(),
                });
                Ok((val, node))
            }
            Some('f') => {
                let val = self.expect_literal("false", JsValue::from_bool(false))?;
                let node = self.track_source.then(|| ParsedSource::Primitive {
                    expected: val,
                    source: "false".into(),
                });
                Ok((val, node))
            }
            Some('n') => {
                let val = self.expect_literal("null", JsValue::null())?;
                let node = self.track_source.then(|| ParsedSource::Primitive {
                    expected: val,
                    source: "null".into(),
                });
                Ok((val, node))
            }
            Some(c) if c == '-' || c.is_ascii_digit() => {
                let (val, raw) = self.parse_number()?;
                let node = self.track_source.then_some(ParsedSource::Primitive {
                    expected: val,
                    source: raw,
                });
                Ok((val, node))
            }
            other => Err(EcmaError::SyntaxError(format!(
                "Invalid JSON token: {other:?}"
            ))),
        }
    }

    fn expect_literal(&mut self, lit: &str, val: JsValue) -> EcmaResult<JsValue> {
        for expected in lit.chars() {
            if self.advance() != Some(expected) {
                return Err(EcmaError::SyntaxError(format!("Expected '{lit}' in JSON")));
            }
        }
        Ok(val)
    }

    fn parse_hex4(&mut self) -> EcmaResult<u16> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let ch = self
                .advance()
                .ok_or_else(|| EcmaError::SyntaxError("Unterminated unicode escape".into()))?;
            let digit = ch
                .to_digit(16)
                .ok_or_else(|| EcmaError::SyntaxError("Invalid unicode escape in JSON".into()))?;
            val = (val << 4) | (digit as u16);
        }
        Ok(val)
    }

    fn parse_string(&mut self) -> EcmaResult<String> {
        self.advance();
        let mut out = String::new();
        while let Some(ch) = self.advance() {
            if ch == '"' {
                return Ok(out);
            }
            if (ch as u32) < 0x20 {
                return Err(EcmaError::SyntaxError(
                    "Unescaped control character in JSON string".into(),
                ));
            }
            if ch == '\\' {
                let esc = self
                    .advance()
                    .ok_or_else(|| EcmaError::SyntaxError("Unterminated JSON escape".into()))?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000c}'),
                    'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.chars.get(self.pos) == Some(&'\\')
                            && self.chars.get(self.pos + 1) == Some(&'u')
                        {
                            let saved = self.pos;
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                if let Some(c) = char::from_u32(cp) {
                                    out.push(c);
                                }
                            } else {
                                self.pos = saved;
                                out.push('\u{FFFD}');
                            }
                        } else if let Some(c) = char::from_u32(code as u32) {
                            out.push(c);
                        } else {
                            out.push('\u{FFFD}');
                        }
                    }
                    _ => {
                        return Err(EcmaError::SyntaxError(
                            "Invalid escape character in JSON string".into(),
                        ));
                    }
                }
            } else {
                out.push(ch);
            }
        }
        Err(EcmaError::SyntaxError("Unterminated JSON string".into()))
    }

    fn parse_number(&mut self) -> EcmaResult<(JsValue, String)> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.advance();
        }
        match self.peek() {
            Some('0') => {
                self.advance();
            }
            Some(c) if ('1'..='9').contains(&c) => {
                while self.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                    self.advance();
                }
            }
            _ => return Err(EcmaError::SyntaxError("Invalid JSON number".into())),
        }
        if self.peek() == Some('.') {
            self.advance();
            if !self.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                return Err(EcmaError::SyntaxError("Invalid JSON number".into()));
            }
            while self.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                self.advance();
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.advance();
            if matches!(self.peek(), Some('+' | '-')) {
                self.advance();
            }
            if !self.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                return Err(EcmaError::SyntaxError("Invalid JSON number".into()));
            }
            while self.peek().is_some_and(|ch| ch.is_ascii_digit()) {
                self.advance();
            }
        }
        let s = self.slice_from(start);
        let n = s
            .parse::<f64>()
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid JSON number: {s}")))?;
        Ok((Vm::number_to_value(n), s))
    }

    fn parse_array(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(EcmaError::SyntaxError(
                "Maximum JSON nesting depth exceeded".into(),
            ));
        }
        self.depth += 1;
        let res = self.parse_array_inner(vm);
        self.depth -= 1;
        res
    }

    fn parse_array_inner(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        self.advance();
        let mut elems = Vec::new();
        let mut src_elems = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.advance();
            let h = vm.heap.alloc_array(elems)?;
            let val = JsValue::from_handle(h);
            let node = self.track_source.then_some(ParsedSource::Array {
                expected: val,
                elements: src_elems,
            });
            return Ok((val, node));
        }
        loop {
            let (elem, elem_node) = self.parse_value(vm)?;
            elems.push(elem);
            if let Some(n) = elem_node {
                src_elems.push(n);
            }
            self.skip_ws();
            match self.advance() {
                Some(',') => {}
                Some(']') => break,
                _ => return Err(EcmaError::SyntaxError("Expected ',' or ']' in JSON".into())),
            }
        }
        let h = vm.heap.alloc_array(elems)?;
        let val = JsValue::from_handle(h);
        let node = self.track_source.then_some(ParsedSource::Array {
            expected: val,
            elements: src_elems,
        });
        Ok((val, node))
    }

    fn parse_object(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(EcmaError::SyntaxError(
                "Maximum JSON nesting depth exceeded".into(),
            ));
        }
        self.depth += 1;
        let res = self.parse_object_inner(vm);
        self.depth -= 1;
        res
    }

    fn parse_object_inner(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        self.advance();
        let obj = vm.heap.alloc_object(vm.object_proto)?;
        let mut src_entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.advance();
            let val = JsValue::from_handle(obj);
            let node = self.track_source.then_some(ParsedSource::Object {
                expected: val,
                entries: src_entries,
            });
            return Ok((val, node));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some('"') {
                return Err(EcmaError::SyntaxError("Expected JSON string key".into()));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.advance() != Some(':') {
                return Err(EcmaError::SyntaxError("Expected ':' in JSON object".into()));
            }
            let (val, val_node) = self.parse_value(vm)?;
            let _ = vm.heap.set_property(obj, &key, val, &mut vm.shapes)?;
            if let Some(n) = val_node {
                src_entries.push((key, n));
            }
            self.skip_ws();
            match self.advance() {
                Some(',') => {}
                Some('}') => break,
                _ => return Err(EcmaError::SyntaxError("Expected ',' or '}' in JSON".into())),
            }
        }
        let val = JsValue::from_handle(obj);
        let node = self.track_source.then_some(ParsedSource::Object {
            expected: val,
            entries: src_entries,
        });
        Ok((val, node))
    }
}
