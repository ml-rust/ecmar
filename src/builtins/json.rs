//! `JSON.parse` (with reviver) and `JSON.stringify` (with replacer and space).

use std::borrow::Cow;
use std::fmt::Write as _;

use crate::atom::PropertyKey;
use crate::builtins::{
    proxy_define_property, proxy_delete_property, proxy_get_own_descriptor, proxy_own_keys,
    typed_array_current_length, unwrap_array_handle,
};
use crate::error::{EcmaError, EcmaResult};
use crate::fxhash::FxHashMap;
use crate::heap::{CellRef, DICT_MODE_THRESHOLD};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::shape::{ShapeId, SlotAttrs};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{RootedVec, Vm};

/// Maximum nesting depth permitted in `JSON.parse` and `JSON.stringify`.
const MAX_JSON_DEPTH: usize = 10_000;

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
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
    {
        let key = vm.to_property_key(tag_sym).into_owned();
        let tag_val = vm.heap.alloc_string("JSON")?;
        let tag_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(json, &key, tag_val, tag_desc, &mut vm.shapes)?;
    }
    vm.cur_realm
        .globals
        .insert("JSON".into(), JsValue::from_handle(json));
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
    let values = vm.rooted_vec();
    let mut parser = JsonParser {
        src,
        pos: 0,
        depth: 0,
        track_source,
        values,
        edges: FxHashMap::default(),
    };
    let (val, node) = parser.parse_value(vm)?;
    parser.skip_ws();
    if parser.pos < src.len() {
        let (pos, line, col) = parser.line_col_u16(parser.pos);
        return Err(EcmaError::SyntaxError(format!(
            "Unexpected non-whitespace character after JSON at position {pos} (line {line} column {col})"
        )));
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
            HeapKind::Proxy => match vm.heap.proxy(h) {
                Some(px) if !px.revoked => val = px.target,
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
    vm.push_root(JsValue::from_handle(obj));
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

fn escape_lone_surrogates_for_json(units: &[u16]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(units.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        let was_escaped = escaped;
        if in_string {
            if escaped {
                escaped = false;
            } else if u == b'\\' as u16 {
                escaped = true;
            } else if u == b'"' as u16 {
                in_string = false;
            }
        } else if u == b'"' as u16 {
            in_string = true;
        }
        if (0xD800..=0xDBFF).contains(&u) {
            if let Some(&low) = units.get(i + 1)
                && (0xDC00..=0xDFFF).contains(&low)
            {
                let cp = 0x10000 + (((u32::from(u) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                if let Some(c) = char::from_u32(cp) {
                    out.push(c);
                }
                i += 2;
                continue;
            }
            if in_string && !was_escaped {
                let _ = write!(out, "\\u{u:04x}");
            } else {
                out.push('\u{FFFD}');
            }
        } else if (0xDC00..=0xDFFF).contains(&u) {
            if in_string && !was_escaped {
                let _ = write!(out, "\\u{u:04x}");
            } else {
                out.push('\u{FFFD}');
            }
        } else if let Some(c) = char::from_u32(u32::from(u)) {
            out.push(c);
        }
        i += 1;
    }
    out
}

fn json_parse(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let text = args.first().copied().unwrap_or_else(JsValue::undefined);
    let text_val = vm.to_js_string_value(text)?;
    let reviver = args.get(1).copied().filter(|v| is_callable(vm, *v));
    let src = if let Some(h) = text_val.as_handle()
        && vm.heap.string_has_lone_surrogate(h)
    {
        let units = vm.heap.collect_utf16_units(h);
        escape_lone_surrogates_for_json(&units)
    } else {
        vm.heap
            .as_str(text_val)
            .map(Cow::into_owned)
            .unwrap_or_default()
    };
    let (root_val, source_node) = parse_json_internal(vm, &src, reviver.is_some())?;
    if let Some(reviver) = reviver {
        vm.push_root(root_val);
        vm.push_root(reviver);
        let holder = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
        vm.push_root(JsValue::from_handle(holder));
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
            let mark = vm.save_roots();
            vm.push_root(new_elem);
            let res = (|| -> EcmaResult<()> {
                let key_val = vm.heap.alloc_string(key)?;
                vm.push_root(key_val);
                let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                vm.push_root(JsValue::from_handle(desc_obj));
                let def = PropertyDescriptor::data_default();
                let _ =
                    vm.heap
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
            })();
            vm.restore_roots(mark);
            res
        }
        HeapKind::Array => {
            if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied()
                && let Some((_, desc)) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
                && !desc.attrs.configurable
            {
                return Ok(());
            }
            if let Some(idx) = parse_array_index_key(key)
                && let Some(mut a) = vm.heap.array_mut(h)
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
            let mark = vm.save_roots();
            let res = (|| -> EcmaResult<()> {
                let key_val = vm.heap.alloc_string(key)?;
                vm.push_root(key_val);
                let _ = proxy_delete_property(vm, h, key_val)?;
                Ok(())
            })();
            vm.restore_roots(mark);
            res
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
                && let Some(mut a) = vm.heap.array_mut(h)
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
    let mark = vm.save_roots();
    vm.push_root(reviver);
    vm.push_root(holder);
    let res = revive_value_inner(vm, reviver, holder, name, node);
    vm.restore_roots(mark);
    res
}

fn revive_value_inner(
    vm: &mut Vm,
    reviver: JsValue,
    holder: JsValue,
    name: &str,
    node: Option<&ParsedSource>,
) -> EcmaResult<JsValue> {
    let val = vm.get_prop_ic(holder, name, u32::MAX, 0)?;
    vm.push_root(val);
    let context = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    vm.push_root(JsValue::from_handle(context));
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
                let iter_mark = vm.save_roots();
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
                vm.push_root(new_elem);
                let step = if new_elem.is_undefined() {
                    delete_property_reviver(vm, h, &key)
                } else {
                    create_data_property_reviver(vm, h, &key, new_elem)
                };
                vm.restore_roots(iter_mark);
                step?;
            }
        } else {
            let keys = if h.kind() == HeapKind::Proxy {
                let raw_keys = proxy_own_keys(vm, h)?;
                let mut enum_keys = Vec::with_capacity(raw_keys.len());
                for k in raw_keys {
                    let iter_mark = vm.save_roots();
                    let key_val = vm.heap.alloc_string(k.as_str())?;
                    vm.push_root(key_val);
                    let desc = proxy_get_own_descriptor(vm, h, key_val)?;
                    vm.push_root(desc);
                    let is_enum = if !desc.is_undefined() {
                        let enumerable = vm.get_property(desc, "enumerable")?;
                        vm.is_truthy(enumerable)
                    } else {
                        false
                    };
                    vm.restore_roots(iter_mark);
                    if is_enum {
                        enum_keys.push(k);
                    }
                }
                enum_keys
            } else {
                let mut k = vm.own_keys(val);
                sort_property_keys(&mut k);
                k
            };
            for key in keys {
                let iter_mark = vm.save_roots();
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
                vm.push_root(new_elem);
                let step = if new_elem.is_undefined() {
                    delete_property_reviver(vm, h, &key)
                } else {
                    create_data_property_reviver(vm, h, &key, new_elem)
                };
                vm.restore_roots(iter_mark);
                step?;
            }
        }
    }
    let key_val = vm.heap.alloc_string(name)?;
    vm.push_root(key_val);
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

fn has_number_data(vm: &Vm, val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|h| crate::builtins::number::has_number_data(vm, h))
}

fn has_string_data(vm: &Vm, val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|h| crate::builtins::string::has_string_data(vm, h))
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
    vm.push_root(val);
    let replacer = match args.get(1).copied() {
        Some(r) if is_callable(vm, r) => {
            vm.push_root(r);
            Replacer::Func(r)
        }
        Some(r) if unwrap_array_handle(vm, r)?.is_some() => {
            vm.push_root(r);
            let len = to_json_length(vm, r)?;
            let mut list = Vec::new();
            for i in 0..len {
                let iter_mark = vm.save_roots();
                let key = i.to_string();
                let v = vm.get_property(r, &key)?;
                vm.push_root(v);
                let item = if v.is_string() {
                    Some(vm.format_value(v))
                } else if v.is_number() || has_string_data(vm, v) || has_number_data(vm, v) {
                    Some(vm.to_js_string(v)?)
                } else {
                    None
                };
                vm.restore_roots(iter_mark);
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
    let holder = if matches!(replacer, Replacer::Func(_)) {
        let holder = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
        vm.push_root(JsValue::from_handle(holder));
        let _ = vm.heap.set_property(holder, "", val, &mut vm.shapes)?;
        JsValue::from_handle(holder)
    } else {
        JsValue::undefined()
    };
    let effective = apply_replacer(vm, &replacer, holder, "", val)?;
    vm.push_root(effective);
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
    let mark = vm.save_roots();
    vm.push_root(holder);
    vm.push_root(val);
    let res = (|| -> EcmaResult<JsValue> {
        if let Some(h) = val.as_handle()
            && matches!(
                h.kind(),
                HeapKind::Object
                    | HeapKind::Array
                    | HeapKind::Proxy
                    | HeapKind::BigInt
                    | HeapKind::TypedArray
            )
            && may_have_to_json(vm, h)
        {
            let to_json = vm.get_property(val, "toJSON")?;
            vm.push_root(to_json);
            if is_callable(vm, to_json) {
                let k = vm.heap.alloc_string(key)?;
                vm.push_root(k);
                val = vm.call_value(to_json, val, &[k])?;
                vm.push_root(val);
            }
        }
        if let Replacer::Func(f) = replacer {
            vm.push_root(*f);
            let k = vm.heap.alloc_string(key)?;
            vm.push_root(k);
            val = vm.call_value(*f, holder, &[k, val])?;
            vm.push_root(val);
        }
        if let Some(h) = val.as_handle()
            && h.kind() == HeapKind::Object
            && vm.heap.obj(h).is_some_and(|o| o.has_host_data())
        {
            if has_number_data(vm, val) {
                let n = vm.to_number_checked(val)?;
                val = JsValue::from_f64(n);
            } else if has_string_data(vm, val) {
                let s = vm.to_js_string(val)?;
                val = vm.heap.alloc_string(s)?;
            } else if let Some(b) = crate::builtins::object_math::boolean_data(vm, h) {
                val = JsValue::from_bool(b);
            }
        }
        Ok(val)
    })();
    vm.restore_roots(mark);
    res
}

/// Returns `false` only when `Get(h, "toJSON")` on an object is certain to find nothing
/// and to run no user code.
fn may_have_to_json(vm: &Vm, h: Handle) -> bool {
    if h.kind() != HeapKind::Object {
        return true;
    }
    let Some(atom) = vm.shapes.atoms.lookup("toJSON") else {
        return true;
    };
    let key = PropertyKey::String(atom);
    let mut cur = Some(h);
    for _ in 0..16 {
        let Some(h) = cur else {
            return false;
        };
        if h.kind() != HeapKind::Object {
            return true;
        }
        let Some(obj) = vm.heap.obj(h) else {
            return true;
        };
        if obj.has_host_data() {
            return true;
        }
        let own = if obj.is_dict() {
            obj.dict().is_some_and(|d| d.get_index(key).is_some())
        } else {
            vm.shapes.lookup_key(obj.shape(), key).is_some()
        };
        if own {
            return true;
        }
        cur = obj.proto();
    }
    true
}

fn stringify_utf16_units(units: &[u16], out: &mut String) {
    use std::fmt::Write;
    out.push('"');
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if crate::heap::is_high_surrogate(u) {
            if i + 1 < units.len() && crate::heap::is_low_surrogate(units[i + 1]) {
                let cp = 0x10000
                    + (((u32::from(u) - 0xD800) << 10) | (u32::from(units[i + 1]) - 0xDC00));
                if let Some(ch) = char::from_u32(cp) {
                    out.push(ch);
                }
                i += 2;
                continue;
            }
            let _ = write!(out, "\\u{u:04x}");
            i += 1;
            continue;
        }
        if crate::heap::is_low_surrogate(u) {
            let _ = write!(out, "\\u{u:04x}");
            i += 1;
            continue;
        }
        match u {
            0x22 => out.push_str("\\\""),
            0x5C => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            0x0A => out.push_str("\\n"),
            0x0D => out.push_str("\\r"),
            0x09 => out.push_str("\\t"),
            c if c < 0x20 => {
                let _ = write!(out, "\\u{c:04x}");
            }
            c => {
                if let Some(ch) = char::from_u32(u32::from(c)) {
                    out.push(ch);
                }
            }
        }
        i += 1;
    }
    out.push('"');
}

fn stringify_string(s: &str, out: &mut String) {
    out.push('"');
    let mut done = 0;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if b >= 0x20 && b != b'"' && b != b'\\' {
            continue;
        }
        // Every byte that needs an escape is ASCII, so `done..i` is on character boundaries.
        out.push_str(&s[done..i]);
        done = i + 1;
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                let _ = write!(out, "\\u{b:04x}");
            }
        }
    }
    out.push_str(&s[done..]);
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
    let mark = vm.save_roots();
    vm.push_root(val);
    let res = stringify_value_inner(vm, val, depth, visited, replacer, indent, out);
    vm.restore_roots(mark);
    res
}

fn stringify_value_inner(
    vm: &mut Vm,
    val: JsValue,
    depth: usize,
    visited: &mut Vec<Handle>,
    replacer: &Replacer,
    indent: &str,
    out: &mut String,
) -> EcmaResult<()> {
    vm.check_stop_signal()?;
    if val.is_null() || val.is_undefined() {
        out.push_str("null");
    } else if let Some(b) = val.as_bool() {
        out.push_str(if b { "true" } else { "false" });
    } else if let Some(i) = val.as_int() {
        let _ = write!(out, "{i}");
    } else if let Some(f) = val.as_f64() {
        if f.is_finite() {
            if f == 0.0 {
                out.push('0');
            } else if (1e-6..1e21).contains(&f.abs()) {
                let _ = write!(out, "{f}");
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
                } else {
                    let units = vm.heap.collect_utf16_units(h);
                    stringify_utf16_units(&units, out);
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
            HeapKind::Proxy | HeapKind::Object | HeapKind::TypedArray => {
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
                vm.check_native_stack()?;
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
                if matches!(replacer, Replacer::None)
                    && let Some(shape) = plain_shape(vm, h)
                {
                    stringify_shaped(vm, val, h, shape, depth, visited, replacer, indent, out)?;
                    visited.pop();
                    return Ok(());
                }
                let is_proxy = h.kind() == HeapKind::Proxy;
                let is_typed_array = h.kind() == HeapKind::TypedArray;
                let keys = match replacer {
                    Replacer::AllowList(list) => list.clone(),
                    _ if is_typed_array => {
                        let len = vm
                            .heap
                            .typed_array(h)
                            .and_then(|ta| typed_array_current_length(&vm.heap, *ta))
                            .unwrap_or(0);
                        let mut ta_keys = Vec::with_capacity(len);
                        for i in 0..len {
                            ta_keys.push(i.to_string());
                        }
                        if let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h) {
                            for k in vm.own_keys(JsValue::from_handle(bag)) {
                                if !Vm::is_symbol_key(&k) {
                                    ta_keys.push(k);
                                }
                            }
                        }
                        ta_keys
                    }
                    _ if is_proxy => {
                        let raw_keys = proxy_own_keys(vm, h)?;
                        let mut enum_keys = Vec::with_capacity(raw_keys.len());
                        for k in raw_keys {
                            let iter_mark = vm.save_roots();
                            let key_val = vm.heap.alloc_string(k.as_str())?;
                            vm.push_root(key_val);
                            let desc = proxy_get_own_descriptor(vm, h, key_val)?;
                            vm.push_root(desc);
                            let is_enum = if !desc.is_undefined() {
                                let enumerable = vm.get_property(desc, "enumerable")?;
                                vm.is_truthy(enumerable)
                            } else {
                                false
                            };
                            vm.restore_roots(iter_mark);
                            if is_enum {
                                enum_keys.push(k);
                            }
                        }
                        enum_keys
                    }
                    _ if h.kind() == HeapKind::Object && vm.heap.is_host_collection(h) => {
                        let raw_keys = vm.host_collection_own_keys_checked(h)?.unwrap_or_default();
                        let mut enum_keys = Vec::with_capacity(raw_keys.len());
                        for k in raw_keys {
                            if vm
                                .host_collection_own_descriptor_checked(h, &k)?
                                .is_some_and(|(_, d)| d.attrs.enumerable)
                            {
                                enum_keys.push(k);
                            }
                        }
                        sort_property_keys(&mut enum_keys);
                        enum_keys
                    }
                    _ => {
                        let mut k = vm.own_keys(val);
                        sort_property_keys(&mut k);
                        k
                    }
                };
                let is_host_coll = h.kind() == HeapKind::Object && vm.heap.is_host_collection(h);
                out.push('{');
                let child_indent = indent.repeat(depth + 1);
                let cur_indent = indent.repeat(depth);
                let mut first = true;
                for k in keys {
                    if is_proxy
                        || is_host_coll
                        || is_typed_array
                        || matches!(replacer, Replacer::AllowList(_))
                    {
                        // Proxy/host-collection/typed-array keys are already filtered for enumerability;
                        // PropertyList keys are always read via [[Get]] (ES2026 §25.5.2.3).
                    } else if let Some((_, desc)) =
                        vm.heap.get_property_descriptor(h, &k, &vm.shapes)
                        && !desc.attrs.enumerable
                    {
                        continue;
                    }
                    let iter_mark = vm.save_roots();
                    let raw_v = vm.get_property(val, &k)?;
                    vm.push_root(raw_v);
                    let v = apply_replacer(vm, replacer, val, &k, raw_v)?;
                    vm.push_root(v);
                    if v.is_undefined()
                        || v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol)
                        || is_callable(vm, v)
                    {
                        vm.restore_roots(iter_mark);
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
                    let step = stringify_value(vm, v, depth + 1, visited, replacer, indent, out);
                    vm.restore_roots(iter_mark);
                    step?;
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

/// Returns the shape of a shape-mode object without host data or array-index keys, whose
/// own keys therefore enumerate in slot order.
fn plain_shape(vm: &Vm, h: Handle) -> Option<ShapeId> {
    if h.kind() != HeapKind::Object {
        return None;
    }
    let obj = vm.heap.obj(h)?;
    if obj.is_dict() || obj.has_host_data() {
        return None;
    }
    let shape = obj.shape();
    (!vm.shapes.keys(shape).iter().any(|k| k.is_index())).then_some(shape)
}

/// Serializes an object from its snapshot `shape`. A slot is read directly while the object
/// keeps that shape; an accessor or a mutated object goes through `[[Get]]`.
#[allow(clippy::too_many_arguments)]
fn stringify_shaped(
    vm: &mut Vm,
    val: JsValue,
    h: Handle,
    shape: ShapeId,
    depth: usize,
    visited: &mut Vec<Handle>,
    replacer: &Replacer,
    indent: &str,
    out: &mut String,
) -> EcmaResult<()> {
    out.push('{');
    let child_indent = indent.repeat(depth + 1);
    let mut first = true;
    for slot in 0..vm.shapes.keys(shape).len() {
        let Some(PropertyKey::String(atom)) = vm.shapes.key_at(shape, slot as u32) else {
            continue;
        };
        let attrs: SlotAttrs = vm.shapes.slot_attrs(shape, slot as u32);
        if !attrs.enumerable() {
            continue;
        }
        let iter_mark = vm.save_roots();
        let direct = if attrs.is_accessor() {
            None
        } else {
            vm.heap
                .obj(h)
                .filter(|o| !o.is_dict() && o.shape() == shape)
                .and_then(|o| o.slot(slot as u32))
        };
        let mut v = match direct {
            Some(v) => v,
            None => {
                let Some(key) = vm.shapes.atoms.arc_str(atom) else {
                    vm.restore_roots(iter_mark);
                    continue;
                };
                vm.get_property(val, &key)?
            }
        };
        vm.push_root(v);
        if v.as_handle().is_some_and(|c| {
            matches!(
                c.kind(),
                HeapKind::Object | HeapKind::Array | HeapKind::Proxy | HeapKind::BigInt
            )
        }) {
            let Some(key) = vm.shapes.atoms.arc_str(atom) else {
                vm.restore_roots(iter_mark);
                continue;
            };
            v = apply_replacer(vm, replacer, val, &key, v)?;
            vm.push_root(v);
        }
        if v.is_undefined()
            || v.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol)
            || is_callable(vm, v)
        {
            vm.restore_roots(iter_mark);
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
        stringify_string(vm.shapes.atoms.str(atom), out);
        out.push(':');
        if !indent.is_empty() {
            out.push(' ');
        }
        let step = stringify_value(vm, v, depth + 1, visited, replacer, indent, out);
        vm.restore_roots(iter_mark);
        step?;
    }
    if !first && !indent.is_empty() {
        out.push('\n');
        out.push_str(&indent.repeat(depth));
    }
    out.push('}');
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
    vm.check_native_stack()?;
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
            // Elements of an array without a property bag are authoritative own data.
            let direct = if holder.as_handle() == Some(h)
                && h.kind() == HeapKind::Array
                && (vm.array_props_len == 0 || !vm.array_props.contains_key(&h))
            {
                match vm.heap.cell(h) {
                    Some(CellRef::Array(a)) => a.at(i).filter(|v| !v.is_empty()),
                    _ => None,
                }
            } else {
                None
            };
            let iter_mark = vm.save_roots();
            let elem = match direct {
                Some(v) => v,
                None => vm.get_property(holder, &i.to_string())?,
            };
            vm.push_root(elem);
            let transforms = matches!(replacer, Replacer::Func(_))
                || elem.as_handle().is_some_and(|c| {
                    matches!(
                        c.kind(),
                        HeapKind::Object | HeapKind::Array | HeapKind::Proxy | HeapKind::BigInt
                    )
                });
            let eff = if transforms {
                apply_replacer(vm, replacer, holder, &i.to_string(), elem)?
            } else {
                elem
            };
            vm.push_root(eff);
            let step = if eff.is_undefined()
                || eff
                    .as_handle()
                    .is_some_and(|h| h.kind() == HeapKind::Symbol)
                || is_callable(vm, eff)
            {
                out.push_str("null");
                Ok(())
            } else {
                stringify_value(vm, eff, depth + 1, visited, replacer, indent, out)
            };
            vm.restore_roots(iter_mark);
            step?;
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

/// A shape transition seen earlier in the same parse: the next key's text and its target.
#[derive(Clone, Copy)]
struct Edge<'a> {
    key: &'a str,
    prop: PropertyKey,
    next: ShapeId,
}

struct JsonParser<'a> {
    src: &'a str,
    /// Byte offset into `src`, always on a character boundary between tokens.
    pos: usize,
    depth: usize,
    track_source: bool,
    /// Slot values of the objects under construction, innermost last.
    values: RootedVec,
    /// Last transition taken from each shape, keyed by shape id.
    edges: FxHashMap<u32, Edge<'a>>,
}

impl<'a> JsonParser<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    #[inline]
    fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    /// Computes 1-based `(line, column)` and UTF-16 `pos` lazily for error messages only.
    #[cold]
    fn line_col_u16(&self, byte_pos: usize) -> (usize, usize, usize) {
        let clamped = byte_pos.min(self.src.len());
        let mut u16_pos = 0usize;
        let mut line = 1usize;
        let mut col = 1usize;
        let prefix = self.src.get(..clamped).unwrap_or(self.src);
        for c in prefix.chars() {
            let units = c.len_utf16();
            u16_pos += units;
            if c == '\n' {
                line += 1;
                col = 1;
            } else {
                col += units;
            }
        }
        (u16_pos, line, col)
    }

    #[cold]
    fn err_at(&self, msg: &str, byte_pos: usize) -> EcmaError {
        let (pos, line, col) = self.line_col_u16(byte_pos);
        EcmaError::SyntaxError(format!(
            "{msg} in JSON at position {pos} (line {line} column {col})"
        ))
    }

    #[cold]
    fn unexpected_token_err(&self, byte_pos: usize) -> EcmaError {
        let Some(tok) = self.src.get(byte_pos..).and_then(|s| s.chars().next()) else {
            return EcmaError::SyntaxError("Unexpected end of JSON input".into());
        };
        let mut snippet = String::new();
        for ch in self.src.chars().take(20) {
            snippet.push(ch);
        }
        EcmaError::SyntaxError(format!(
            "Unexpected token '{tok}', \"{snippet}\" is not valid JSON"
        ))
    }

    fn slice_from(&self, start: usize) -> String {
        self.src.get(start..self.pos).unwrap_or_default().to_owned()
    }

    fn primitive(&self, val: JsValue, start: usize) -> (JsValue, Option<ParsedSource>) {
        let node = self.track_source.then(|| ParsedSource::Primitive {
            expected: val,
            source: self.slice_from(start),
        });
        (val, node)
    }

    fn parse_value(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        self.skip_ws();
        let start = self.pos;
        let val = match self.peek() {
            Some(b'"') => {
                let s = self.parse_string()?;
                match s.as_bytes() {
                    &[b] if b.is_ascii() => vm.get_or_alloc_ascii_char(b)?,
                    _ => JsValue::from_handle(vm.heap.alloc_str_from_key(&s)?),
                }
            }
            Some(b'[') => return self.parse_array(vm),
            Some(b'{') => return self.parse_object(vm),
            Some(b't') => self.expect_literal("true", JsValue::from_bool(true))?,
            Some(b'f') => self.expect_literal("false", JsValue::from_bool(false))?,
            Some(b'n') => self.expect_literal("null", JsValue::null())?,
            Some(b'-' | b'0'..=b'9') => self.parse_number()?,
            _ => {
                return Err(self.unexpected_token_err(self.pos));
            }
        };
        Ok(self.primitive(val, start))
    }

    fn expect_literal(&mut self, lit: &str, val: JsValue) -> EcmaResult<JsValue> {
        let start = self.pos;
        for &expected in lit.as_bytes() {
            match self.advance() {
                Some(b) if b == expected => {}
                Some(_) => return Err(self.unexpected_token_err(start)),
                None => {
                    return Err(EcmaError::SyntaxError(
                        "Unexpected end of JSON input".into(),
                    ));
                }
            }
        }
        Ok(val)
    }

    fn parse_hex4(&mut self) -> EcmaResult<u16> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let cur = self.pos;
            let b = self
                .advance()
                .ok_or_else(|| self.err_at("Bad Unicode escape", cur))?;
            let digit = char::from(b)
                .to_digit(16)
                .ok_or_else(|| self.err_at("Bad Unicode escape", cur))?;
            val = (val << 4) | (digit as u16);
        }
        Ok(val)
    }

    /// Parses a string token. Text without escapes borrows from the source.
    fn parse_string(&mut self) -> EcmaResult<Cow<'a, str>> {
        self.pos += 1;
        let src: &'a str = self.src;
        let mut out = String::new();
        let mut u16_buf: Option<Vec<u16>> = None;
        let mut run = self.pos;
        loop {
            let rest = src.as_bytes().get(self.pos..).unwrap_or_default();
            let Some(skip) = rest
                .iter()
                .position(|&b| b == b'"' || b == b'\\' || b < 0x20)
            else {
                return Err(self.err_at("Unterminated string", self.src.len()));
            };
            self.pos += skip;
            let text = src.get(run..self.pos).unwrap_or_default();
            match self.advance() {
                Some(b'"') => {
                    if let Some(mut units) = u16_buf {
                        units.extend(text.encode_utf16());
                        return Ok(if crate::heap::has_lone_surrogate_u16(&units) {
                            Cow::Owned(crate::heap::encode_utf16_key(&units))
                        } else {
                            Cow::Owned(String::from_utf16_lossy(&units))
                        });
                    }
                    return Ok(if out.is_empty() {
                        Cow::Borrowed(text)
                    } else {
                        out.push_str(text);
                        Cow::Owned(out)
                    });
                }
                Some(b'\\') => {
                    if let Some(buf) = u16_buf.as_mut() {
                        buf.extend(text.encode_utf16());
                    } else {
                        out.push_str(text);
                    }
                    self.parse_escape(&mut out, &mut u16_buf)?;
                    run = self.pos;
                }
                _ => {
                    return Err(self.err_at(
                        "Bad control character in string literal",
                        self.pos.saturating_sub(1),
                    ));
                }
            }
        }
    }

    fn parse_escape(&mut self, out: &mut String, u16_buf: &mut Option<Vec<u16>>) -> EcmaResult<()> {
        let esc_pos = self.pos;
        let esc = self
            .advance()
            .ok_or_else(|| self.err_at("Unterminated string", esc_pos))?;
        let push_char = |c: char, out: &mut String, u16_buf: &mut Option<Vec<u16>>| {
            if let Some(buf) = u16_buf.as_mut() {
                let mut tmp = [0u16; 2];
                buf.extend_from_slice(c.encode_utf16(&mut tmp));
            } else {
                out.push(c);
            }
        };
        match esc {
            b'"' => push_char('"', out, u16_buf),
            b'\\' => push_char('\\', out, u16_buf),
            b'/' => push_char('/', out, u16_buf),
            b'n' => push_char('\n', out, u16_buf),
            b'r' => push_char('\r', out, u16_buf),
            b't' => push_char('\t', out, u16_buf),
            b'b' => push_char('\u{0008}', out, u16_buf),
            b'f' => push_char('\u{000c}', out, u16_buf),
            b'u' => {
                let code = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if self.src.as_bytes().get(self.pos..self.pos + 2) == Some(&b"\\u"[..]) {
                        let saved = self.pos;
                        self.pos += 2;
                        let low = self.parse_hex4()?;
                        if (0xDC00..=0xDFFF).contains(&low) {
                            let cp = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            if let Some(c) = char::from_u32(cp) {
                                push_char(c, out, u16_buf);
                            }
                        } else {
                            self.pos = saved;
                            let buf = u16_buf.get_or_insert_with(|| out.encode_utf16().collect());
                            buf.push(code);
                        }
                    } else {
                        let buf = u16_buf.get_or_insert_with(|| out.encode_utf16().collect());
                        buf.push(code);
                    }
                } else if (0xDC00..=0xDFFF).contains(&code) {
                    let buf = u16_buf.get_or_insert_with(|| out.encode_utf16().collect());
                    buf.push(code);
                } else if let Some(c) = char::from_u32(u32::from(code)) {
                    push_char(c, out, u16_buf);
                }
            }
            _ => {
                return Err(self.err_at("Bad escaped character", esc_pos));
            }
        }
        Ok(())
    }

    fn skip_digits(&mut self) -> usize {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        self.pos - start
    }

    fn parse_number(&mut self) -> EcmaResult<JsValue> {
        let start = self.pos;
        let negative = self.peek() == Some(b'-');
        if negative {
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.skip_digits();
            }
            _ => return Err(self.err_at("No number after minus sign", self.pos)),
        }
        let int_end = self.pos;
        let mut integral = true;
        if self.peek() == Some(b'.') {
            integral = false;
            self.pos += 1;
            if self.skip_digits() == 0 {
                return Err(self.err_at("Unterminated fractional number", self.pos));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            integral = false;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.skip_digits() == 0 {
                return Err(self.err_at("Exponent part is missing a number", self.pos));
            }
        }
        // Fifteen digits stay exact in `f64`.
        if integral && int_end - int_start <= 15 {
            let digits = self
                .src
                .as_bytes()
                .get(int_start..int_end)
                .unwrap_or_default();
            let n = digits
                .iter()
                .fold(0i64, |n, &d| n * 10 + i64::from(d - b'0'));
            let n = n as f64;
            return Ok(Vm::number_to_value(if negative { -n } else { n }));
        }
        let text = self.src.get(start..self.pos).unwrap_or_default();
        let n = text
            .parse::<f64>()
            .map_err(|_| self.err_at("Invalid number", start))?;
        Ok(Vm::number_to_value(n))
    }

    fn parse_array(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        vm.check_native_stack()?;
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
        self.pos += 1;
        let mut elems = vm.rooted_vec_with_capacity(4);
        let mut src_elems = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
        } else {
            let mut count = 0usize;
            loop {
                if count & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                count += 1;
                let (elem, elem_node) = self.parse_value(vm)?;
                elems.push(vm, elem);
                if let Some(n) = elem_node {
                    src_elems.push(n);
                }
                self.skip_ws();
                let sep_pos = self.pos;
                match self.advance() {
                    Some(b',') => {}
                    Some(b']') => break,
                    _ => {
                        return Err(self.err_at("Expected ',' or ']' after array element", sep_pos));
                    }
                }
            }
        }
        let raw_elems = elems.take(vm);
        let h = vm.heap.alloc_array(raw_elems)?;
        let val = JsValue::from_handle(h);
        if self.track_source {
            vm.push_root(val);
        }
        let node = self.track_source.then_some(ParsedSource::Array {
            expected: val,
            elements: src_elems,
        });
        Ok((val, node))
    }

    fn parse_object(&mut self, vm: &mut Vm) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        vm.check_native_stack()?;
        if self.depth >= MAX_JSON_DEPTH {
            return Err(EcmaError::SyntaxError(
                "Maximum JSON nesting depth exceeded".into(),
            ));
        }
        self.depth += 1;
        let base = self.values.len(vm);
        let res = self.parse_object_inner(vm, base);
        while self.values.len(vm) > base {
            let _ = self.values.pop(vm);
        }
        self.depth -= 1;
        res
    }

    /// Consumes `"key"` when the source continues with the cached key text.
    #[inline]
    fn match_key(&mut self, key: &str) -> bool {
        let end = self.pos + 1 + key.len();
        let bytes = self.src.as_bytes();
        let hit =
            bytes.get(self.pos + 1..end) == Some(key.as_bytes()) && bytes.get(end) == Some(&b'"');
        if hit {
            self.pos = end + 1;
        }
        hit
    }

    fn parse_object_inner(
        &mut self,
        vm: &mut Vm,
        base: usize,
    ) -> EcmaResult<(JsValue, Option<ParsedSource>)> {
        self.pos += 1;
        // Slots collect in `values` while the object stays in shape mode. It is allocated
        // once at the end, or earlier when it must leave the transition tree.
        let mut shape = ShapeId::ROOT;
        let mut obj: Option<Handle> = None;
        let mut src_entries = Vec::new();
        self.skip_ws();
        let mut more = self.peek() != Some(b'}');
        if !more {
            self.pos += 1;
        }
        let mut count = 0usize;
        while more {
            if count & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            count += 1;
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err_at("Expected property name or '}'", self.pos));
            }
            let cached = match self.edges.get(&shape.0).copied() {
                Some(edge) if obj.is_none() && self.match_key(edge.key) => Some(edge),
                _ => None,
            };
            let key = match cached {
                Some(edge) => Cow::Borrowed(edge.key),
                None => self.parse_string()?,
            };
            self.skip_ws();
            let colon_pos = self.pos;
            if self.advance() != Some(b':') {
                return Err(self.err_at("Expected ':' after property name", colon_pos));
            }
            let (val, val_node) = self.parse_value(vm)?;
            if self.track_source && val.as_handle().is_some() {
                vm.push_root(val);
            }
            if let Some(edge) = cached
                && self.values.len(vm) - base < DICT_MODE_THRESHOLD
            {
                self.values.push(vm, val);
                shape = edge.next;
            } else {
                let prop = cached.map_or_else(|| vm.shapes.atoms.key(&key), |e| e.prop);
                let count = self.values.len(vm) - base;
                let step = if obj.is_none() && count < DICT_MODE_THRESHOLD {
                    vm.shapes
                        .try_transition_key(shape, prop, SlotAttrs::DEFAULT)
                        .ok()
                } else {
                    None
                };
                match step {
                    Some((next, _, true)) => {
                        self.values.push(vm, val);
                        if let Cow::Borrowed(text) = key {
                            self.edges.insert(
                                shape.0,
                                Edge {
                                    key: text,
                                    prop,
                                    next,
                                },
                            );
                        }
                        shape = next;
                    }
                    // A duplicate key overwrites its slot.
                    Some((_, slot, false)) => {
                        self.values.set(vm, base + slot as usize, val);
                    }
                    None => {
                        let h = match obj {
                            Some(h) => h,
                            None => {
                                let h = self.finish_object(vm, base, shape)?;
                                vm.push_root(JsValue::from_handle(h));
                                h
                            }
                        };
                        obj = Some(h);
                        let _ = vm.heap.set_property_key(h, prop, val, &mut vm.shapes)?;
                    }
                }
            }
            if let Some(n) = val_node {
                src_entries.push((key.into_owned(), n));
            }
            self.skip_ws();
            let sep_pos = self.pos;
            match self.advance() {
                Some(b',') => {}
                Some(b'}') => more = false,
                _ => {
                    return Err(self.err_at("Expected ',' or '}' after property value", sep_pos));
                }
            }
        }
        let h = match obj {
            Some(h) => h,
            None => self.finish_object(vm, base, shape)?,
        };
        let val = JsValue::from_handle(h);
        if self.track_source {
            vm.push_root(val);
        }
        let node = self.track_source.then_some(ParsedSource::Object {
            expected: val,
            entries: src_entries,
        });
        Ok((val, node))
    }

    fn finish_object(&mut self, vm: &mut Vm, base: usize, shape: ShapeId) -> EcmaResult<Handle> {
        let slots = self
            .values
            .as_slice(vm)
            .get(base..)
            .unwrap_or_default()
            .to_vec();
        let h = vm
            .heap
            .alloc_object_with_slots(vm.cur_realm.object_proto, shape, &slots)?;
        while self.values.len(vm) > base {
            let _ = self.values.pop(vm);
        }
        Ok(h)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::runtime::Realm;

    fn eval(src: &str) -> String {
        let mut realm = Realm::new().expect("realm init");
        let val = realm.eval(src).expect("eval ok");
        realm.format_value(val)
    }

    #[test]
    fn parse_shape_cache_handles_repeats_duplicates_and_large_objects() {
        assert_eq!(
            eval(
                r#"var a = JSON.parse('[{"a":1,"b":"x","c":3,"d":4,"e":5},{"a":6,"b":"y","c":7,"d":8,"e":9},{"a":1,"a":2},{"0":1,"__proto__":2},{}]');
                   var big = "{" + Array.from({length: 80}, (_, i) => '"k' + i + '":' + i).join(",") + "}";
                   var o = JSON.parse(big);
                   [JSON.stringify(a), Object.keys(o).length, o.k79, JSON.parse("-0") === 0,
                    1 / JSON.parse("-0"), JSON.parse("[1.5e2,12345678901234567]")[0]].join(";")"#
            ),
            "[{\"a\":1,\"b\":\"x\",\"c\":3,\"d\":4,\"e\":5},\
             {\"a\":6,\"b\":\"y\",\"c\":7,\"d\":8,\"e\":9},{\"a\":2},\
             {\"0\":1,\"__proto__\":2},{}];80;79;true;-Infinity;150"
        );
    }

    #[test]
    fn stringify_sees_a_to_json_installed_mid_walk() {
        assert_eq!(
            eval(
                r#"var a = {x: {}, get y() {
                       Object.prototype.toJSON = function () { return "T"; };
                       return 1;
                   }, z: {}};
                   JSON.stringify(a)"#
            ),
            "{\"x\":{},\"y\":1,\"z\":\"T\"}"
        );
    }

    #[test]
    fn stringify_fast_path_keeps_getters_to_json_and_mutation() {
        assert_eq!(
            eval(
                r#"var o = {a: {toJSON() { o.b = 9; delete o.c; return 1; }}, b: 2, c: 3,
                            get d() { return "q\"\n"; }, e: undefined, f: new Boolean(false),
                            g: new Number(4), h: [1, , "s"]};
                   JSON.stringify(o)"#
            ),
            "{\"a\":1,\"b\":9,\"d\":\"q\\\"\\n\",\"f\":false,\"g\":4,\"h\":[1,null,\"s\"]}"
        );
    }
}
