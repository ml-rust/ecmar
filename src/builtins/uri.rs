//! Global URI encoding/decoding functions (ECMA-262 19.2.6) and Annex B `escape`/`unescape`.

use crate::builtins::error_builtins::alloc_error_object;
use crate::error::{EcmaError, EcmaResult};
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::HeapKind;
use crate::value::JsValue;
use crate::vm::Vm;

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Installs `encodeURI`, `decodeURI`, `encodeURIComponent`, `decodeURIComponent`,
/// `escape`, and `unescape` onto `vm`.
pub(crate) fn install(vm: &mut Vm) -> EcmaResult<()> {
    let fns: [(&str, crate::vm::BuiltinFn); 6] = [
        ("encodeURI", global_encode_uri),
        ("decodeURI", global_decode_uri),
        ("encodeURIComponent", global_encode_uri_component),
        ("decodeURIComponent", global_decode_uri_component),
        ("escape", global_escape),
        ("unescape", global_unescape),
    ];
    for (name, f) in fns {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, 1)?;
        vm.cur_realm.globals.insert(name.into(), val);
    }
    Ok(())
}

fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(nid) = fn_val
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    else {
        return Ok(());
    };
    let bag = match vm.native_props.get(&nid).copied() {
        Some(h) => h,
        None => {
            let h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.native_props.insert(nid, h);
            vm.mark_native_prop_dirty(nid);
            h
        }
    };
    let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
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

fn uri_error(vm: &mut Vm, msg: &str) -> EcmaError {
    if let Ok(obj) = alloc_error_object(vm, "URIError", msg, None) {
        vm.pending_exception = Some(obj);
    }
    EcmaError::Thrown(format!("URIError: {msg}"))
}

fn type_error(vm: &mut Vm, msg: &str) -> EcmaError {
    if let Ok(obj) = alloc_error_object(vm, "TypeError", msg, None) {
        vm.pending_exception = Some(obj);
    }
    EcmaError::Thrown(format!("TypeError: {msg}"))
}

#[inline]
fn is_uri_component_unescaped(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')'
        )
}

#[inline]
fn is_uri_reserved(b: u8) -> bool {
    matches!(
        b,
        b';' | b',' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b'#'
    )
}

#[inline]
fn is_uri_unescaped(b: u8) -> bool {
    is_uri_component_unescaped(b) || is_uri_reserved(b)
}

#[inline]
fn is_escape_unescaped(cu: u16) -> bool {
    if cu > 0x7F {
        return false;
    }
    let b = cu as u8;
    b.is_ascii_alphanumeric() || matches!(b, b'@' | b'*' | b'_' | b'+' | b'-' | b'.' | b'/')
}

const HEX_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = 0u8;
    while i < 10 {
        lut[(b'0' + i) as usize] = i;
        i += 1;
    }
    let mut j = 0u8;
    while j < 6 {
        lut[(b'A' + j) as usize] = 10 + j;
        lut[(b'a' + j) as usize] = 10 + j;
        j += 1;
    }
    lut
};

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    let v = HEX_LUT[b as usize];
    if v != 0xFF { Some(v) } else { None }
}

fn push_pct_byte(out: &mut String, b: u8) {
    out.push('%');
    out.push(HEX_UPPER[(b >> 4) as usize] as char);
    out.push(HEX_UPPER[(b & 0x0F) as usize] as char);
}

fn encode_uri_impl(input: &str, keep_reserved: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        let keep = if keep_reserved {
            is_uri_unescaped(b)
        } else {
            is_uri_component_unescaped(b)
        };
        if keep {
            out.push(b as char);
        } else {
            push_pct_byte(&mut out, b);
        }
    }
    out
}

#[inline]
fn decode_pct_byte(bytes: &[u8], pos: usize) -> Option<u8> {
    if pos + 2 >= bytes.len() || bytes[pos] != b'%' {
        return None;
    }
    let hi = HEX_LUT[bytes[pos + 1] as usize];
    let lo = HEX_LUT[bytes[pos + 2] as usize];
    if (hi | lo) == 0xFF {
        return None;
    }
    Some((hi << 4) | lo)
}

/// Decodes percent-encoded UTF-8 sequences. Returns `Ok(None)` if `input` contains no `'%'`.
fn decode_uri_bytes(input: &str, preserve_reserved: bool) -> Result<Option<String>, ()> {
    let bytes = input.as_bytes();
    let Some(first_pct) = bytes.iter().position(|&b| b == b'%') else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..first_pct]);
    let mut i = first_pct;

    while i < bytes.len() {
        let Some(first) = decode_pct_byte(bytes, i) else {
            return Err(());
        };
        if first < 0x80 {
            if preserve_reserved && is_uri_reserved(first) {
                out.extend_from_slice(&bytes[i..i + 3]);
            } else {
                out.push(first);
            }
            i += 3;
        } else {
            match first {
                0xC2..=0xDF => {
                    let cont = decode_pct_byte(bytes, i + 3).ok_or(())?;
                    if (cont & 0xC0) != 0x80 {
                        return Err(());
                    }
                    out.extend_from_slice(&[first, cont]);
                    i += 6;
                }
                0xE0..=0xEF => {
                    let c1 = decode_pct_byte(bytes, i + 3).ok_or(())?;
                    let c2 = decode_pct_byte(bytes, i + 6).ok_or(())?;
                    let c1_ok = match first {
                        0xE0 => (0xA0..=0xBF).contains(&c1),
                        0xED => (0x80..=0x9F).contains(&c1),
                        _ => (c1 & 0xC0) == 0x80,
                    };
                    if !c1_ok || (c2 & 0xC0) != 0x80 {
                        return Err(());
                    }
                    out.extend_from_slice(&[first, c1, c2]);
                    i += 9;
                }
                0xF0..=0xF4 => {
                    let c1 = decode_pct_byte(bytes, i + 3).ok_or(())?;
                    let c2 = decode_pct_byte(bytes, i + 6).ok_or(())?;
                    let c3 = decode_pct_byte(bytes, i + 9).ok_or(())?;
                    let c1_ok = match first {
                        0xF0 => (0x90..=0xBF).contains(&c1),
                        0xF4 => (0x80..=0x8F).contains(&c1),
                        _ => (c1 & 0xC0) == 0x80,
                    };
                    if !c1_ok || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80 {
                        return Err(());
                    }
                    out.extend_from_slice(&[first, c1, c2, c3]);
                    i += 12;
                }
                _ => return Err(()),
            }
        }
        if i < bytes.len() && bytes[i] != b'%' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.extend_from_slice(&bytes[start..i]);
        }
    }

    String::from_utf8(out).map(Some).map_err(|_| ())
}

fn escape_utf16_units(capacity: usize, units: impl Iterator<Item = u16>) -> String {
    let mut out = String::with_capacity(capacity);
    for cu in units {
        if is_escape_unescaped(cu) {
            out.push((cu as u8) as char);
        } else if cu < 0x100 {
            push_pct_byte(&mut out, cu as u8);
        } else {
            out.push('%');
            out.push('u');
            out.push(HEX_UPPER[((cu >> 12) & 0x0F) as usize] as char);
            out.push(HEX_UPPER[((cu >> 8) & 0x0F) as usize] as char);
            out.push(HEX_UPPER[((cu >> 4) & 0x0F) as usize] as char);
            out.push(HEX_UPPER[(cu & 0x0F) as usize] as char);
        }
    }
    out
}

fn unescape_units(units: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0usize;

    while i < units.len() {
        let cu = units[i];
        if cu == u16::from(b'%') {
            if i + 5 < units.len()
                && units[i + 1] == u16::from(b'u')
                && let (Some(a), Some(b), Some(c), Some(d)) = (
                    hex_val_u16(units[i + 2]),
                    hex_val_u16(units[i + 3]),
                    hex_val_u16(units[i + 4]),
                    hex_val_u16(units[i + 5]),
                )
            {
                let code =
                    (u16::from(a) << 12) | (u16::from(b) << 8) | (u16::from(c) << 4) | u16::from(d);
                out.push(code);
                i += 6;
                continue;
            }
            if i + 2 < units.len()
                && let (Some(a), Some(b)) = (hex_val_u16(units[i + 1]), hex_val_u16(units[i + 2]))
            {
                out.push(u16::from((a << 4) | b));
                i += 3;
                continue;
            }
        }
        out.push(cu);
        i += 1;
    }

    out
}

#[inline]
fn hex_val_u16(cu: u16) -> Option<u8> {
    if cu <= 0x7F { hex_val(cu as u8) } else { None }
}

#[inline]
fn is_js_object(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn
        )
    })
}

#[inline]
fn is_callable(val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn))
}

fn check_not_symbol(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    if val
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(type_error(vm, "Cannot convert a Symbol value to a string"));
    }
    Ok(val)
}

fn to_string_coerc_prim(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    if !is_js_object(val) {
        return check_not_symbol(vm, val);
    }
    let to_prim = if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(tp_sym) = vm.get_property(sym_ctor, "toPrimitive")
        && tp_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(tp_sym).into_owned();
        Some(vm.get_property(val, &key)?)
    } else {
        None
    };
    if let Some(exotic) = to_prim
        && !exotic.is_undefined()
        && !exotic.is_null()
    {
        if !is_callable(exotic) {
            return Err(type_error(vm, "Symbol.toPrimitive is not a function"));
        }
        let hint = vm.heap.alloc_string("string")?;
        let res = vm.call_value(exotic, val, &[hint])?;
        if is_js_object(res) {
            return Err(type_error(vm, "Cannot convert object to primitive value"));
        }
        return check_not_symbol(vm, res);
    }
    for method_name in ["toString", "valueOf"] {
        let method = vm.get_property(val, method_name)?;
        if is_callable(method) {
            let res = vm.call_value(method, val, &[])?;
            if !is_js_object(res) {
                return check_not_symbol(vm, res);
            }
        }
    }
    Err(type_error(vm, "Cannot convert object to primitive value"))
}

fn check_no_lone_surrogate(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<String> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let prim = vm.to_primitive_hint(val, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    if let Some(h) = prim
        .as_handle()
        .filter(|h| h.kind() == crate::value::HeapKind::String)
        && vm.heap.string_has_lone_surrogate(h)
    {
        return Err(uri_error(vm, "URI malformed"));
    }
    Ok(vm.format_value(prim))
}

fn global_encode_uri(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let input = check_no_lone_surrogate(vm, args)?;
    vm.heap.alloc_string(encode_uri_impl(&input, true))
}

fn decode_uri_preserving_surrogates(
    vm: &mut Vm,
    args: &[JsValue],
    preserve_reserved: bool,
) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let prim = vm.to_primitive_hint(val, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    if let Some(h) = prim
        .as_handle()
        .filter(|h| h.kind() == crate::value::HeapKind::String)
        && vm.heap.string_has_lone_surrogate(h)
    {
        let units = vm.heap.collect_utf16_units(h);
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
                    if !chunk.contains(&u16::from(b'%')) {
                        out.extend_from_slice(&chunk);
                    } else {
                        let s = String::from_utf16_lossy(&chunk);
                        match decode_uri_bytes(&s, preserve_reserved) {
                            Ok(Some(dec)) => out.extend(dec.encode_utf16()),
                            Ok(None) => out.extend_from_slice(&chunk),
                            Err(()) => return Err(uri_error(vm, "URI malformed")),
                        }
                    }
                    chunk.clear();
                }
                out.push(u);
                i += 1;
            } else if crate::heap::is_low_surrogate(u) {
                if !chunk.is_empty() {
                    if !chunk.contains(&u16::from(b'%')) {
                        out.extend_from_slice(&chunk);
                    } else {
                        let s = String::from_utf16_lossy(&chunk);
                        match decode_uri_bytes(&s, preserve_reserved) {
                            Ok(Some(dec)) => out.extend(dec.encode_utf16()),
                            Ok(None) => out.extend_from_slice(&chunk),
                            Err(()) => return Err(uri_error(vm, "URI malformed")),
                        }
                    }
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
            if !chunk.contains(&u16::from(b'%')) {
                out.extend_from_slice(&chunk);
            } else {
                let s = String::from_utf16_lossy(&chunk);
                match decode_uri_bytes(&s, preserve_reserved) {
                    Ok(Some(dec)) => out.extend(dec.encode_utf16()),
                    Ok(None) => out.extend_from_slice(&chunk),
                    Err(()) => return Err(uri_error(vm, "URI malformed")),
                }
            }
        }
        return vm
            .heap
            .alloc_utf16_string_vec(out)
            .map(JsValue::from_handle);
    }
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::String)
    {
        let result = vm
            .heap
            .as_str(prim)
            .map(|input| decode_uri_bytes(&input, preserve_reserved));
        if let Some(res) = result {
            return match res {
                Ok(None) => Ok(prim),
                Ok(Some(decoded)) => vm.heap.alloc_string(decoded),
                Err(()) => Err(uri_error(vm, "URI malformed")),
            };
        }
    }
    let input = vm.format_value(prim);
    match decode_uri_bytes(&input, preserve_reserved) {
        Ok(None) => vm.heap.alloc_string(input),
        Ok(Some(decoded)) => vm.heap.alloc_string(decoded),
        Err(()) => Err(uri_error(vm, "URI malformed")),
    }
}

fn global_decode_uri(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    decode_uri_preserving_surrogates(vm, args, true)
}

fn global_encode_uri_component(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let input = check_no_lone_surrogate(vm, args)?;
    vm.heap.alloc_string(encode_uri_impl(&input, false))
}

fn global_decode_uri_component(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    decode_uri_preserving_surrogates(vm, args, false)
}

fn global_escape(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let prim = to_string_coerc_prim(vm, val)?;
    let out = if let Some(h) = prim.as_handle().filter(|h| h.kind() == HeapKind::String)
        && vm.heap.string_has_lone_surrogate(h)
    {
        let units = vm.heap.collect_utf16_units(h);
        escape_utf16_units(units.len(), units.into_iter())
    } else {
        let input = vm.format_value(prim);
        escape_utf16_units(input.len(), input.encode_utf16())
    };
    vm.heap.alloc_string(out)
}

fn global_unescape(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let prim = to_string_coerc_prim(vm, val)?;
    let out = if let Some(h) = prim.as_handle().filter(|h| h.kind() == HeapKind::String)
        && vm.heap.string_has_lone_surrogate(h)
    {
        let units = vm.heap.collect_utf16_units(h);
        unescape_units(&units)
    } else {
        let input = vm.format_value(prim);
        let units: Vec<u16> = input.encode_utf16().collect();
        unescape_units(&units)
    };
    vm.heap
        .alloc_utf16_string_vec(out)
        .map(JsValue::from_handle)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::runtime::Realm;

    fn eval_str(src: &str) -> String {
        let mut realm = Realm::new().expect("realm");
        let val = realm.eval(src).expect("eval");
        realm.format_value(val)
    }

    #[test]
    fn encode_decode_uri_component_round_trip() {
        assert_eq!(
            eval_str("encodeURIComponent(\"a-z_0.9!~*'()\")"),
            "a-z_0.9!~*'()"
        );
        assert_eq!(
            eval_str("encodeURIComponent(\";,/?:@&=+$# hello\")"),
            "%3B%2C%2F%3F%3A%40%26%3D%2B%24%23%20hello"
        );
        assert_eq!(
            eval_str("decodeURIComponent(encodeURIComponent(\";,/?:@&=+$# café 🌍\"))"),
            ";,/?:@&=+$# café 🌍"
        );
    }

    #[test]
    fn encode_decode_uri_preserves_reserved() {
        assert_eq!(
            eval_str("encodeURI(\"https://example.com/a b?c=1&d=café#top\")"),
            "https://example.com/a%20b?c=1&d=caf%C3%A9#top"
        );
        assert_eq!(
            eval_str("decodeURI(\"https://example.com/a%20b%3Fc%3D1%26d%3Dcaf%C3%A9%23top\")"),
            "https://example.com/a b%3Fc%3D1%26d%3Dcafé%23top"
        );
    }

    #[test]
    fn decode_uri_malformed_throws_uri_error() {
        assert_eq!(
            eval_str("(() => { try { decodeURIComponent('%'); } catch (e) { return e.name; } })()"),
            "URIError"
        );
        assert_eq!(
            eval_str(
                "(() => { try { decodeURIComponent('%E0%A4%A'); } catch (e) { return e.name; } })()"
            ),
            "URIError"
        );
        assert_eq!(
            eval_str("(() => { try { decodeURI('%C0%AF'); } catch (e) { return e.name; } })()"),
            "URIError"
        );
    }

    #[test]
    fn escape_and_unescape_round_trip() {
        assert_eq!(eval_str("escape(\"abc@_+-./\")"), "abc@_+-./");
        assert_eq!(eval_str("escape(\"a b\")"), "a%20b");
        assert_eq!(eval_str("escape(\"€\")"), "%u20AC");
        assert_eq!(
            eval_str("unescape(escape(\"hello world €!\"))"),
            "hello world €!"
        );
    }
}
