//! Global URI encoding/decoding functions (ECMA-262 19.2.6) and Annex B `escape`/`unescape`.

use crate::builtins::error_builtins::alloc_error_object;
use crate::error::{EcmaError, EcmaResult};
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
        vm.globals.insert(name.into(), val);
    }
    Ok(())
}

fn uri_error(vm: &mut Vm, msg: &str) -> EcmaError {
    if let Ok(obj) = alloc_error_object(vm, "URIError", msg, None) {
        vm.pending_exception = Some(obj);
    }
    EcmaError::Thrown(format!("URIError: {msg}"))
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

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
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

fn decode_pct_byte(bytes: &[u8], pos: usize) -> Option<u8> {
    if pos + 2 >= bytes.len() || bytes[pos] != b'%' {
        return None;
    }
    let hi = hex_val(bytes[pos + 1])?;
    let lo = hex_val(bytes[pos + 2])?;
    Some((hi << 4) | lo)
}

fn decode_uri_impl(vm: &mut Vm, input: &str, preserve_reserved: bool) -> EcmaResult<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b != b'%' {
            out.push(b);
            i += 1;
            continue;
        }
        let Some(first) = decode_pct_byte(bytes, i) else {
            return Err(uri_error(vm, "URI malformed"));
        };
        if first < 0x80 {
            if preserve_reserved && is_uri_reserved(first) {
                out.extend_from_slice(&bytes[i..i + 3]);
            } else {
                out.push(first);
            }
            i += 3;
            continue;
        }
        let seq_len = match first {
            0xC2..=0xDF => 2usize,
            0xE0..=0xEF => 3usize,
            0xF0..=0xF4 => 4usize,
            _ => return Err(uri_error(vm, "URI malformed")),
        };
        let mut seq = [0u8; 4];
        seq[0] = first;
        for (k, slot) in seq.iter_mut().enumerate().take(seq_len).skip(1) {
            let Some(cont) = decode_pct_byte(bytes, i + k * 3) else {
                return Err(uri_error(vm, "URI malformed"));
            };
            if (cont & 0xC0) != 0x80 {
                return Err(uri_error(vm, "URI malformed"));
            }
            *slot = cont;
        }
        if std::str::from_utf8(&seq[..seq_len]).is_err() {
            return Err(uri_error(vm, "URI malformed"));
        }
        out.extend_from_slice(&seq[..seq_len]);
        i += seq_len * 3;
    }

    String::from_utf8(out).map_err(|_| uri_error(vm, "URI malformed"))
}

fn escape_impl(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for cu in input.encode_utf16() {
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

fn unescape_impl(input: &str) -> String {
    let units: Vec<u16> = input.encode_utf16().collect();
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

    String::from_utf16_lossy(&out)
}

#[inline]
fn hex_val_u16(cu: u16) -> Option<u8> {
    if cu <= 0x7F { hex_val(cu as u8) } else { None }
}

fn arg_to_string(vm: &Vm, args: &[JsValue]) -> String {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    vm.format_value(val)
}

fn global_encode_uri(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let input = arg_to_string(vm, args);
    vm.heap.alloc_string(encode_uri_impl(&input, true))
}

fn global_decode_uri(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let input = arg_to_string(vm, args);
    let decoded = decode_uri_impl(vm, &input, true)?;
    vm.heap.alloc_string(decoded)
}

fn global_encode_uri_component(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let input = arg_to_string(vm, args);
    vm.heap.alloc_string(encode_uri_impl(&input, false))
}

fn global_decode_uri_component(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let input = arg_to_string(vm, args);
    let decoded = decode_uri_impl(vm, &input, false)?;
    vm.heap.alloc_string(decoded)
}

fn global_escape(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let input = arg_to_string(vm, args);
    vm.heap.alloc_string(escape_impl(&input))
}

fn global_unescape(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let input = arg_to_string(vm, args);
    vm.heap.alloc_string(unescape_impl(&input))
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
