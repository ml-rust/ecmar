//! `JSON.parse` and `JSON.stringify` implementation.

use std::fmt::Write as _;

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

/// Maximum nesting depth permitted in `JSON.parse` and `JSON.stringify`.
const MAX_JSON_DEPTH: usize = 256;

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let json = vm.heap.alloc_object(Some(proto))?;
    let parse = vm.alloc_builtin(json_parse)?;
    let stringify = vm.alloc_builtin(json_stringify)?;
    let _ = vm.heap.set_property(json, "parse", parse, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(json, "stringify", stringify, &mut vm.shapes)?;
    vm.globals.insert("JSON".into(), JsValue::from_handle(json));
    Ok(())
}

/// Parses a JSON source string directly into a [`JsValue`] without invoking `eval`.
pub(crate) fn parse_json_str(vm: &mut Vm, src: &str) -> EcmaResult<JsValue> {
    let mut parser = JsonParser {
        chars: src.chars().collect(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_value(vm)?;
    parser.skip_ws();
    if parser.pos < parser.chars.len() {
        return Err(EcmaError::SyntaxError(
            "Unexpected trailing JSON input".into(),
        ));
    }
    Ok(val)
}

fn json_parse(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let src = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    parse_json_str(vm, &src)
}

fn json_stringify(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let mut out = String::new();
    let mut visited = Vec::new();
    stringify_value(vm, val, 0, &mut visited, &mut out)?;
    vm.heap.alloc_string(out)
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
    vm: &Vm,
    val: JsValue,
    depth: usize,
    visited: &mut Vec<Handle>,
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
            out.push_str(&format!("{f}"));
        } else {
            out.push_str("null");
        }
    } else if let Some(h) = val.as_handle() {
        match vm.heap.get(h) {
            Some(HeapObject::String(s)) => stringify_string(s, out),
            Some(HeapObject::Array(elems)) => {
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
                out.push('[');
                for (i, e) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    stringify_value(vm, *e, depth + 1, visited, out)?;
                }
                out.push(']');
                visited.pop();
            }
            Some(HeapObject::Object(_)) => {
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
                let keys = vm.own_keys(val);
                out.push('{');
                let mut first = true;
                for k in keys {
                    if let Some(v) = vm.heap.get_own_property(h, &k, &vm.shapes) {
                        if v.is_undefined() {
                            continue;
                        }
                        if !first {
                            out.push(',');
                        }
                        first = false;
                        stringify_string(&k, out);
                        out.push(':');
                        stringify_value(vm, v, depth + 1, visited, out)?;
                    }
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

struct JsonParser {
    chars: Vec<char>,
    pos: usize,
    depth: usize,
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
            if ch.is_whitespace() {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, vm: &mut Vm) -> EcmaResult<JsValue> {
        self.skip_ws();
        match self.peek() {
            Some('"') => {
                let s = self.parse_string()?;
                vm.heap.alloc_string(s)
            }
            Some('[') => self.parse_array(vm),
            Some('{') => self.parse_object(vm),
            Some('t') => self.expect_literal("true", JsValue::from_bool(true)),
            Some('f') => self.expect_literal("false", JsValue::from_bool(false)),
            Some('n') => self.expect_literal("null", JsValue::null()),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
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

    fn parse_string(&mut self) -> EcmaResult<String> {
        self.advance();
        let mut out = String::new();
        while let Some(ch) = self.advance() {
            if ch == '"' {
                return Ok(out);
            }
            if ch == '\\' {
                let esc = self
                    .advance()
                    .ok_or_else(|| EcmaError::SyntaxError("Unterminated JSON escape".into()))?;
                out.push(match esc {
                    '"' => '"',
                    '\\' => '\\',
                    '/' => '/',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'b' => '\u{0008}',
                    'f' => '\u{000c}',
                    other => other,
                });
            } else {
                out.push(ch);
            }
        }
        Err(EcmaError::SyntaxError("Unterminated JSON string".into()))
    }

    fn parse_number(&mut self) -> EcmaResult<JsValue> {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() || matches!(ch, '-' | '+' | '.' | 'e' | 'E') {
                self.advance();
            } else {
                break;
            }
        }
        let s: String = self.chars[start..self.pos].iter().collect();
        let n = s
            .parse::<f64>()
            .map_err(|_| EcmaError::SyntaxError(format!("Invalid JSON number: {s}")))?;
        Ok(Vm::number_to_value(n))
    }

    fn parse_array(&mut self, vm: &mut Vm) -> EcmaResult<JsValue> {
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

    fn parse_array_inner(&mut self, vm: &mut Vm) -> EcmaResult<JsValue> {
        self.advance();
        let mut elems = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.advance();
            let h = vm.heap.alloc_array(elems)?;
            return Ok(JsValue::from_handle(h));
        }
        loop {
            elems.push(self.parse_value(vm)?);
            self.skip_ws();
            match self.advance() {
                Some(',') => {}
                Some(']') => break,
                _ => return Err(EcmaError::SyntaxError("Expected ',' or ']' in JSON".into())),
            }
        }
        let h = vm.heap.alloc_array(elems)?;
        Ok(JsValue::from_handle(h))
    }

    fn parse_object(&mut self, vm: &mut Vm) -> EcmaResult<JsValue> {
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

    fn parse_object_inner(&mut self, vm: &mut Vm) -> EcmaResult<JsValue> {
        self.advance();
        let obj = vm.heap.alloc_object(vm.object_proto)?;
        self.skip_ws();
        if self.peek() == Some('}') {
            self.advance();
            return Ok(JsValue::from_handle(obj));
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
            let val = self.parse_value(vm)?;
            let _ = vm.heap.set_property(obj, &key, val, &mut vm.shapes)?;
            self.skip_ws();
            match self.advance() {
                Some(',') => {}
                Some('}') => break,
                _ => return Err(EcmaError::SyntaxError("Expected ',' or '}' in JSON".into())),
            }
        }
        Ok(JsValue::from_handle(obj))
    }
}
