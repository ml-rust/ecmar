//! `JSON.parse` (with reviver) and `JSON.stringify` (with replacer and space).

use std::fmt::Write as _;

use crate::builtins::unwrap_array_handle;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, HeapKind, JsValue};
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

fn is_callable(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
        )
    })
}

fn json_parse(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let src = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    let root_val = parse_json_str(vm, &src)?;
    if let Some(reviver) = args.get(1).copied().filter(|v| is_callable(*v)) {
        let holder = vm.heap.alloc_object(vm.object_proto)?;
        let _ = vm.heap.set_property(holder, "", root_val, &mut vm.shapes)?;
        return revive_value(vm, reviver, JsValue::from_handle(holder), "");
    }
    Ok(root_val)
}

fn revive_value(vm: &mut Vm, reviver: JsValue, holder: JsValue, name: &str) -> EcmaResult<JsValue> {
    let val = vm.get_prop_ic(holder, name, u32::MAX, 0)?;
    if let Some(h) = val.as_handle() {
        match h.kind() {
            HeapKind::Array => {
                let len = match vm.heap.get(h) {
                    Some(HeapObject::Array(a)) => a.len(),
                    _ => 0,
                };
                for i in 0..len {
                    let key = i.to_string();
                    let new_elem = revive_value(vm, reviver, val, &key)?;
                    if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h)
                        && let Some(slot) = a.get_mut(i)
                    {
                        *slot = new_elem;
                    }
                }
            }
            HeapKind::Proxy => {
                if let Some(arr_h) = unwrap_array_handle(vm, val)? {
                    let len = match vm.heap.get(arr_h) {
                        Some(HeapObject::Array(a)) => a.len(),
                        _ => 0,
                    };
                    for i in 0..len {
                        let key = i.to_string();
                        let new_elem = revive_value(vm, reviver, val, &key)?;
                        if let Some(HeapObject::Array(a)) = vm.heap.get_mut(arr_h)
                            && let Some(slot) = a.get_mut(i)
                        {
                            *slot = new_elem;
                        }
                    }
                }
            }
            HeapKind::Object => {
                let keys = vm.own_keys(val);
                for key in keys {
                    let new_elem = revive_value(vm, reviver, val, &key)?;
                    if new_elem.is_undefined() {
                        let _ = vm.heap.remove_property(h, &key, &mut vm.shapes)?;
                    } else {
                        let _ = vm.heap.set_property(h, &key, new_elem, &mut vm.shapes)?;
                    }
                }
            }
            _ => {}
        }
    }
    let key_val = vm.heap.alloc_string(name)?;
    vm.call_value(reviver, holder, &[key_val, val])
}

enum Replacer {
    None,
    Func(JsValue),
    AllowList(Vec<String>),
}

fn json_stringify(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let replacer = match args.get(1).copied() {
        Some(r) if is_callable(r) => Replacer::Func(r),
        Some(r) => match r.as_handle().and_then(|h| vm.heap.get(h)) {
            Some(HeapObject::Array(elems)) => {
                let mut list = Vec::with_capacity(elems.len());
                for e in elems {
                    let s = vm.format_value(*e);
                    if !list.contains(&s) {
                        list.push(s);
                    }
                }
                Replacer::AllowList(list)
            }
            _ => Replacer::None,
        },
        None => Replacer::None,
    };
    let indent = match args.get(2).copied() {
        Some(s) if s.is_number() => {
            let n = (vm.to_number(s).trunc() as isize).clamp(0, 10) as usize;
            " ".repeat(n)
        }
        Some(s) if s.is_string() => {
            let raw = vm.format_value(s);
            raw.chars().take(10).collect()
        }
        _ => String::new(),
    };
    let holder = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm.heap.set_property(holder, "", val, &mut vm.shapes)?;
    let effective = apply_replacer(vm, &replacer, JsValue::from_handle(holder), "", val)?;
    if effective.is_undefined()
        || effective
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        || is_callable(effective)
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
        && h.kind() == HeapKind::Object
    {
        let to_json = vm.get_proto_property(Some(h), val, "toJSON")?;
        if is_callable(to_json) {
            let k = vm.heap.alloc_string(key)?;
            val = vm.call_value(to_json, val, &[k])?;
        }
    }
    if let Replacer::Func(f) = replacer {
        let k = vm.heap.alloc_string(key)?;
        val = vm.call_value(*f, holder, &[k, val])?;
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
            out.push_str(&format!("{f}"));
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
            HeapKind::BigInt => {
                return Err(EcmaError::TypeError(
                    "Do not know how to serialize a BigInt".into(),
                ));
            }
            HeapKind::Array => {
                stringify_array(vm, val, h, depth, visited, replacer, indent, out)?;
            }
            HeapKind::Proxy => {
                if let Some(arr_h) = unwrap_array_handle(vm, val)? {
                    stringify_array(vm, val, arr_h, depth, visited, replacer, indent, out)?;
                } else {
                    out.push_str("{}");
                }
            }
            HeapKind::Object => {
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
                let keys = match replacer {
                    Replacer::AllowList(list) => list.clone(),
                    _ => vm.own_keys(val),
                };
                out.push('{');
                let child_indent = indent.repeat(depth + 1);
                let cur_indent = indent.repeat(depth);
                let mut first = true;
                for k in keys {
                    if let Some(raw_v) = vm.heap.get_own_property(h, &k, &vm.shapes) {
                        let v = apply_replacer(vm, replacer, val, &k, raw_v)?;
                        if v.is_undefined() || is_callable(v) {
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
    let elems = match vm.heap.get(h) {
        Some(HeapObject::Array(a)) => a.clone(),
        _ => Vec::new(),
    };
    visited.push(h);
    out.push('[');
    if !elems.is_empty() {
        let child_indent = indent.repeat(depth + 1);
        let cur_indent = indent.repeat(depth);
        for (i, e) in elems.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            if !indent.is_empty() {
                out.push('\n');
                out.push_str(&child_indent);
            }
            let key = i.to_string();
            let eff = apply_replacer(vm, replacer, holder, &key, *e)?;
            if eff.is_undefined() || is_callable(eff) {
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
