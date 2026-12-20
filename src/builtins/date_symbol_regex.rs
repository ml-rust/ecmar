//! `Date.now()`, `Symbol`, and `regexr`-backed `RegExp` built-ins.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use regexr::RegexBuilder;

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, JsRegExp, JsSymbol};
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

/// Monotonic unique identifier source for `Symbol(...)` allocations.
static NEXT_SYMBOL_ID: AtomicU64 = AtomicU64::new(1);

/// Maximum allowed `RegExp` pattern length in bytes.
const MAX_PATTERN_BYTES: usize = 16 * 1024;

/// Maximum allowed `RegExp` input haystack length in bytes.
const MAX_INPUT_BYTES: usize = 1024 * 1024;

/// Maximum expanded HIR node count passed to `regexr::RegexBuilder::size_limit`.
const REGEX_SIZE_LIMIT: u32 = 65_536;

/// Maximum group/class nesting depth passed to `regexr::RegexBuilder::nest_limit`.
const REGEX_NEST_LIMIT: u32 = 128;

/// Maximum backtracking steps allowed for backreference patterns.
const REGEX_BACKTRACK_LIMIT: u64 = 50_000;

/// Installs the global `Date` object with `Date.now()`.
pub(crate) fn install_date(vm: &mut Vm) -> EcmaResult<()> {
    let date_obj = vm.heap.alloc_object(vm.object_proto)?;
    let now_fn = vm.alloc_builtin(date_now)?;
    let _ = vm
        .heap
        .set_property(date_obj, "now", now_fn, &mut vm.shapes)?;
    vm.globals
        .insert("Date".into(), JsValue::from_handle(date_obj));
    Ok(())
}

fn date_now(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    Ok(JsValue::from_f64(ms))
}

/// Installs the global `Symbol` function and prototype methods.
pub(crate) fn install_symbol(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let to_string_fn = vm.alloc_builtin(symbol_to_string)?;
    let _ = vm
        .heap
        .set_property(proto, "toString", to_string_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(symbol_ctor)?;
    vm.globals.insert("Symbol".into(), ctor);
    Ok(())
}

fn symbol_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let description = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| vm.format_value(v));
    let id = NEXT_SYMBOL_ID.fetch_add(1, Ordering::Relaxed);
    let h = vm
        .heap
        .alloc(HeapObject::Symbol(JsSymbol { id, description }))?;
    Ok(JsValue::from_handle(h))
}

fn symbol_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Symbol receiver".into()));
    };
    let text = match vm.heap.get(h) {
        Some(HeapObject::Symbol(sym)) => match &sym.description {
            Some(desc) => format!("Symbol({desc})"),
            None => "Symbol()".into(),
        },
        _ => return Err(EcmaError::TypeError("Expected Symbol receiver".into())),
    };
    vm.heap.alloc_string(text)
}

/// Installs the global `RegExp` constructor and prototype methods.
pub(crate) fn install_regexp(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let test_fn = vm.alloc_builtin(regexp_test)?;
    let exec_fn = vm.alloc_builtin(regexp_exec)?;
    let _ = vm
        .heap
        .set_property(proto, "test", test_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "exec", exec_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(regexp_ctor)?;
    vm.globals.insert("RegExp".into(), ctor);
    Ok(())
}

fn regexp_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = args
        .first()
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| vm.format_value(v))
        .unwrap_or_default();
    if source.len() > MAX_PATTERN_BYTES {
        return Err(EcmaError::RangeError(
            "RegExp pattern exceeds maximum allowed length".into(),
        ));
    }

    let raw_flags = args
        .get(1)
        .copied()
        .filter(|v| !v.is_undefined())
        .map(|v| vm.format_value(v))
        .unwrap_or_default();
    let (ignore_case, multiline, dot_all, global) = parse_flags(&raw_flags)?;
    let flags = format_flags(global, ignore_case, multiline, dot_all);
    let effective = build_effective_pattern(&source, ignore_case, multiline, dot_all);

    let compiled = RegexBuilder::new(&effective)
        .size_limit(REGEX_SIZE_LIMIT)
        .nest_limit(REGEX_NEST_LIMIT)
        .backtrack_limit(REGEX_BACKTRACK_LIMIT)
        .build()
        .map_err(|err| EcmaError::SyntaxError(format!("Invalid RegExp: {err}")))?;

    let h = vm.heap.alloc(HeapObject::RegExp(JsRegExp {
        source,
        flags,
        ignore_case,
        multiline,
        dot_all,
        global,
        last_index: 0,
        regex: Arc::new(compiled),
    }))?;
    Ok(JsValue::from_handle(h))
}

fn parse_flags(raw: &str) -> EcmaResult<(bool, bool, bool, bool)> {
    let mut ignore_case = false;
    let mut multiline = false;
    let mut dot_all = false;
    let mut global = false;
    for ch in raw.chars() {
        match ch {
            'i' if !ignore_case => ignore_case = true,
            'm' if !multiline => multiline = true,
            's' if !dot_all => dot_all = true,
            'g' if !global => global = true,
            other => {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid or duplicate RegExp flag '{other}'"
                )));
            }
        }
    }
    Ok((ignore_case, multiline, dot_all, global))
}

fn format_flags(global: bool, ignore_case: bool, multiline: bool, dot_all: bool) -> String {
    let mut out = String::with_capacity(4);
    if global {
        out.push('g');
    }
    if ignore_case {
        out.push('i');
    }
    if multiline {
        out.push('m');
    }
    if dot_all {
        out.push('s');
    }
    out
}

fn build_effective_pattern(
    source: &str,
    ignore_case: bool,
    multiline: bool,
    dot_all: bool,
) -> String {
    if !ignore_case && !multiline && !dot_all {
        return source.to_owned();
    }
    let mut prefix = String::from("(?");
    if ignore_case {
        prefix.push('i');
    }
    if multiline {
        prefix.push('m');
    }
    if dot_all {
        prefix.push('s');
    }
    prefix.push(')');
    prefix.push_str(source);
    prefix
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn regexp_test(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected RegExp receiver".into()));
    };
    let (regex, global, last_index) = match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => (Arc::clone(&re.regex), re.global, re.last_index),
        _ => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let input = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    if input.len() > MAX_INPUT_BYTES {
        return Err(EcmaError::RangeError(
            "RegExp input exceeds maximum allowed length".into(),
        ));
    }

    if !global {
        let matched = regex
            .try_is_match(&input)
            .map_err(|_| EcmaError::RangeError("RegExp backtracking limit exceeded".into()))?;
        return Ok(JsValue::from_bool(matched));
    }

    if last_index > input.len() {
        set_last_index(vm, h, 0);
        return Ok(JsValue::from_bool(false));
    }
    let start = ceil_char_boundary(&input, last_index);
    let slice = &input[start..];
    match regex.try_find(slice) {
        Ok(Some(m)) => {
            let abs_start = start + m.start();
            let abs_end = start + m.end();
            let next = if abs_start == abs_end {
                if abs_end == input.len() {
                    input.len().saturating_add(1)
                } else {
                    ceil_char_boundary(&input, abs_end.saturating_add(1))
                }
            } else {
                abs_end
            };
            set_last_index(vm, h, next);
            Ok(JsValue::from_bool(true))
        }
        Ok(None) => {
            set_last_index(vm, h, 0);
            Ok(JsValue::from_bool(false))
        }
        Err(_) => {
            set_last_index(vm, h, 0);
            Err(EcmaError::RangeError(
                "RegExp backtracking limit exceeded".into(),
            ))
        }
    }
}

fn regexp_exec(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected RegExp receiver".into()));
    };
    let (regex, global, last_index) = match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => (Arc::clone(&re.regex), re.global, re.last_index),
        _ => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let input = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    if input.len() > MAX_INPUT_BYTES {
        return Err(EcmaError::RangeError(
            "RegExp input exceeds maximum allowed length".into(),
        ));
    }

    let start = if global {
        if last_index > input.len() {
            set_last_index(vm, h, 0);
            return Ok(JsValue::null());
        }
        ceil_char_boundary(&input, last_index)
    } else {
        0
    };
    let slice = &input[start..];
    let caps = match regex.try_captures(slice) {
        Ok(Some(c)) => c,
        Ok(None) => {
            if global {
                set_last_index(vm, h, 0);
            }
            return Ok(JsValue::null());
        }
        Err(_) => {
            if global {
                set_last_index(vm, h, 0);
            }
            return Err(EcmaError::RangeError(
                "RegExp backtracking limit exceeded".into(),
            ));
        }
    };

    if global && let Some(m0) = caps.get(0) {
        let abs_start = start + m0.start();
        let abs_end = start + m0.end();
        let next = if abs_start == abs_end {
            if abs_end == input.len() {
                input.len().saturating_add(1)
            } else {
                ceil_char_boundary(&input, abs_end.saturating_add(1))
            }
        } else {
            abs_end
        };
        set_last_index(vm, h, next);
    }

    let mut items = Vec::with_capacity(caps.len());
    for i in 0..caps.len() {
        let val = match caps.get(i) {
            Some(m) => vm.heap.alloc_string(m.as_str())?,
            None => JsValue::undefined(),
        };
        items.push(val);
    }
    let arr = vm.heap.alloc_array(items)?;
    Ok(JsValue::from_handle(arr))
}

fn set_last_index(vm: &mut Vm, handle: Handle, next: usize) {
    if let Some(HeapObject::RegExp(re)) = vm.heap.get_mut(handle) {
        re.last_index = next;
    }
}
