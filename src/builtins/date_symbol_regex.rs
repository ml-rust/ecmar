//! `Symbol` and `regexr`-backed `RegExp` built-ins.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Maximum number of compiled `RegExp` entries retained in [`Vm::regex_cache`].
const REGEX_CACHE_LIMIT: usize = 512;

/// Installs the global `Symbol` function, well-known symbols, registry, and prototype methods.
pub(crate) fn install_symbol(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let to_string_fn = vm.alloc_builtin(symbol_to_string)?;
    let _ = vm
        .heap
        .set_property(proto, "toString", to_string_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(symbol_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let well_known: [(&str, &str); 9] = [
            ("iterator", "Symbol.iterator"),
            ("asyncIterator", "Symbol.asyncIterator"),
            ("toStringTag", "Symbol.toStringTag"),
            ("toPrimitive", "Symbol.toPrimitive"),
            ("species", "Symbol.species"),
            ("hasInstance", "Symbol.hasInstance"),
            ("replace", "Symbol.replace"),
            ("dispose", "Symbol.dispose"),
            ("asyncDispose", "Symbol.asyncDispose"),
        ];
        for (prop, desc) in well_known {
            let id = NEXT_SYMBOL_ID.fetch_add(1, Ordering::Relaxed);
            let h = vm.heap.alloc(HeapObject::Symbol(JsSymbol {
                id,
                description: Some(desc.into()),
            }))?;
            let val = JsValue::from_handle(h);
            if prop == "replace" {
                vm.symbol_replace_key = Some(vm.to_property_key(val).into_owned());
            }
            vm.set_native_prop(nid, prop, val)?;
        }
        let for_fn = vm.alloc_builtin(symbol_for)?;
        let key_for_fn = vm.alloc_builtin(symbol_key_for)?;
        vm.set_native_prop(nid, "for", for_fn)?;
        vm.set_native_prop(nid, "keyFor", key_for_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.globals.insert("Symbol".into(), ctor);
    Ok(())
}

fn symbol_for(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let key = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    if let Some(&existing) = vm.symbol_registry.get(&key) {
        return Ok(JsValue::from_handle(existing));
    }
    let id = NEXT_SYMBOL_ID.fetch_add(1, Ordering::Relaxed);
    let h = vm.heap.alloc(HeapObject::Symbol(JsSymbol {
        id,
        description: Some(key.clone()),
    }))?;
    vm.symbol_registry.insert(key.clone(), h);
    vm.symbol_reverse_registry.insert(id, key);
    Ok(JsValue::from_handle(h))
}

fn symbol_key_for(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(h) = val.as_handle() else {
        return Err(EcmaError::TypeError(
            "Symbol.keyFor requires a Symbol".into(),
        ));
    };
    let Some(HeapObject::Symbol(sym)) = vm.heap.get(h) else {
        return Err(EcmaError::TypeError(
            "Symbol.keyFor requires a Symbol".into(),
        ));
    };
    match vm.symbol_reverse_registry.get(&sym.id) {
        Some(k) => vm.heap.alloc_string(k.clone()),
        None => Ok(JsValue::undefined()),
    }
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
    vm.tag_builtin(test_fn, crate::ic::BuiltinId::RegExpTest);
    vm.tag_builtin(exec_fn, crate::ic::BuiltinId::RegExpExec);
    let _ = vm
        .heap
        .set_property(proto, "test", test_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "exec", exec_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(regexp_ctor)?;
    let ctor_nid = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    });
    if let Some(nid) = ctor_nid {
        let esc_fn = vm.alloc_builtin(regexp_escape)?;
        vm.set_native_prop(nid, "escape", esc_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    if let Some(ctor_h) = ctor.as_handle() {
        let attrs = crate::property::PropertyAttributes::new(false, false, true);
        type StaticGetter = fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>;
        let getters: [(&str, StaticGetter); 19] = [
            ("lastMatch", regexp_static_last_match),
            ("$&", regexp_static_last_match),
            ("leftContext", regexp_static_left_context),
            ("$`", regexp_static_left_context),
            ("rightContext", regexp_static_right_context),
            ("$'", regexp_static_right_context),
            ("input", regexp_static_input),
            ("$_", regexp_static_input),
            ("lastParen", regexp_static_last_paren),
            ("$+", regexp_static_last_paren),
            ("$1", regexp_static_group::<1>),
            ("$2", regexp_static_group::<2>),
            ("$3", regexp_static_group::<3>),
            ("$4", regexp_static_group::<4>),
            ("$5", regexp_static_group::<5>),
            ("$6", regexp_static_group::<6>),
            ("$7", regexp_static_group::<7>),
            ("$8", regexp_static_group::<8>),
            ("$9", regexp_static_group::<9>),
        ];
        for (name, getter_fn) in getters {
            let getter = vm.alloc_builtin(getter_fn)?;
            vm.define_accessor(ctor_h, name, Some(getter), None, attrs)?;
        }
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.globals.insert("RegExp".into(), ctor);
    Ok(())
}

/// Allocates a compiled `RegExp` object from pattern source and raw flags.
pub(crate) fn alloc_regexp(vm: &mut Vm, source: &str, raw_flags: &str) -> EcmaResult<JsValue> {
    if source.len() > MAX_PATTERN_BYTES {
        return Err(EcmaError::RangeError(
            "RegExp pattern exceeds maximum allowed length".into(),
        ));
    }
    let (ignore_case, multiline, dot_all, global, sticky) = parse_flags(raw_flags)?;
    let flags = format_flags(global, ignore_case, multiline, dot_all, sticky);
    let cache_key = (source.to_owned(), flags.clone());
    let regex = if let Some(cached) = vm.regex_cache.get(&cache_key) {
        Arc::clone(cached)
    } else {
        let effective = build_effective_pattern(source, ignore_case, multiline, dot_all);
        let compiled = RegexBuilder::new(&effective)
            .size_limit(REGEX_SIZE_LIMIT)
            .nest_limit(REGEX_NEST_LIMIT)
            .backtrack_limit(REGEX_BACKTRACK_LIMIT)
            .jit(true)
            .build()
            .or_else(|err| {
                let msg = err.to_string();
                if msg.contains("JIT") || msg.contains("jit") || msg.contains("unsupported") {
                    RegexBuilder::new(&effective)
                        .size_limit(REGEX_SIZE_LIMIT)
                        .nest_limit(REGEX_NEST_LIMIT)
                        .backtrack_limit(REGEX_BACKTRACK_LIMIT)
                        .build()
                } else {
                    Err(err)
                }
            })
            .map_err(|err| EcmaError::SyntaxError(format!("Invalid RegExp: {err}")))?;
        let arc = Arc::new(compiled);
        if vm.regex_cache.len() < REGEX_CACHE_LIMIT {
            vm.regex_cache.insert(cache_key.clone(), Arc::clone(&arc));
        }
        arc
    };

    let h = vm.heap.alloc(HeapObject::RegExp(Box::new(JsRegExp {
        source: cache_key.0,
        flags,
        ignore_case,
        multiline,
        dot_all,
        global,
        sticky,
        last_index: 0,
        regex,
    })))?;
    Ok(JsValue::from_handle(h))
}

/// Extracts `(regex, global, last_index, handle)` when `val` is a `RegExp`.
pub(crate) fn extract_regexp(
    vm: &Vm,
    val: JsValue,
) -> Option<(Arc<regexr::Regex>, bool, usize, Handle)> {
    let h = val.as_handle()?;
    match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => Some((Arc::clone(&re.regex), re.global, re.last_index, h)),
        _ => None,
    }
}

/// Updates `lastIndex` on a `RegExp` heap handle.
pub(crate) fn set_regexp_last_index(vm: &mut Vm, handle: Handle, next: usize) {
    set_last_index(vm, handle, next);
}

fn regexp_escape(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(arg) = args.first().copied() else {
        return Err(EcmaError::TypeError(
            "RegExp.escape requires a string argument".into(),
        ));
    };
    let Some(input) = vm.heap.as_str(arg) else {
        return Err(EcmaError::TypeError(
            "RegExp.escape requires a string argument".into(),
        ));
    };
    let mut out = String::with_capacity(input.len() + 8);
    for (idx, ch) in input.chars().enumerate() {
        if idx == 0 && ch.is_ascii_alphanumeric() {
            out.push_str(&format!("\\x{:02x}", ch as u32));
            continue;
        }
        match ch {
            '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
            | '/' => {
                out.push('\\');
                out.push(ch);
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{000b}' => out.push_str("\\v"),
            '\u{000c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            ',' | '-' | '=' | '<' | '>' | '#' | '&' | '!' | '%' | ':' | ';' | '@' | '~' | '\''
            | '"' | '`' | ' ' => {
                out.push_str(&format!("\\x{:02x}", ch as u32));
            }
            other => out.push(other),
        }
    }
    vm.heap.alloc_string(out)
}

fn regexp_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = match args.first().copied().filter(|v| !v.is_undefined()) {
        Some(v) => vm.to_js_string(v)?,
        None => String::new(),
    };
    let raw_flags = match args.get(1).copied().filter(|v| !v.is_undefined()) {
        Some(v) => vm.to_js_string(v)?,
        None => String::new(),
    };
    alloc_regexp(vm, &source, &raw_flags)
}

fn parse_flags(raw: &str) -> EcmaResult<(bool, bool, bool, bool, bool)> {
    let mut ignore_case = false;
    let mut multiline = false;
    let mut dot_all = false;
    let mut global = false;
    let mut unicode = false;
    let mut sticky = false;
    let mut indices = false;
    let mut unicode_sets = false;
    for ch in raw.chars() {
        match ch {
            'i' if !ignore_case => ignore_case = true,
            'm' if !multiline => multiline = true,
            's' if !dot_all => dot_all = true,
            'g' if !global => global = true,
            'u' if !unicode => unicode = true,
            'y' if !sticky => sticky = true,
            'd' if !indices => indices = true,
            'v' if !unicode_sets => unicode_sets = true,
            other => {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid or duplicate RegExp flag '{other}'"
                )));
            }
        }
    }
    Ok((ignore_case, multiline, dot_all, global, sticky))
}

fn format_flags(
    global: bool,
    ignore_case: bool,
    multiline: bool,
    dot_all: bool,
    sticky: bool,
) -> String {
    let mut out = String::with_capacity(5);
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
    if sticky {
        out.push('y');
    }
    out
}

fn is_valid_quantifier_brace(chars: &[char], start: usize) -> bool {
    let mut j = start + 1;
    let digits_start = j;
    while j < chars.len() && chars[j].is_ascii_digit() {
        j += 1;
    }
    if j == digits_start || j >= chars.len() {
        return false;
    }
    if chars[j] == '}' {
        return true;
    }
    if chars[j] == ',' {
        j += 1;
        while j < chars.len() && chars[j].is_ascii_digit() {
            j += 1;
        }
        return j < chars.len() && chars[j] == '}';
    }
    false
}

fn try_surrogate_u_escape(chars: &[char], i: usize) -> bool {
    if i + 5 >= chars.len() || chars[i] != '\\' || chars[i + 1] != 'u' {
        return false;
    }
    let mut val = 0u32;
    for &c in &chars[i + 2..i + 6] {
        let Some(d) = c.to_digit(16) else {
            return false;
        };
        val = (val << 4) | d;
    }
    (0xD800..=0xDFFF).contains(&val)
}

fn try_octal_class_escape(chars: &[char], i: usize) -> Option<(u8, usize)> {
    if i + 1 >= chars.len() || chars[i] != '\\' || !('0'..='7').contains(&chars[i + 1]) {
        return None;
    }
    let mut val = (chars[i + 1] as u32) - ('0' as u32);
    let mut len = 2usize;
    if i + 2 < chars.len() && ('0'..='7').contains(&chars[i + 2]) {
        let next = val * 8 + ((chars[i + 2] as u32) - ('0' as u32));
        if next <= 255 {
            val = next;
            len = 3;
            if i + 3 < chars.len() && ('0'..='7').contains(&chars[i + 3]) {
                let next3 = val * 8 + ((chars[i + 3] as u32) - ('0' as u32));
                if next3 <= 255 {
                    val = next3;
                    len = 4;
                }
            }
        }
    }
    Some((val as u8, len))
}

fn try_unicode_prop_alias(
    chars: &[char],
    i: usize,
    in_class: bool,
) -> Option<(&'static str, usize)> {
    if i + 3 >= chars.len()
        || chars[i] != '\\'
        || !matches!(chars[i + 1], 'p' | 'P')
        || chars[i + 2] != '{'
    {
        return None;
    }
    let negated = chars[i + 1] == 'P';
    let mut j = i + 3;
    while j < chars.len() && chars[j] != '}' {
        j += 1;
    }
    if j >= chars.len() {
        return None;
    }
    let name: String = chars[i + 3..j].iter().collect();
    let len = j - i + 1;
    let mapped = match (name.as_str(), negated, in_class) {
        ("Combining_Mark" | "Mark", false, _) => "\\p{M}",
        ("Combining_Mark" | "Mark", true, _) => "\\P{M}",
        ("Letter", false, _) => "\\p{L}",
        ("Letter", true, _) => "\\P{L}",
        ("Number", false, _) => "\\p{N}",
        ("Number", true, _) => "\\P{N}",
        ("Punctuation", false, _) => "\\p{P}",
        ("Punctuation", true, _) => "\\P{P}",
        ("Symbol", false, _) => "\\p{S}",
        ("Symbol", true, _) => "\\P{S}",
        ("Separator", false, _) => "\\p{Z}",
        ("Separator", true, _) => "\\P{Z}",
        ("Other", false, _) => "\\p{C}",
        ("Other", true, _) => "\\P{C}",
        ("White_Space", false, _) => "\\s",
        ("White_Space", true, _) => "\\S",
        ("Emoji_Modifier", false, true) => "\\u{1F3FB}-\\u{1F3FF}",
        ("Emoji_Modifier", false, false) => "[\\u{1F3FB}-\\u{1F3FF}]",
        ("Emoji_Modifier", true, false) => "[^\\u{1F3FB}-\\u{1F3FF}]",
        ("Extended_Pictographic", false, true) => "\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1FAFF}",
        ("Extended_Pictographic", false, false) => "[\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1FAFF}]",
        ("Extended_Pictographic", true, false) => "[^\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1FAFF}]",
        ("ASCII", false, true) => "\\x00-\\x7F",
        ("ASCII", false, false) => "[\\x00-\\x7F]",
        ("Hex_Digit", false, true) => "0-9A-Fa-f",
        ("Hex_Digit", false, false) => "[0-9A-Fa-f]",
        _ => return None,
    };
    Some((mapped, len))
}

fn translate_js_pattern(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len() + 8);
    let mut i = 0;
    let mut in_class = false;
    let mut at_class_start = false;
    let mut after_shorthand = false;
    while i < chars.len() {
        let ch = chars[i];
        if in_class {
            match ch {
                '\\' if try_unicode_prop_alias(&chars, i, true).is_some() => {
                    if let Some((rep, len)) = try_unicode_prop_alias(&chars, i, true) {
                        out.push_str(rep);
                        i += len;
                    }
                    at_class_start = false;
                    after_shorthand = true;
                }
                '\\' if try_surrogate_u_escape(&chars, i) => {
                    out.push_str("\\u{FFFD}");
                    at_class_start = false;
                    after_shorthand = false;
                    i += 6;
                }
                '\\' if try_octal_class_escape(&chars, i).is_some() => {
                    if let Some((byte, len)) = try_octal_class_escape(&chars, i) {
                        out.push_str(&format!("\\x{byte:02x}"));
                        i += len;
                    }
                    at_class_start = false;
                    after_shorthand = false;
                }
                '\\' if i + 1 < chars.len() => {
                    let next = chars[i + 1];
                    if next == '/' {
                        out.push('/');
                        after_shorthand = false;
                    } else {
                        out.push('\\');
                        out.push(next);
                        after_shorthand = matches!(next, 'w' | 'W' | 'd' | 'D' | 's' | 'S');
                    }
                    at_class_start = false;
                    i += 2;
                }
                '-' => {
                    let at_end = i + 1 < chars.len() && chars[i + 1] == ']';
                    if at_class_start || after_shorthand || at_end {
                        out.push_str("\\-");
                    } else {
                        out.push('-');
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    i += 1;
                }
                '[' => {
                    // JS character classes do not nest; unescaped `[` is literal.
                    out.push_str("\\[");
                    at_class_start = false;
                    after_shorthand = false;
                    i += 1;
                }
                ']' => {
                    in_class = false;
                    at_class_start = false;
                    after_shorthand = false;
                    out.push(']');
                    i += 1;
                }
                _ => {
                    out.push(ch);
                    at_class_start = false;
                    after_shorthand = false;
                    i += 1;
                }
            }
        } else {
            match ch {
                '\\' if try_unicode_prop_alias(&chars, i, false).is_some() => {
                    if let Some((rep, len)) = try_unicode_prop_alias(&chars, i, false) {
                        out.push_str(rep);
                        i += len;
                    }
                }
                '\\' if try_surrogate_u_escape(&chars, i) => {
                    out.push_str("\\u{FFFD}");
                    i += 6;
                }
                '\\' if i + 1 < chars.len() => {
                    let next = chars[i + 1];
                    if next == '/' {
                        out.push('/');
                        i += 2;
                    } else if matches!(next, 'p' | 'P' | 'u')
                        && i + 2 < chars.len()
                        && chars[i + 2] == '{'
                    {
                        let mut j = i + 3;
                        while j < chars.len() && chars[j] != '}' {
                            j += 1;
                        }
                        if j < chars.len() {
                            for &c in &chars[i..=j] {
                                out.push(c);
                            }
                            i = j + 1;
                        } else {
                            out.push('\\');
                            out.push(next);
                            i += 2;
                        }
                    } else {
                        out.push('\\');
                        out.push(next);
                        i += 2;
                    }
                }
                '{' if !is_valid_quantifier_brace(&chars, i) => {
                    out.push_str("\\{");
                    i += 1;
                }
                '[' => {
                    if i + 1 < chars.len() && chars[i + 1] == ']' {
                        out.push_str("(?:[^\u{0000}-\u{10ffff}])");
                        i += 2;
                    } else if i + 2 < chars.len() && chars[i + 1] == '^' && chars[i + 2] == ']' {
                        out.push_str("[\\s\\S]");
                        i += 3;
                    } else if i + 1 < chars.len() && chars[i + 1] == '^' {
                        in_class = true;
                        at_class_start = true;
                        after_shorthand = false;
                        out.push_str("[^");
                        i += 2;
                    } else {
                        in_class = true;
                        at_class_start = true;
                        after_shorthand = false;
                        out.push('[');
                        i += 1;
                    }
                }
                _ => {
                    out.push(ch);
                    i += 1;
                }
            }
        }
    }
    out
}

fn build_effective_pattern(
    source: &str,
    ignore_case: bool,
    multiline: bool,
    dot_all: bool,
) -> String {
    let translated = translate_js_pattern(source);
    if !ignore_case && !multiline && !dot_all {
        return translated;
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
    prefix.push_str(&translated);
    prefix
}

pub(crate) fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

type CaptureSpan = (usize, usize);
type CaptureGroupsResult = ([Option<CaptureSpan>; 10], Option<CaptureSpan>);

fn capture_groups(caps: &regexr::Captures<'_>, match_offset: usize) -> CaptureGroupsResult {
    let mut groups = [None; 10];
    for (slot, idx) in groups.iter_mut().zip(1..caps.len()) {
        *slot = caps
            .get(idx)
            .map(|m| (match_offset + m.start(), match_offset + m.end()));
    }
    let last_paren = if caps.len() > 1 {
        caps.get(caps.len() - 1)
            .map(|m| (match_offset + m.start(), match_offset + m.end()))
    } else {
        None
    };
    (groups, last_paren)
}

pub(crate) fn regexp_test(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected RegExp receiver".into()));
    };
    let (regex, global, sticky, last_index) = match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => {
            (Arc::clone(&re.regex), re.global, re.sticky, re.last_index)
        }
        _ => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let arg0 = args.first().copied().unwrap_or_else(JsValue::undefined);
    let str_handle = arg0
        .as_handle()
        .filter(|ah| ah.kind() == crate::value::HeapKind::String);
    let is_str_handle = str_handle.is_some();
    let owned_input = if is_str_handle {
        None
    } else {
        Some(vm.to_js_string(arg0)?)
    };

    enum TestOutcome {
        TooLong,
        BacktrackLimit,
        NoMatch {
            reset_last_index: bool,
            cache_update: Option<(usize, bool)>,
        },
        Match {
            start_byte: usize,
            next_last_index: Option<usize>,
            cache_update: Option<(usize, bool)>,
        },
    }

    let stateful = global || sticky;
    let cached_test = if !stateful || !sticky {
        str_handle.and_then(|ih| {
            let (sb, matched, spans) = vm.lookup_regex_exec_cache_entry(&regex, ih)?;
            Some((
                sb,
                matched,
                spans.and_then(|s| s.first().copied().flatten()),
            ))
        })
    } else {
        None
    };
    let outcome = {
        let input_str = if owned_input.is_some() {
            None
        } else {
            str_handle.and_then(|ah| vm.heap.flatten_string(ah))
        };
        let input: &str = owned_input.as_deref().or(input_str).unwrap_or("");
        let is_ascii = input.is_ascii();
        let input_u16_len = if is_ascii {
            input.len()
        } else {
            input.encode_utf16().count()
        };
        if input.len() > MAX_INPUT_BYTES {
            TestOutcome::TooLong
        } else if !stateful {
            let cache_hit = cached_test
                .and_then(|(sb, matched, _)| (sb == 0).then_some(matched))
                .or_else(|| {
                    crate::vm::lookup_regexp_results_cache_slice(
                        &vm.regexp_results_cache,
                        &regex,
                        input,
                        0,
                    )
                    .map(|(matched, _)| matched)
                });
            match cache_hit {
                Some(true) => TestOutcome::Match {
                    start_byte: 0,
                    next_last_index: None,
                    cache_update: None,
                },
                Some(false) => TestOutcome::NoMatch {
                    reset_last_index: false,
                    cache_update: None,
                },
                None => match regex.try_is_match(input) {
                    Ok(true) => TestOutcome::Match {
                        start_byte: 0,
                        next_last_index: None,
                        cache_update: str_handle.map(|_| (0, true)),
                    },
                    Ok(false) => TestOutcome::NoMatch {
                        reset_last_index: false,
                        cache_update: str_handle.map(|_| (0, false)),
                    },
                    Err(_) => TestOutcome::BacktrackLimit,
                },
            }
        } else if last_index > input_u16_len {
            TestOutcome::NoMatch {
                reset_last_index: true,
                cache_update: None,
            }
        } else {
            let start = if is_ascii {
                ceil_char_boundary(input, last_index)
            } else {
                crate::builtins::string::utf16_offset_to_byte_ceil(input, last_index)
            };
            let cache_hit = if !sticky {
                cached_test.and_then(|(sb, matched, first_span)| {
                    if sb != start {
                        None
                    } else if !matched {
                        Some(None)
                    } else {
                        first_span.map(Some)
                    }
                })
            } else {
                None
            };
            let advance = |abs_start: usize, abs_end: usize| {
                let next_byte = if abs_start == abs_end && global {
                    if abs_end == input.len() {
                        input.len().saturating_add(1)
                    } else {
                        ceil_char_boundary(input, abs_end.saturating_add(1))
                    }
                } else {
                    abs_end
                };
                if is_ascii {
                    next_byte
                } else if next_byte > input.len() {
                    input_u16_len.saturating_add(1)
                } else {
                    crate::builtins::string::byte_to_utf16_offset(input, false, next_byte)
                }
            };
            match cache_hit {
                Some(Some((abs_start, abs_end))) => TestOutcome::Match {
                    start_byte: start,
                    next_last_index: Some(advance(abs_start, abs_end)),
                    cache_update: None,
                },
                Some(None) => TestOutcome::NoMatch {
                    reset_last_index: true,
                    cache_update: None,
                },
                None => {
                    let slice = &input[start..];
                    match regex.try_find(slice) {
                        Ok(Some(m)) if !sticky || m.start() == 0 => {
                            let abs_start = start + m.start();
                            let abs_end = start + m.end();
                            TestOutcome::Match {
                                start_byte: start,
                                next_last_index: Some(advance(abs_start, abs_end)),
                                cache_update: if !sticky {
                                    str_handle.map(|_| (start, true))
                                } else {
                                    None
                                },
                            }
                        }
                        Ok(_) => TestOutcome::NoMatch {
                            reset_last_index: true,
                            cache_update: if !sticky {
                                str_handle.map(|_| (start, false))
                            } else {
                                None
                            },
                        },
                        Err(_) => TestOutcome::BacktrackLimit,
                    }
                }
            }
        }
    };

    match outcome {
        TestOutcome::TooLong => Err(EcmaError::RangeError(
            "RegExp input exceeds maximum allowed length".into(),
        )),
        TestOutcome::BacktrackLimit => {
            if stateful {
                set_last_index(vm, h, 0);
            }
            Err(EcmaError::RangeError(
                "RegExp backtracking limit exceeded".into(),
            ))
        }
        TestOutcome::NoMatch {
            reset_last_index,
            cache_update,
        } => {
            if let Some((start_byte, matched)) = cache_update
                && let Some(ih) = str_handle
            {
                if let Some(s) = vm
                    .heap
                    .flatten_string(ih)
                    .filter(|s| s.len() <= 128)
                    .map(str::to_owned)
                {
                    vm.store_regexp_results_cache(&regex, &s, start_byte, matched, None);
                }
                vm.store_regex_exec_cache(regex, ih, start_byte, matched, None);
            }
            if reset_last_index {
                set_last_index(vm, h, 0);
            }
            Ok(JsValue::from_bool(false))
        }
        TestOutcome::Match {
            start_byte,
            next_last_index,
            cache_update,
        } => {
            if let Some((cache_start, matched)) = cache_update
                && let Some(ih) = str_handle
            {
                if let Some(s) = vm
                    .heap
                    .flatten_string(ih)
                    .filter(|s| s.len() <= 128)
                    .map(str::to_owned)
                {
                    vm.store_regexp_results_cache(&regex, &s, cache_start, matched, None);
                }
                vm.store_regex_exec_cache(Arc::clone(&regex), ih, cache_start, matched, None);
            }
            let input_val = if is_str_handle {
                arg0
            } else {
                vm.heap.alloc_string(owned_input.as_deref().unwrap_or(""))?
            };
            if let Some(ih) = input_val.as_handle() {
                vm.record_regexp_match_lazy(ih, regex, start_byte);
            }
            if let Some(next) = next_last_index {
                set_last_index(vm, h, next);
            }
            Ok(JsValue::from_bool(true))
        }
    }
}

pub(crate) fn regexp_exec(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected RegExp receiver".into()));
    };
    let (regex, global, sticky, last_index) = match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => {
            (Arc::clone(&re.regex), re.global, re.sticky, re.last_index)
        }
        _ => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let arg0 = args.first().copied().unwrap_or_else(JsValue::undefined);
    let str_handle = arg0
        .as_handle()
        .filter(|ah| ah.kind() == crate::value::HeapKind::String);
    let is_str_handle = str_handle.is_some();
    let owned_input = if is_str_handle {
        None
    } else {
        Some(vm.to_js_string(arg0)?)
    };

    type ExecStatics = (
        usize,
        usize,
        [Option<(usize, usize)>; 10],
        Option<(usize, usize)>,
    );
    type ExecCacheUpdate = (usize, bool, Option<Vec<Option<(usize, usize)>>>);
    #[allow(clippy::large_enum_variant)]
    enum ExecSpans {
        Inline([Option<(usize, usize)>; 16], usize),
        Heap(Vec<Option<(usize, usize)>>),
    }

    impl ExecSpans {
        fn from_slice(s: &[Option<(usize, usize)>]) -> Self {
            let n = s.len();
            if n <= 16 {
                let mut arr = [None; 16];
                arr[..n].copy_from_slice(s);
                Self::Inline(arr, n)
            } else {
                Self::Heap(s.to_vec())
            }
        }

        fn len(&self) -> usize {
            match self {
                Self::Inline(_, n) => *n,
                Self::Heap(v) => v.len(),
            }
        }

        fn as_slice(&self) -> &[Option<(usize, usize)>] {
            match self {
                Self::Inline(arr, n) => &arr[..*n],
                Self::Heap(v) => v.as_slice(),
            }
        }
    }

    fn collect_spans(caps: &regexr::Captures<'_>, base: usize) -> ExecSpans {
        let n = caps.len();
        if n <= 16 {
            let mut arr = [None; 16];
            for (idx, slot) in arr.iter_mut().take(n).enumerate() {
                *slot = caps.get(idx).map(|m| (base + m.start(), base + m.end()));
            }
            ExecSpans::Inline(arr, n)
        } else {
            let mut v = Vec::with_capacity(n);
            for idx in 0..n {
                v.push(caps.get(idx).map(|m| (base + m.start(), base + m.end())));
            }
            ExecSpans::Heap(v)
        }
    }

    fn capture_groups_from_spans(spans: &[Option<CaptureSpan>]) -> CaptureGroupsResult {
        let mut groups = [None; 10];
        for (slot, span) in groups.iter_mut().zip(spans.iter().skip(1)) {
            *slot = *span;
        }
        let last_paren = if spans.len() > 1 {
            spans[spans.len() - 1]
        } else {
            None
        };
        (groups, last_paren)
    }

    #[allow(clippy::large_enum_variant)]
    enum ExecOutcome {
        TooLong,
        BacktrackLimit,
        NoMatch {
            cache_update: Option<ExecCacheUpdate>,
        },
        Match {
            match_index_u16: usize,
            input_byte_len: usize,
            statics: Option<ExecStatics>,
            spans: ExecSpans,
            next_last_index: Option<usize>,
            cache_update: Option<ExecCacheUpdate>,
        },
    }

    let stateful = global || sticky;
    let outcome = {
        let input_str = if owned_input.is_some() {
            None
        } else {
            str_handle.and_then(|ah| vm.heap.flatten_string(ah))
        };
        let input: &str = owned_input.as_deref().or(input_str).unwrap_or("");
        let input_byte_len = input.len();
        let is_ascii = input.is_ascii();
        let input_u16_len = if is_ascii {
            input_byte_len
        } else {
            input.encode_utf16().count()
        };
        if input_byte_len > MAX_INPUT_BYTES {
            ExecOutcome::TooLong
        } else if stateful && last_index > input_u16_len {
            ExecOutcome::NoMatch { cache_update: None }
        } else {
            let start = if stateful {
                if is_ascii {
                    ceil_char_boundary(input, last_index)
                } else {
                    crate::builtins::string::utf16_offset_to_byte_ceil(input, last_index)
                }
            } else {
                0
            };
            let cache_hit = str_handle
                .and_then(|ih| {
                    let c = vm.regex_exec_cache.as_ref()?;
                    if std::sync::Arc::ptr_eq(&c.regex, &regex)
                        && c.input == ih
                        && c.start_byte == start
                    {
                        if !c.matched {
                            Some(None)
                        } else {
                            c.spans.as_deref().map(|s| Some(ExecSpans::from_slice(s)))
                        }
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    let (matched, spans) = crate::vm::lookup_regexp_results_cache_slice(
                        &vm.regexp_results_cache,
                        &regex,
                        input,
                        start,
                    )?;
                    if !matched {
                        Some(None)
                    } else {
                        spans.map(|s| Some(ExecSpans::from_slice(s)))
                    }
                });
            let advance = |abs_start: usize, abs_end: usize| {
                let next_byte = if abs_start == abs_end && global {
                    if abs_end == input_byte_len {
                        input_byte_len.saturating_add(1)
                    } else {
                        ceil_char_boundary(input, abs_end.saturating_add(1))
                    }
                } else {
                    abs_end
                };
                if is_ascii {
                    next_byte
                } else if next_byte > input_byte_len {
                    input_u16_len.saturating_add(1)
                } else {
                    crate::builtins::string::byte_to_utf16_offset(input, false, next_byte)
                }
            };
            match cache_hit {
                Some(None) => ExecOutcome::NoMatch { cache_update: None },
                Some(Some(cached_spans)) => {
                    if let Some((abs_start, abs_end)) =
                        cached_spans.as_slice().first().copied().flatten()
                    {
                        if sticky && abs_start != start {
                            ExecOutcome::NoMatch { cache_update: None }
                        } else {
                            let (groups, last_paren) =
                                capture_groups_from_spans(cached_spans.as_slice());
                            let match_index_u16 = if is_ascii {
                                abs_start
                            } else {
                                crate::builtins::string::byte_to_utf16_offset(
                                    input, false, abs_start,
                                )
                            };
                            let next_last_index = if stateful {
                                Some(advance(abs_start, abs_end))
                            } else {
                                None
                            };
                            ExecOutcome::Match {
                                match_index_u16,
                                input_byte_len,
                                statics: Some((abs_start, abs_end, groups, last_paren)),
                                spans: cached_spans,
                                next_last_index,
                                cache_update: None,
                            }
                        }
                    } else {
                        let match_index_u16 = if is_ascii {
                            start
                        } else {
                            crate::builtins::string::byte_to_utf16_offset(input, false, start)
                        };
                        ExecOutcome::Match {
                            match_index_u16,
                            input_byte_len,
                            statics: None,
                            spans: cached_spans,
                            next_last_index: None,
                            cache_update: None,
                        }
                    }
                }
                None => {
                    let slice = &input[start..];
                    match regex.try_captures(slice) {
                        Ok(Some(caps)) => {
                            if let Some(m0) = caps.get(0) {
                                if sticky && m0.start() != 0 {
                                    ExecOutcome::NoMatch { cache_update: None }
                                } else {
                                    let abs_start = start + m0.start();
                                    let abs_end = start + m0.end();
                                    let (groups, last_paren) = capture_groups(&caps, start);
                                    let spans = collect_spans(&caps, start);
                                    let cache_update = if str_handle.is_some() {
                                        Some((start, true, Some(spans.as_slice().to_vec())))
                                    } else {
                                        None
                                    };
                                    let match_index_u16 = if is_ascii {
                                        abs_start
                                    } else {
                                        crate::builtins::string::byte_to_utf16_offset(
                                            input, false, abs_start,
                                        )
                                    };
                                    let next_last_index = if stateful {
                                        Some(advance(abs_start, abs_end))
                                    } else {
                                        None
                                    };
                                    ExecOutcome::Match {
                                        match_index_u16,
                                        input_byte_len,
                                        statics: Some((abs_start, abs_end, groups, last_paren)),
                                        spans,
                                        next_last_index,
                                        cache_update,
                                    }
                                }
                            } else {
                                let spans = collect_spans(&caps, start);
                                let cache_update = if str_handle.is_some() {
                                    Some((start, true, Some(spans.as_slice().to_vec())))
                                } else {
                                    None
                                };
                                let match_index_u16 = if is_ascii {
                                    start
                                } else {
                                    crate::builtins::string::byte_to_utf16_offset(
                                        input, false, start,
                                    )
                                };
                                ExecOutcome::Match {
                                    match_index_u16,
                                    input_byte_len,
                                    statics: None,
                                    spans,
                                    next_last_index: None,
                                    cache_update,
                                }
                            }
                        }
                        Ok(None) => ExecOutcome::NoMatch {
                            cache_update: str_handle.map(|_| (start, false, None)),
                        },
                        Err(_) => ExecOutcome::BacktrackLimit,
                    }
                }
            }
        }
    };

    let (match_index_u16, input_byte_len, statics, spans, next_last_index) = match outcome {
        ExecOutcome::TooLong => {
            return Err(EcmaError::RangeError(
                "RegExp input exceeds maximum allowed length".into(),
            ));
        }
        ExecOutcome::NoMatch { cache_update } => {
            if let Some((start_byte, matched, cached_spans)) = cache_update
                && let Some(ih) = str_handle
            {
                if let Some(s) = vm
                    .heap
                    .flatten_string(ih)
                    .filter(|s| s.len() <= 128)
                    .map(str::to_owned)
                {
                    vm.store_regexp_results_cache(&regex, &s, start_byte, matched, None);
                }
                vm.store_regex_exec_cache(regex, ih, start_byte, matched, cached_spans);
            }
            if stateful {
                set_last_index(vm, h, 0);
            }
            return Ok(JsValue::null());
        }
        ExecOutcome::BacktrackLimit => {
            if stateful {
                set_last_index(vm, h, 0);
            }
            return Err(EcmaError::RangeError(
                "RegExp backtracking limit exceeded".into(),
            ));
        }
        ExecOutcome::Match {
            match_index_u16,
            input_byte_len,
            statics,
            spans,
            next_last_index,
            cache_update,
        } => {
            if let Some((start_byte, matched, cached_spans)) = cache_update
                && let Some(ih) = str_handle
            {
                if let Some(s) = vm
                    .heap
                    .flatten_string(ih)
                    .filter(|s| s.len() <= 128)
                    .map(str::to_owned)
                {
                    vm.store_regexp_results_cache(
                        &regex,
                        &s,
                        start_byte,
                        matched,
                        cached_spans.clone(),
                    );
                }
                vm.store_regex_exec_cache(
                    Arc::clone(&regex),
                    ih,
                    start_byte,
                    matched,
                    cached_spans,
                );
            }
            (
                match_index_u16,
                input_byte_len,
                statics,
                spans,
                next_last_index,
            )
        }
    };

    if let Some(next) = next_last_index {
        set_last_index(vm, h, next);
    }

    let input_val = if is_str_handle {
        arg0
    } else {
        vm.heap.alloc_string(owned_input.as_deref().unwrap_or(""))?
    };

    let mut items = Vec::with_capacity(spans.len());
    let input_handle = if is_str_handle {
        input_val.as_handle()
    } else {
        None
    };
    for g in spans.as_slice() {
        let val = match g {
            Some((s, e)) => {
                if let Some(ih) = input_handle {
                    if *s == 0 && *e == input_byte_len {
                        input_val
                    } else if *e - *s == 1 {
                        let single_byte = vm
                            .heap
                            .flatten_string(ih)
                            .and_then(|st| st.as_bytes().get(*s).copied());
                        if let Some(b) = single_byte
                            && b < 128
                        {
                            vm.get_or_alloc_ascii_char(b)?
                        } else {
                            let sh = vm.heap.alloc_sliced_string(ih, *s, *e)?;
                            JsValue::from_handle(sh)
                        }
                    } else {
                        let sh = vm.heap.alloc_sliced_string(ih, *s, *e)?;
                        JsValue::from_handle(sh)
                    }
                } else {
                    let slice_owned = owned_input.as_deref().unwrap_or("")[*s..*e].to_owned();
                    vm.heap.alloc_string(slice_owned)?
                }
            }
            None => JsValue::undefined(),
        };
        items.push(val);
    }
    let arr = vm.heap.alloc_array(items)?;
    let arr_val = JsValue::from_handle(arr);
    if let Some((a_start, a_end, groups, last_paren)) = statics
        && let Some(ih) = input_val.as_handle()
    {
        vm.record_regexp_match(ih, a_start, a_end, groups, last_paren);
    }
    vm.array_props.insert(
        arr,
        crate::vm::ArrayPropBag::RegExpMatch {
            index: u32::try_from(match_index_u16).unwrap_or(u32::MAX),
            input: input_val,
            groups: JsValue::undefined(),
        },
    );
    vm.array_props_len = vm.array_props.len() as u64;
    Ok(arr_val)
}

fn set_last_index(vm: &mut Vm, handle: Handle, next: usize) {
    if let Some(HeapObject::RegExp(re)) = vm.heap.get_mut(handle) {
        re.last_index = next;
    }
}

fn ensure_regexp_match_materialized(vm: &mut Vm) {
    let (input_h, re, start) = match vm.last_regexp_match.as_mut() {
        Some(m) => {
            let Some((re, start)) = m.pending_regex.take() else {
                return;
            };
            (m.input, re, start)
        }
        None => return,
    };
    let Some(input) = vm.heap.flatten_string(input_h) else {
        return;
    };
    let Some(slice) = input.get(start..) else {
        return;
    };
    if let Ok(Some(caps)) = re.try_captures(slice)
        && let Some(m0) = caps.get(0)
    {
        let (groups, last_paren) = capture_groups(&caps, start);
        let abs_start = start + m0.start();
        let abs_end = start + m0.end();
        if let Some(m) = vm.last_regexp_match.as_mut() {
            m.start = abs_start;
            m.end = abs_end;
            m.groups = groups;
            m.last_paren = last_paren;
        }
    }
}

fn regexp_static_last_match(vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    ensure_regexp_match_materialized(vm);
    let s = vm
        .last_regexp_match
        .as_ref()
        .and_then(|m| {
            vm.heap
                .as_str(JsValue::from_handle(m.input))
                .and_then(|input| input.get(m.start..m.end).map(str::to_owned))
        })
        .unwrap_or_default();
    vm.heap.alloc_string(s)
}

fn regexp_static_left_context(
    vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    ensure_regexp_match_materialized(vm);
    let s = vm
        .last_regexp_match
        .as_ref()
        .and_then(|m| {
            vm.heap
                .as_str(JsValue::from_handle(m.input))
                .and_then(|input| input.get(..m.start).map(str::to_owned))
        })
        .unwrap_or_default();
    vm.heap.alloc_string(s)
}

fn regexp_static_right_context(
    vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    ensure_regexp_match_materialized(vm);
    let s = vm
        .last_regexp_match
        .as_ref()
        .and_then(|m| {
            vm.heap
                .as_str(JsValue::from_handle(m.input))
                .and_then(|input| input.get(m.end..).map(str::to_owned))
        })
        .unwrap_or_default();
    vm.heap.alloc_string(s)
}

fn regexp_static_input(vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(m) = &vm.last_regexp_match {
        return Ok(JsValue::from_handle(m.input));
    }
    vm.heap.alloc_string("")
}

fn regexp_static_last_paren(vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    ensure_regexp_match_materialized(vm);
    let s = vm
        .last_regexp_match
        .as_ref()
        .and_then(|m| {
            let (a, b) = m.last_paren?;
            vm.heap
                .as_str(JsValue::from_handle(m.input))
                .and_then(|input| input.get(a..b).map(str::to_owned))
        })
        .unwrap_or_default();
    vm.heap.alloc_string(s)
}

fn regexp_static_group<const N: usize>(
    vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    ensure_regexp_match_materialized(vm);
    let s = vm
        .last_regexp_match
        .as_ref()
        .and_then(|m| {
            let (a, b) = m.groups.get(N - 1).copied().flatten()?;
            vm.heap
                .as_str(JsValue::from_handle(m.input))
                .and_then(|input| input.get(a..b).map(str::to_owned))
        })
        .unwrap_or_default();
    vm.heap.alloc_string(s)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    #[test]
    fn regexp_exec_and_test_invoke_to_string_on_objects() {
        let mut realm = Realm::new().expect("create realm");
        let res = realm
            .eval(
                r#"
                const obj = { toString() { return " >-,.0f"; } };
                const re = /^(?:(.)?([<>=^]))?([+\-( ])?([$#])?(0)?(\d+)?(,)?(\.\d+)?(~)?([a-z%])?$/i;
                const m = re.exec(obj);
                const t = re.test(obj);
                const r2 = new RegExp({ toString() { return "^abc$"; } }, { toString() { return "i"; } });
                Boolean(m) && m[0] === " >-,.0f" && m[1] === " " && m[2] === ">" && m[3] === "-" && m[10] === "f" && t && r2.test("ABC");
                "#,
            )
            .expect("eval");
        assert_eq!(realm.format_value(res), "true");
    }

    #[test]
    fn regexp_literal_loop_hits_cache_with_independent_last_index() {
        let mut realm = Realm::new().expect("create realm");
        let res = realm
            .eval(
                r#"
                let total = 0;
                let independent = true;
                for (let i = 0; i < 10000; i++) {
                    const re = /(\d+)/g;
                    if (re.lastIndex !== 0) {
                        independent = false;
                    }
                    const m1 = re.exec("a12b34");
                    const idxAfterFirst = re.lastIndex;
                    const m2 = re.exec("a12b34");
                    if (!m1 || !m2 || m1[1] !== "12" || m2[1] !== "34" || idxAfterFirst !== 3) {
                        independent = false;
                    }
                    total += Number(m1[1]) + Number(m2[1]);
                }
                independent && total === 460000;
                "#,
            )
            .expect("eval");
        assert_eq!(realm.format_value(res), "true");
    }

    #[test]
    fn regexp_lazy_static_captures_survive_gc() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                const re = /(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)/;
                re.test({ toString() { return "xxabcdefghijyy"; } });
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
        let _ = realm.collect_garbage();
        let after_test = realm
            .eval(
                r#"
                for (let i = 0; i < 64; i++) { const tmp = { k: i, s: "noise" + i }; }
                RegExp.input === "xxabcdefghijyy"
                    && RegExp.lastMatch === "abcdefghij"
                    && RegExp.leftContext === "xx"
                    && RegExp.rightContext === "yy"
                    && RegExp.lastParen === "j"
                    && RegExp.$1 === "a"
                    && RegExp.$2 === "b"
                    && RegExp.$9 === "i";
                "#,
            )
            .expect("eval after test gc");
        assert_eq!(after_test.as_bool(), Some(true));

        let ok2 = realm
            .eval(
                r#"
                const re2 = /(1)(2)(3)(4)(5)(6)(7)(8)(9)(0)/;
                const m = re2.exec(1234567890);
                m !== null && m[0] === "1234567890";
                "#,
            )
            .expect("eval exec");
        assert_eq!(ok2.as_bool(), Some(true));
        let _ = realm.collect_garbage();
        let after_exec = realm
            .eval(
                r#"
                for (let i = 0; i < 64; i++) { const tmp = { k: i, s: "pad" + i }; }
                RegExp.input === "1234567890"
                    && RegExp.lastMatch === "1234567890"
                    && RegExp.lastParen === "0"
                    && RegExp.$1 === "1"
                    && RegExp.$9 === "9";
                "#,
            )
            .expect("eval after exec gc");
        assert_eq!(after_exec.as_bool(), Some(true));
    }

    #[test]
    fn regexp_utf16_last_index_and_exec_non_ascii() {
        let mut realm = crate::Realm::new().expect("realm");
        let res = realm
            .eval(
                r#"
                const re1 = /é/g;
                const s1 = "aébéc";
                const m1 = re1.exec(s1);
                const li1 = re1.lastIndex;
                const m2 = re1.exec(s1);
                const li2 = re1.lastIndex;
                const m3 = re1.exec(s1);

                const re2 = /😀/g;
                const s2 = "a😀b😀c";
                const e1 = re2.exec(s2);
                const eli1 = re2.lastIndex;
                const e2 = re2.exec(s2);
                const eli2 = re2.lastIndex;
                const e3 = re2.exec(s2);

                [
                    m1 && m1.index, li1, m2 && m2.index, li2, m3 === null,
                    e1 && e1.index, eli1, e2 && e2.index, eli2, e3 === null
                ].join(",");
                "#,
            )
            .expect("eval");
        assert_eq!(
            realm.vm().heap.as_str(res).as_deref(),
            Some("1,2,3,4,true,1,3,4,6,true")
        );
    }

    #[test]
    fn regexp_exec_cache_reuse_and_gc_invalidation() {
        let mut realm = crate::Realm::new().expect("realm");
        let res = realm
            .eval(
                r#"
                const re = /(\w+)-(\d+)/;
                const s1 = "foo-123";
                const s2 = "bar-456";
                const sNo = "nope";
                const ok1 =
                    re.test(s1) === true &&
                    re.exec(s1)[1] === "foo" &&
                    re.exec(s1)[2] === "123" &&
                    s1.replace(re, "$1:$2") === "foo:123" &&
                    re.test(s2) === true &&
                    s2.replace(re, "$2/$1") === "456/bar" &&
                    re.test(sNo) === false &&
                    re.exec(sNo) === null &&
                    sNo.replace(re, "$1:$2") === sNo;

                // Stateful global/sticky lastIndex behavior must not return stale cached results
                const rg = /a./g;
                const g1 = rg.exec("abac");
                const g2 = rg.exec("abac");
                const g3 = rg.exec("abac");
                const okGlobal =
                    g1 && g1[0] === "ab" &&
                    g2 && g2[0] === "ac" &&
                    g3 === null;

                const ry = /a/y;
                const y1 = ry.test("ab");
                const y2 = ry.test("ab");
                const okSticky = y1 === true && y2 === false && ry.lastIndex === 0;

                ok1 && okGlobal && okSticky;
                "#,
            )
            .expect("eval");
        assert_eq!(realm.format_value(res), "true");

        // Trigger GC and verify cache is cleared cleanly without dangling handles or stale results
        let _ = realm.collect_garbage();
        let after_gc = realm
            .eval(
                r#"
                for (let i = 0; i < 64; i++) { const tmp = { k: i, v: "gc" + i }; }
                const re = /(\w+)-(\d+)/;
                const s = "baz-789";
                re.test(s) === true &&
                    re.exec(s)[1] === "baz" &&
                    s.replace(re, "$1:$2") === "baz:789";
                "#,
            )
            .expect("eval after gc");
        assert_eq!(realm.format_value(after_gc), "true");
    }

    #[test]
    fn regexp_results_cache_fresh_handles_and_proto_invalidation() -> crate::EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let res = realm.eval(
            r#"
                const re = /(\w+)-(\d+)/;
                let ok = true;
                for (let i = 0; i < 8; i++) {
                    const fresh = "item" + "-" + "42";
                    if (!re.test(fresh)) ok = false;
                    const m = re.exec(fresh);
                    if (!m || m[1] !== "item" || m[2] !== "42") ok = false;
                    if (RegExp.$1 !== "item" || RegExp.$2 !== "42") ok = false;
                    if (fresh.replace(re, "$2:$1") !== "42:item") ok = false;
                }
                const miss = "nope";
                if (re.test(miss)) ok = false;
                if (re.exec(miss) !== null) ok = false;
                if (miss.replace(re, "x") !== "nope") ok = false;

                // Stateful /g and /y must respect lastIndex
                const g = /a/g;
                const s = "aba";
                if (!g.test(s) || g.lastIndex !== 1) ok = false;
                if (!g.test(s) || g.lastIndex !== 3) ok = false;
                if (g.test(s) || g.lastIndex !== 0) ok = false;

                const y = /b/y;
                y.lastIndex = 1;
                if (!y.test(s) || y.lastIndex !== 2) ok = false;
                if (y.test(s) || y.lastIndex !== 0) ok = false;

                // Monkey-patching RegExp.prototype[Symbol.replace] invalidates cached clean flag
                const orig = RegExp.prototype[Symbol.replace];
                RegExp.prototype[Symbol.replace] = function() { return "patched"; };
                if ("item-42".replace(re, "$1") !== "patched") ok = false;
                RegExp.prototype[Symbol.replace] = orig;
                ok;
                "#,
        )?;
        assert_eq!(realm.format_value(res), "true");
        Ok(())
    }

    #[test]
    fn regexp_exec_dead_match_bags_die_in_minor_gc() -> crate::EcmaResult<()> {
        let mut realm = crate::Realm::with_config(crate::VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..crate::VmConfig::default()
        })?;
        let res = realm.eval(
            r#"
                const re = /(\w+)-(\d+)/;
                const kept = re.exec("keep-99");
                for (let i = 0; i < 5000; i++) {
                    re.exec("item-" + (i & 255));
                }
                kept.index === 0
                    && kept.input === "keep-99"
                    && kept[1] === "keep"
                    && kept[2] === "99";
                "#,
        )?;
        assert_eq!(realm.format_value(res), "true");
        assert!(
            realm.vm().array_props.len() < 2000,
            "expected dead re.exec() bags to be collected during minor GC, got {}",
            realm.vm().array_props.len()
        );
        realm.vm_mut().collect_garbage();
        assert_eq!(
            realm.vm().array_props.len(),
            1,
            "only the rooted match bag should remain after GC"
        );
        Ok(())
    }

    #[test]
    fn regexp_lazy_match_props_read_gc_and_materialize() -> Result<(), Box<dyn std::error::Error>> {
        let mut realm = crate::Realm::new()?;
        let res = realm.eval(
            r#"
                const re = /([a-z]+)-(\d+)/;
                const s = "item" + "-42";
                var __m = re.exec(s);
                const d = Object.getOwnPropertyDescriptor(__m, "index");
                __m.index === 0
                    && __m.input === "item-42"
                    && __m.groups === undefined
                    && __m.hasOwnProperty("index")
                    && __m.hasOwnProperty("input")
                    && __m.hasOwnProperty("groups")
                    && !__m.hasOwnProperty("missing")
                    && d.value === 0
                    && d.writable === true
                    && d.enumerable === true
                    && d.configurable === true;
            "#,
        )?;
        assert_eq!(realm.format_value(res), "true");
        let m_handle = realm
            .eval("__m")?
            .as_handle()
            .ok_or("expected array handle")?;
        assert!(matches!(
            realm.vm().array_props.get(&m_handle),
            Some(crate::vm::ArrayPropBag::RegExpMatch { index: 0, .. })
        ));
        let _ = realm.eval(
            "for (let i = 0; i < 6000; i++) { globalThis.__churn = { a: i, b: 'x' + i }; }",
        )?;
        realm.vm_mut().collect_garbage();
        assert!(matches!(
            realm.vm().array_props.get(&m_handle),
            Some(crate::vm::ArrayPropBag::RegExpMatch { index: 0, .. })
        ));
        let after_gc = realm.eval(r#"__m.index === 0 && __m.input === "item-42""#)?;
        assert_eq!(realm.format_value(after_gc), "true");
        let mutated = realm.eval(
            r#"
                __m.index = 99;
                delete __m.input;
                __m.index === 99 && __m.input === undefined && !__m.hasOwnProperty("input");
            "#,
        )?;
        assert_eq!(realm.format_value(mutated), "true");
        assert!(matches!(
            realm.vm().array_props.get(&m_handle),
            Some(crate::vm::ArrayPropBag::Obj(_))
        ));
        Ok(())
    }
}
