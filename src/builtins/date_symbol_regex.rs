//! `Symbol` and `regexr`-backed `RegExp` built-ins.

use std::borrow::Cow;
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
const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;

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
        let well_known: [(&str, &str); 15] = [
            ("iterator", "Symbol.iterator"),
            ("asyncIterator", "Symbol.asyncIterator"),
            ("toStringTag", "Symbol.toStringTag"),
            ("toPrimitive", "Symbol.toPrimitive"),
            ("species", "Symbol.species"),
            ("hasInstance", "Symbol.hasInstance"),
            ("replace", "Symbol.replace"),
            ("match", "Symbol.match"),
            ("matchAll", "Symbol.matchAll"),
            ("search", "Symbol.search"),
            ("split", "Symbol.split"),
            ("dispose", "Symbol.dispose"),
            ("asyncDispose", "Symbol.asyncDispose"),
            ("unscopables", "Symbol.unscopables"),
            ("isConcatSpreadable", "Symbol.isConcatSpreadable"),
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
    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let test_fn = vm.alloc_builtin(regexp_test)?;
    let exec_fn = vm.alloc_builtin(regexp_exec)?;
    vm.tag_builtin(test_fn, crate::ic::BuiltinId::RegExpTest);
    vm.tag_builtin(exec_fn, crate::ic::BuiltinId::RegExpExec);
    set_fn_meta(vm, test_fn, "test", 1)?;
    set_fn_meta(vm, exec_fn, "exec", 1)?;
    let _ = vm
        .heap
        .define_property(proto, "test", test_fn, method_desc, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(proto, "exec", exec_fn, method_desc, &mut vm.shapes)?;
    let compile_fn = vm.alloc_builtin(regexp_compile)?;
    set_fn_meta(vm, compile_fn, "compile", 2)?;
    let _ = vm
        .heap
        .define_property(proto, "compile", compile_fn, method_desc, &mut vm.shapes)?;

    if let Some(sym_ctor) = vm.globals.get("Symbol").copied() {
        type MethodFn = fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>;
        let sym_methods: [(&str, &str, MethodFn, i32); 5] = [
            ("match", "[Symbol.match]", regexp_symbol_match, 1),
            ("matchAll", "[Symbol.matchAll]", regexp_symbol_match_all, 1),
            ("replace", "[Symbol.replace]", regexp_symbol_replace, 2),
            ("search", "[Symbol.search]", regexp_symbol_search, 1),
            ("split", "[Symbol.split]", regexp_symbol_split, 2),
        ];
        for (sym_name, fn_name, fn_ptr, len) in sym_methods {
            if let Ok(sym) = vm.get_property(sym_ctor, sym_name)
                && sym
                    .as_handle()
                    .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
            {
                let key = vm.to_property_key(sym).into_owned();
                let func = vm.alloc_builtin(fn_ptr)?;
                match sym_name {
                    "replace" => vm.tag_builtin(func, crate::ic::BuiltinId::RegExpSymbolReplace),
                    "split" => vm.tag_builtin(func, crate::ic::BuiltinId::RegExpSymbolSplit),
                    _ => {}
                }
                set_fn_meta(vm, func, fn_name, len)?;
                let _ = vm
                    .heap
                    .define_property(proto, &key, func, method_desc, &mut vm.shapes)?;
            }
        }
    }

    let regexp_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: regexp_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(regexp_ctor_id))?);
    let ctor_nid = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    });
    if let Some(nid) = ctor_nid {
        let esc_fn = vm.alloc_builtin(regexp_escape)?;
        set_fn_meta(vm, esc_fn, "escape", 1)?;
        vm.set_native_prop(nid, "escape", esc_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let getter_attrs = crate::property::PropertyAttributes::new(false, false, true);
    type GetterFn = fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>;
    let proto_getters: [(&str, GetterFn); 10] = [
        ("flags", regexp_get_flags),
        ("source", regexp_get_source),
        ("global", regexp_get_global),
        ("ignoreCase", regexp_get_ignore_case),
        ("multiline", regexp_get_multiline),
        ("dotAll", regexp_get_dot_all),
        ("unicode", regexp_get_unicode),
        ("unicodeSets", regexp_get_unicode_sets),
        ("sticky", regexp_get_sticky),
        ("hasIndices", regexp_get_has_indices),
    ];
    for (name, getter_fn) in proto_getters {
        let getter = vm.alloc_builtin(getter_fn)?;
        set_getter_meta(vm, getter, &format!("get {name}"))?;
        vm.define_accessor(proto, name, Some(getter), None, getter_attrs)?;
    }

    if let Some(ctor_h) = ctor.as_handle() {
        let attrs = getter_attrs;
        let getters: [(&str, GetterFn); 19] = [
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
        if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
            && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
            && species_sym
                .as_handle()
                .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
        {
            let species_key = vm.to_property_key(species_sym).into_owned();
            let species_getter = vm.alloc_builtin(regexp_get_species)?;
            set_getter_meta(vm, species_getter, "get [Symbol.species]")?;
            vm.define_accessor(ctor_h, &species_key, Some(species_getter), None, attrs)?;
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

fn set_fn_meta(vm: &mut Vm, func: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = func.as_handle() else {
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

fn set_getter_meta(vm: &mut Vm, getter: JsValue, name: &str) -> EcmaResult<()> {
    set_fn_meta(vm, getter, name, 0)
}

fn regexp_get_species(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

fn is_regexp_proto(vm: &Vm, h: Handle) -> bool {
    vm.regexp_proto == Some(h)
}

fn require_object_this(this: JsValue, prop: &str) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle().filter(|h| {
        !matches!(
            h.kind(),
            crate::value::HeapKind::String
                | crate::value::HeapKind::Symbol
                | crate::value::HeapKind::BigInt
        )
    }) else {
        return Err(EcmaError::TypeError(format!(
            "get RegExp.prototype.{prop} called on non-object"
        )));
    };
    Ok(h)
}

fn regexp_get_flags(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let _ = require_object_this(this, "flags")?;
    let mut out = String::with_capacity(8);
    let checks: [(&str, char); 8] = [
        ("hasIndices", 'd'),
        ("global", 'g'),
        ("ignoreCase", 'i'),
        ("multiline", 'm'),
        ("dotAll", 's'),
        ("unicode", 'u'),
        ("unicodeSets", 'v'),
        ("sticky", 'y'),
    ];
    for (prop, ch) in checks {
        let val = vm.get_property(this, prop)?;
        if vm.is_truthy(val) {
            out.push(ch);
        }
    }
    vm.heap.alloc_string(&out)
}

fn regexp_get_source(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = require_object_this(this, "source")?;
    let src = match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => {
            if re.source.is_empty() {
                "(?:)".to_owned()
            } else {
                re.source.clone()
            }
        }
        _ if is_regexp_proto(vm, h) => "(?:)".to_owned(),
        _ => {
            return Err(EcmaError::TypeError(
                "get RegExp.prototype.source called on incompatible receiver".into(),
            ));
        }
    };
    vm.heap.alloc_string(&src)
}

fn regexp_flag_getter(
    vm: &Vm,
    this: JsValue,
    prop: &str,
    extract: fn(&JsRegExp) -> bool,
) -> EcmaResult<JsValue> {
    let h = require_object_this(this, prop)?;
    match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => Ok(JsValue::from_bool(extract(re))),
        _ if is_regexp_proto(vm, h) => Ok(JsValue::undefined()),
        _ => Err(EcmaError::TypeError(format!(
            "get RegExp.prototype.{prop} called on incompatible receiver"
        ))),
    }
}

fn regexp_get_global(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "global", |re| re.global)
}

fn regexp_get_ignore_case(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "ignoreCase", |re| re.ignore_case)
}

fn regexp_get_multiline(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "multiline", |re| re.multiline)
}

fn regexp_get_dot_all(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "dotAll", |re| re.dot_all)
}

fn regexp_get_unicode(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "unicode", |re| re.flags.contains('u'))
}

fn regexp_get_unicode_sets(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "unicodeSets", |re| re.flags.contains('v'))
}

fn regexp_get_sticky(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "sticky", |re| re.sticky)
}

fn regexp_get_has_indices(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    regexp_flag_getter(vm, this, "hasIndices", |re| re.flags.contains('d'))
}

fn compile_js_regexp(vm: &mut Vm, source: &str, raw_flags: &str) -> EcmaResult<JsRegExp> {
    if source.len() > MAX_PATTERN_BYTES {
        return Err(EcmaError::RangeError(
            "RegExp pattern exceeds maximum allowed length".into(),
        ));
    }
    let parsed = parse_flags(raw_flags)?;
    let flags = format_flags(&parsed);
    let ignore_case = parsed.ignore_case;
    let multiline = parsed.multiline;
    let dot_all = parsed.dot_all;
    let global = parsed.global;
    let sticky = parsed.sticky;
    let cache_key = (source.to_owned(), flags.clone());
    let regex = if let Some(cached) = vm.regex_cache.get(&cache_key) {
        Arc::clone(cached)
    } else {
        let compiled = compile_regex_pattern(source, &parsed)?;
        let arc = Arc::new(compiled);
        if vm.regex_cache.len() < REGEX_CACHE_LIMIT {
            vm.regex_cache.insert(cache_key.clone(), Arc::clone(&arc));
        }
        arc
    };

    Ok(JsRegExp {
        source: cache_key.0,
        flags,
        ignore_case,
        multiline,
        dot_all,
        global,
        sticky,
        last_index: 0,
        regex,
    })
}

fn compile_regex_with_limits(effective: &str) -> EcmaResult<regexr::Regex> {
    RegexBuilder::new(effective)
        .size_limit(REGEX_SIZE_LIMIT)
        .nest_limit(REGEX_NEST_LIMIT)
        .backtrack_limit(REGEX_BACKTRACK_LIMIT)
        .jit(true)
        .build()
        .or_else(|err| {
            let msg = err.to_string();
            if msg.contains("JIT") || msg.contains("jit") || msg.contains("unsupported") {
                RegexBuilder::new(effective)
                    .size_limit(REGEX_SIZE_LIMIT)
                    .nest_limit(REGEX_NEST_LIMIT)
                    .backtrack_limit(REGEX_BACKTRACK_LIMIT)
                    .build()
            } else {
                Err(err)
            }
        })
        .map_err(|err| EcmaError::SyntaxError(format!("Invalid RegExp: {err}")))
}

fn compile_regex_pattern(source: &str, parsed: &ParsedFlags) -> EcmaResult<regexr::Regex> {
    let has_u_or_v = parsed.unicode || parsed.unicode_sets;
    if parsed.unicode_sets {
        validate_unicode_sets_char_classes(source)?;
    }
    if has_u_or_v {
        validate_unicode_char_class_ranges(source, parsed.unicode_sets)?;
    }
    let annex_b = preprocess_annex_b_backrefs(source, has_u_or_v);
    let preprocessed =
        preprocess_unicode_property_escapes(&annex_b, has_u_or_v, parsed.unicode_sets)?;
    let effective = build_effective_pattern(
        &preprocessed,
        parsed.ignore_case,
        parsed.multiline,
        parsed.dot_all,
    );
    compile_regex_with_limits(&effective)
}

fn get_or_compile_sticky_anchored(
    vm: &mut Vm,
    regex: &regexr::Regex,
    canonical_flags: &str,
) -> EcmaResult<Arc<regexr::Regex>> {
    let raw = regex.as_str();
    let cache_key = (format!("\0sticky:{raw}"), canonical_flags.to_owned());
    if let Some(cached) = vm.regex_cache.get(&cache_key) {
        return Ok(Arc::clone(cached));
    }
    let anchored = format!(r"\A(?:{raw})");
    let compiled = compile_regex_with_limits(&anchored)?;
    let arc = Arc::new(compiled);
    if vm.regex_cache.len() < REGEX_CACHE_LIMIT {
        vm.regex_cache.insert(cache_key, Arc::clone(&arc));
    }
    Ok(arc)
}

/// Validates a RegExp literal pattern and flags at parse time.
pub(crate) fn validate_regexp_literal(source: &str, raw_flags: &str) -> EcmaResult<()> {
    if source.len() > MAX_PATTERN_BYTES {
        return Err(EcmaError::SyntaxError(
            "RegExp pattern exceeds maximum allowed length".into(),
        ));
    }
    let parsed = parse_flags(raw_flags)?;
    let _ = compile_regex_pattern(source, &parsed)?;
    Ok(())
}

/// Allocates a compiled `RegExp` object from pattern source and raw flags.
pub(crate) fn alloc_regexp(vm: &mut Vm, source: &str, raw_flags: &str) -> EcmaResult<JsValue> {
    let re = compile_js_regexp(vm, source, raw_flags)?;
    let h = vm.heap.alloc(HeapObject::RegExp(Box::new(re)))?;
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
            | '"' | '`' | ' ' | '\u{00a0}' => {
                out.push_str(&format!("\\x{:02x}", ch as u32));
            }
            '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
            | '\u{feff}' => {
                out.push_str(&format!("\\u{:04x}", ch as u32));
            }
            other => out.push(other),
        }
    }
    vm.heap.alloc_string(out)
}

fn is_object_value(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            crate::value::HeapKind::String
                | crate::value::HeapKind::Symbol
                | crate::value::HeapKind::BigInt
        )
    })
}

fn well_known_symbol_key(vm: &mut Vm, name: &str) -> Option<String> {
    let sym_ctor = vm.globals.get("Symbol").copied()?;
    let sym = vm.get_property(sym_ctor, name).ok()?;
    sym.as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
        .then(|| vm.to_property_key(sym).into_owned())
}

fn is_regexp_value(vm: &mut Vm, val: JsValue) -> EcmaResult<bool> {
    if !is_object_value(val) {
        return Ok(false);
    }
    if let Some(match_key) = well_known_symbol_key(vm, "match") {
        let matcher = vm.get_property(val, &match_key)?;
        if !matcher.is_undefined() {
            return Ok(vm.is_truthy(matcher));
        }
    }
    Ok(val
        .as_handle()
        .and_then(|h| vm.heap.get(h))
        .is_some_and(|o| matches!(o, HeapObject::RegExp(_))))
}

fn regexp_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let pattern = args.first().copied().unwrap_or_else(JsValue::undefined);
    let flags_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let pattern_is_re = is_regexp_value(vm, pattern)?;
    let (source, raw_flags) = if pattern_is_re {
        let src = match pattern.as_handle().and_then(|h| vm.heap.get(h)) {
            Some(HeapObject::RegExp(re)) => re.source.clone(),
            _ => {
                let s = vm.get_property(pattern, "source")?;
                vm.to_js_string(s)?
            }
        };
        let fl = if !flags_arg.is_undefined() {
            vm.to_js_string(flags_arg)?
        } else {
            match pattern.as_handle().and_then(|h| vm.heap.get(h)) {
                Some(HeapObject::RegExp(re)) => re.flags.clone(),
                _ => {
                    let f = vm.get_property(pattern, "flags")?;
                    vm.to_js_string(f)?
                }
            }
        };
        (src, fl)
    } else {
        let src = if pattern.is_undefined() {
            String::new()
        } else {
            vm.to_js_string(pattern)?
        };
        let fl = if flags_arg.is_undefined() {
            String::new()
        } else {
            vm.to_js_string(flags_arg)?
        };
        (src, fl)
    };
    alloc_regexp(vm, &source, &raw_flags)
}

fn regexp_compile(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::RegExp(_))))
    else {
        return Err(EcmaError::TypeError(
            "RegExp.prototype.compile called on incompatible receiver".into(),
        ));
    };
    let pattern = args.first().copied().unwrap_or_else(JsValue::undefined);
    let flags_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (source, raw_flags) = if let Some(ph) = pattern.as_handle()
        && let Some(HeapObject::RegExp(re)) = vm.heap.get(ph)
    {
        if !flags_arg.is_undefined() {
            return Err(EcmaError::TypeError(
                "Cannot supply flags when constructing one RegExp from another".into(),
            ));
        }
        (re.source.clone(), re.flags.clone())
    } else {
        let src = if pattern.is_undefined() {
            String::new()
        } else {
            vm.to_js_string(pattern)?
        };
        let fl = if flags_arg.is_undefined() {
            String::new()
        } else {
            vm.to_js_string(flags_arg)?
        };
        (src, fl)
    };
    let compiled = compile_js_regexp(vm, &source, &raw_flags)?;
    if let Some(HeapObject::RegExp(re)) = vm.heap.get_mut(h) {
        **re = compiled;
    }
    if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied()
        && vm
            .heap
            .get_property_descriptor(bag, "lastIndex", &vm.shapes)
            .is_some_and(|(_, d)| !d.attrs.writable)
    {
        return Err(EcmaError::TypeError(
            "Cannot assign to read only property 'lastIndex' of object".into(),
        ));
    }
    vm.set_property(this, "lastIndex", JsValue::from_int(0))?;
    Ok(this)
}

fn advance_string_index(s: &str, index: usize, unicode: bool) -> usize {
    if !unicode {
        return index.saturating_add(1);
    }
    let mut u16_pos = 0_usize;
    for ch in s.chars() {
        let len = ch.len_utf16();
        if u16_pos == index {
            return index.saturating_add(len);
        }
        if u16_pos > index {
            break;
        }
        u16_pos += len;
    }
    index.saturating_add(1)
}

fn utf16_slice(s: &str, start_u16: usize, end_u16: usize) -> &str {
    if start_u16 >= end_u16 {
        return "";
    }
    let start_b = crate::builtins::string::utf16_offset_to_byte_ceil(s, start_u16);
    let end_b = crate::builtins::string::utf16_offset_to_byte_ceil(s, end_u16);
    if start_b >= end_b || start_b >= s.len() {
        ""
    } else {
        &s[start_b..end_b.min(s.len())]
    }
}

fn to_number_primitive(vm: &Vm, val: JsValue) -> EcmaResult<f64> {
    if let Some(h) = val.as_handle() {
        match h.kind() {
            crate::value::HeapKind::Symbol => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a number".into(),
                ));
            }
            crate::value::HeapKind::BigInt => {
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
    if !is_object_value(val) {
        return to_number_primitive(vm, val);
    }
    if let Some(key) = well_known_symbol_key(vm, "toPrimitive") {
        let method = vm.get_property(val, &key)?;
        if !method.is_undefined() && !method.is_null() {
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.toPrimitive is not a function".into(),
                ));
            }
            let hint = vm.heap.alloc_string("number")?;
            let res = vm.call_value(method, val, &[hint])?;
            if is_object_value(res) {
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
            if !is_object_value(res) {
                return to_number_primitive(vm, res);
            }
        }
    }
    Err(EcmaError::TypeError(
        "Cannot convert object to primitive value".into(),
    ))
}

fn to_length_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<usize> {
    const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
    let raw = to_number_checked(vm, val)?;
    if raw.is_nan() || raw <= 0.0 {
        Ok(0)
    } else if raw >= MAX_SAFE_INTEGER {
        Ok(MAX_SAFE_INTEGER as usize)
    } else {
        Ok(raw.trunc() as usize)
    }
}

fn to_uint32_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<u32> {
    let n = to_number_checked(vm, val)?;
    if !n.is_finite() || n == 0.0 {
        return Ok(0);
    }
    let modulo = n.trunc().rem_euclid(4_294_967_296.0);
    Ok(modulo as u32)
}

fn to_string_primitive(vm: &Vm, val: JsValue) -> EcmaResult<String> {
    if val
        .as_handle()
        .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    Ok(vm.format_value(val))
}

fn to_string_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    if !is_object_value(val) {
        return to_string_primitive(vm, val);
    }
    if let Some(key) = well_known_symbol_key(vm, "toPrimitive") {
        let method = vm.get_property(val, &key)?;
        if !method.is_undefined() && !method.is_null() {
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.toPrimitive is not a function".into(),
                ));
            }
            let hint = vm.heap.alloc_string("string")?;
            let res = vm.call_value(method, val, &[hint])?;
            if is_object_value(res) {
                return Err(EcmaError::TypeError(
                    "Cannot convert object to primitive value".into(),
                ));
            }
            return to_string_primitive(vm, res);
        }
    }
    for method_name in ["toString", "valueOf"] {
        let method = vm.get_property(val, method_name)?;
        if Vm::is_callable_value(method) {
            let res = vm.call_value(method, val, &[])?;
            if !is_object_value(res) {
                return to_string_primitive(vm, res);
            }
        }
    }
    Err(EcmaError::TypeError(
        "Cannot convert object to primitive value".into(),
    ))
}

fn get_regexp_flags(vm: &mut Vm, rx: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = rx.as_handle()
        && h.kind() == crate::value::HeapKind::RegExp
        && vm.array_props_len > 0
        && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied()
        && vm
            .heap
            .get_property_descriptor(bag, "flags", &vm.shapes)
            .is_none()
    {
        return regexp_get_flags(vm, rx, &[]);
    }
    vm.get_property(rx, "flags")
}

fn check_last_index_descriptor(
    vm: &mut Vm,
    rx: JsValue,
    target: Handle,
    val: JsValue,
) -> EcmaResult<bool> {
    let Some((_, desc)) = vm
        .heap
        .get_property_descriptor(target, "lastIndex", &vm.shapes)
    else {
        return Ok(false);
    };
    match desc.kind {
        crate::property::PropertyKind::Accessor { setter, .. } => {
            if let Some(setter_fn) = setter {
                let _ = vm.call_value(setter_fn, rx, &[val])?;
                Ok(true)
            } else {
                Err(EcmaError::TypeError(
                    "Cannot set property lastIndex of #<Object> which has only a getter".into(),
                ))
            }
        }
        crate::property::PropertyKind::Data if !desc.attrs.writable => Err(EcmaError::TypeError(
            "Cannot assign to read only property 'lastIndex'".into(),
        )),
        crate::property::PropertyKind::Data => Ok(false),
    }
}

fn set_last_index_strict(vm: &mut Vm, rx: JsValue, val: JsValue) -> EcmaResult<()> {
    if let Some(h) = rx.as_handle() {
        let desc_target = match h.kind() {
            crate::value::HeapKind::Object => Some(h),
            crate::value::HeapKind::RegExp if vm.array_props_len > 0 => {
                vm.array_props.get(&h).copied().and_then(|bag| {
                    if let crate::vm::ArrayPropBag::Obj(b) = bag {
                        Some(b)
                    } else {
                        None
                    }
                })
            }
            _ => None,
        };
        if let Some(target) = desc_target
            && check_last_index_descriptor(vm, rx, target, val)?
        {
            return Ok(());
        }
    }
    vm.set_property(rx, "lastIndex", val)
}

fn set_regexp_last_index_strict(vm: &mut Vm, handle: Handle, next: usize) -> EcmaResult<()> {
    if vm.array_props_len > 0
        && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&handle).copied()
        && check_last_index_descriptor(
            vm,
            JsValue::from_handle(handle),
            bag,
            JsValue::from_f64(next as f64),
        )?
    {
        return Ok(());
    }
    set_last_index(vm, handle, next);
    Ok(())
}

fn get_regexp_last_index(
    vm: &mut Vm,
    this: JsValue,
    handle: Handle,
    raw: usize,
) -> EcmaResult<usize> {
    if vm.array_props_len > 0
        && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&handle).copied()
        && vm
            .heap
            .get_property_descriptor(bag, "lastIndex", &vm.shapes)
            .is_some()
    {
        let li_val = vm.get_property(this, "lastIndex")?;
        return to_length_checked(vm, li_val);
    }
    Ok(raw)
}

fn same_value_js(vm: &Vm, a: JsValue, b: JsValue) -> bool {
    if a.is_number() && b.is_number() {
        return match (a.as_number(), b.as_number()) {
            (Some(na), Some(nb)) => {
                if na.is_nan() && nb.is_nan() {
                    true
                } else {
                    na.to_bits() == nb.to_bits()
                }
            }
            _ => false,
        };
    }
    if a.to_bits() == b.to_bits() {
        return true;
    }
    match (a.as_handle(), b.as_handle()) {
        (Some(ha), Some(hb))
            if ha.kind() == crate::value::HeapKind::String
                && hb.kind() == crate::value::HeapKind::String =>
        {
            vm.heap.as_str(a) == vm.heap.as_str(b)
        }
        _ => false,
    }
}

fn species_constructor(
    vm: &mut Vm,
    obj: JsValue,
    default_ctor: JsValue,
    caller: &str,
) -> EcmaResult<JsValue> {
    let ctor_prop = vm.get_property(obj, "constructor")?;
    if ctor_prop.is_undefined() {
        Ok(default_ctor)
    } else if !is_object_value(ctor_prop) {
        Err(EcmaError::TypeError(format!(
            "{caller} constructor is not an object"
        )))
    } else if let Some(species_key) = well_known_symbol_key(vm, "species") {
        let sp = vm.get_property(ctor_prop, &species_key)?;
        if sp.is_undefined() || sp.is_null() {
            Ok(default_ctor)
        } else if Vm::is_callable_value(sp) {
            Ok(sp)
        } else {
            Err(EcmaError::TypeError(format!(
                "{caller} species is not a constructor"
            )))
        }
    } else {
        Ok(default_ctor)
    }
}

fn regexp_exec_abstract(vm: &mut Vm, rx: JsValue, s_val: JsValue) -> EcmaResult<JsValue> {
    let exec = vm.get_property(rx, "exec")?;
    if Vm::is_callable_value(exec) {
        let res = vm.call_value(exec, rx, &[s_val])?;
        if !res.is_null() && !is_object_value(res) {
            return Err(EcmaError::TypeError(
                "RegExp exec method returned non-object".into(),
            ));
        }
        return Ok(res);
    }
    regexp_exec(vm, rx, &[s_val])
}

fn regexp_symbol_match(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.match] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s = to_string_checked(vm, s_raw)?;
    let s_val = vm.heap.alloc_string(&s)?;

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    if !flags.contains('g') {
        return regexp_exec_abstract(vm, this, s_val);
    }

    let full_unicode = flags.contains('u') || flags.contains('v');
    set_last_index_strict(vm, this, JsValue::from_int(0))?;
    let mut matches = Vec::new();
    loop {
        vm.consume_fuel()?;
        vm.check_watchdog()?;
        let result = regexp_exec_abstract(vm, this, s_val)?;
        if result.is_null() {
            if matches.is_empty() {
                return Ok(JsValue::null());
            }
            let arr = vm.heap.alloc_array(matches)?;
            return Ok(JsValue::from_handle(arr));
        }
        let match_val = vm.get_property(result, "0")?;
        let match_str = to_string_checked(vm, match_val)?;
        let match_str_val = vm.heap.alloc_string(&match_str)?;
        matches.push(match_str_val);
        if match_str.is_empty() {
            let li_val = vm.get_property(this, "lastIndex")?;
            let this_index = to_length_checked(vm, li_val)?;
            let next_index = advance_string_index(&s, this_index, full_unicode);
            set_last_index_strict(vm, this, JsValue::from_f64(next_index as f64))?;
        }
    }
}

fn regexp_symbol_search(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.search] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s = to_string_checked(vm, s_raw)?;
    let s_val = vm.heap.alloc_string(&s)?;

    let prev_last_index = vm.get_property(this, "lastIndex")?;
    let zero = JsValue::from_int(0);
    if !same_value_js(vm, prev_last_index, zero) {
        set_last_index_strict(vm, this, zero)?;
    }

    let result = regexp_exec_abstract(vm, this, s_val)?;
    let current_last_index = vm.get_property(this, "lastIndex")?;
    if !same_value_js(vm, current_last_index, prev_last_index) {
        set_last_index_strict(vm, this, prev_last_index)?;
    }
    if result.is_null() {
        return Ok(JsValue::from_int(-1));
    }
    vm.get_property(result, "index")
}

fn get_substitution(
    vm: &mut Vm,
    matched: &str,
    s: &str,
    position: usize,
    captures: &[Option<String>],
    named_captures: JsValue,
    replacement: &str,
) -> EcmaResult<String> {
    let s_u16_len = s.encode_utf16().count();
    let match_u16_len = matched.encode_utf16().count();
    let tail_pos = position.saturating_add(match_u16_len).min(s_u16_len);
    let max_len = vm.heap.max_heap_bytes();
    let push_str_checked = |out: &mut String, part: &str| -> EcmaResult<()> {
        if out.len().saturating_add(part.len()) > max_len {
            return Err(EcmaError::RangeError("Invalid string length".into()));
        }
        out.push_str(part);
        Ok(())
    };
    let push_char_checked = |out: &mut String, ch: char| -> EcmaResult<()> {
        if out.len().saturating_add(ch.len_utf8()) > max_len {
            return Err(EcmaError::RangeError("Invalid string length".into()));
        }
        out.push(ch);
        Ok(())
    };
    let bytes = replacement.as_bytes();
    let mut out = String::with_capacity(replacement.len().min(max_len));
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'$' || i + 1 >= bytes.len() {
            let Some(ch) = replacement[i..].chars().next() else {
                break;
            };
            push_char_checked(&mut out, ch)?;
            i += ch.len_utf8();
            continue;
        }
        let next = bytes[i + 1];
        match next {
            b'$' => {
                push_char_checked(&mut out, '$')?;
                i += 2;
            }
            b'&' => {
                push_str_checked(&mut out, matched)?;
                i += 2;
            }
            b'`' => {
                push_str_checked(&mut out, utf16_slice(s, 0, position))?;
                i += 2;
            }
            b'\'' => {
                push_str_checked(&mut out, utf16_slice(s, tail_pos, s_u16_len))?;
                i += 2;
            }
            b'<' if !named_captures.is_undefined() => {
                if let Some(rel_end) = replacement[i + 2..].find('>') {
                    let group_name = &replacement[i + 2..i + 2 + rel_end];
                    let cap_val = vm.get_property(named_captures, group_name)?;
                    if !cap_val.is_undefined() {
                        let cap_str = vm.to_js_string(cap_val)?;
                        push_str_checked(&mut out, &cap_str)?;
                    }
                    i += rel_end + 3;
                } else {
                    push_str_checked(&mut out, "$<")?;
                    i += 2;
                }
            }
            b'0'..=b'9' => {
                let d1 = (next - b'0') as usize;
                let mut consumed = false;
                if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                    let d2 = (bytes[i + 2] - b'0') as usize;
                    let idx2 = d1 * 10 + d2;
                    if idx2 >= 1 && idx2 <= captures.len() {
                        if let Some(cap) = captures[idx2 - 1].as_deref() {
                            push_str_checked(&mut out, cap)?;
                        }
                        i += 3;
                        consumed = true;
                    }
                }
                if !consumed {
                    if d1 >= 1 && d1 <= captures.len() {
                        if let Some(cap) = captures[d1 - 1].as_deref() {
                            push_str_checked(&mut out, cap)?;
                        }
                        i += 2;
                    } else {
                        push_char_checked(&mut out, '$')?;
                        push_char_checked(&mut out, next as char)?;
                        i += 2;
                    }
                }
            }
            _ => {
                push_char_checked(&mut out, '$')?;
                let Some(ch) = replacement[i + 1..].chars().next() else {
                    break;
                };
                push_char_checked(&mut out, ch)?;
                i += 1 + ch.len_utf8();
            }
        }
    }
    Ok(out)
}

fn regexp_symbol_replace(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.replace] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s = to_string_checked(vm, s_raw)?;
    let s_val = vm.heap.alloc_string(&s)?;
    let length_s = s.encode_utf16().count();

    let replace_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let functional_replace = Vm::is_callable_value(replace_arg);
    let replace_template = if functional_replace {
        None
    } else {
        Some(to_string_checked(vm, replace_arg)?)
    };

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    let global = flags.contains('g');
    let full_unicode = flags.contains('u') || flags.contains('v');
    if global {
        set_last_index_strict(vm, this, JsValue::from_int(0))?;
    }

    let mut results = Vec::new();
    loop {
        vm.consume_fuel()?;
        vm.check_watchdog()?;
        let result = regexp_exec_abstract(vm, this, s_val)?;
        if result.is_null() {
            break;
        }
        results.push(result);
        if !global {
            break;
        }
        let match_val = vm.get_property(result, "0")?;
        let match_str = to_string_checked(vm, match_val)?;
        if match_str.is_empty() {
            let li_val = vm.get_property(this, "lastIndex")?;
            let this_index = to_length_checked(vm, li_val)?;
            let next_index = advance_string_index(&s, this_index, full_unicode);
            set_last_index_strict(vm, this, JsValue::from_f64(next_index as f64))?;
        }
    }

    let mut accumulated = String::new();
    let mut next_source_pos = 0_usize;
    for result in results {
        let result_len_val = vm.get_property(result, "length")?;
        let result_len = to_length_checked(vm, result_len_val)?;
        let n_captures = result_len.saturating_sub(1);

        let matched_val = vm.get_property(result, "0")?;
        let matched = vm.to_js_string(matched_val)?;
        let matched_js = vm.heap.alloc_string(&matched)?;
        let match_u16_len = matched.encode_utf16().count();

        let pos_val = vm.get_property(result, "index")?;
        let pos_num = to_number_checked(vm, pos_val)?;
        let position = if pos_num.is_nan() || pos_num <= 0.0 {
            0
        } else if pos_num.is_infinite() {
            length_s
        } else {
            (pos_num.trunc() as usize).min(length_s)
        };

        let mut captures = Vec::with_capacity(n_captures);
        let mut capture_vals = Vec::with_capacity(n_captures);
        for n in 1..=n_captures {
            let cap_n = vm.get_property(result, &n.to_string())?;
            if cap_n.is_undefined() {
                captures.push(None);
                capture_vals.push(JsValue::undefined());
            } else {
                let cap_str = vm.to_js_string(cap_n)?;
                let cap_js = vm.heap.alloc_string(&cap_str)?;
                captures.push(Some(cap_str));
                capture_vals.push(cap_js);
            }
        }

        let named_captures = vm.get_property(result, "groups")?;
        let replacement = if functional_replace {
            let mut replacer_args = Vec::with_capacity(n_captures + 4);
            replacer_args.push(matched_js);
            replacer_args.extend(capture_vals);
            replacer_args.push(JsValue::from_f64(position as f64));
            replacer_args.push(s_val);
            if !named_captures.is_undefined() {
                replacer_args.push(named_captures);
            }
            let rep_val = vm.call_value(replace_arg, JsValue::undefined(), &replacer_args)?;
            vm.to_js_string(rep_val)?
        } else {
            if !named_captures.is_undefined() && !is_object_value(named_captures) {
                return Err(EcmaError::TypeError(
                    "RegExp match groups must be an object".into(),
                ));
            }
            let tpl = replace_template.as_deref().unwrap_or("");
            get_substitution(vm, &matched, &s, position, &captures, named_captures, tpl)?
        };

        if position >= next_source_pos {
            let max_len = vm.heap.max_heap_bytes();
            let prefix = utf16_slice(&s, next_source_pos, position);
            if accumulated.len().saturating_add(prefix.len()) > max_len {
                return Err(EcmaError::RangeError("Invalid string length".into()));
            }
            accumulated.push_str(prefix);
            if accumulated.len().saturating_add(replacement.len()) > max_len {
                return Err(EcmaError::RangeError("Invalid string length".into()));
            }
            accumulated.push_str(&replacement);
            next_source_pos = position.saturating_add(match_u16_len);
        }
    }
    if next_source_pos < length_s {
        let max_len = vm.heap.max_heap_bytes();
        let tail = utf16_slice(&s, next_source_pos, length_s);
        if accumulated.len().saturating_add(tail.len()) > max_len {
            return Err(EcmaError::RangeError("Invalid string length".into()));
        }
        accumulated.push_str(tail);
    }
    vm.heap.alloc_string(accumulated)
}

const REGEXP_ITER_MATCHER: &str = "__regexp_iter_matcher__";
const REGEXP_ITER_STRING: &str = "__regexp_iter_string__";
const REGEXP_ITER_GLOBAL: &str = "__regexp_iter_global__";
const REGEXP_ITER_UNICODE: &str = "__regexp_iter_unicode__";
const REGEXP_ITER_DONE: &str = "__regexp_iter_done__";

fn regexp_string_iterator_next(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "Method %RegExpStringIteratorPrototype%.next called on incompatible receiver".into(),
        ));
    }
    let done_val = vm.get_property(this, REGEXP_ITER_DONE)?;
    let Some(done) = done_val.as_bool() else {
        return Err(EcmaError::TypeError(
            "Method %RegExpStringIteratorPrototype%.next called on incompatible receiver".into(),
        ));
    };
    if done {
        return crate::builtins::make_iter_result(vm, JsValue::undefined(), true);
    }

    let matcher = vm.get_property(this, REGEXP_ITER_MATCHER)?;
    let s_val = vm.get_property(this, REGEXP_ITER_STRING)?;
    let global = vm
        .get_property(this, REGEXP_ITER_GLOBAL)?
        .as_bool()
        .unwrap_or(false);
    let full_unicode = vm
        .get_property(this, REGEXP_ITER_UNICODE)?
        .as_bool()
        .unwrap_or(false);

    let match_val = regexp_exec_abstract(vm, matcher, s_val)?;
    if match_val.is_null() {
        vm.set_property(this, REGEXP_ITER_DONE, JsValue::from_bool(true))?;
        return crate::builtins::make_iter_result(vm, JsValue::undefined(), true);
    }
    if !global {
        vm.set_property(this, REGEXP_ITER_DONE, JsValue::from_bool(true))?;
        return crate::builtins::make_iter_result(vm, match_val, false);
    }
    let match_str_val = vm.get_property(match_val, "0")?;
    let match_str = to_string_checked(vm, match_str_val)?;
    if match_str.is_empty() {
        let li_val = vm.get_property(matcher, "lastIndex")?;
        let this_index = to_length_checked(vm, li_val)?;
        let s_str = to_string_checked(vm, s_val)?;
        let next_index = advance_string_index(&s_str, this_index, full_unicode);
        set_last_index_strict(vm, matcher, JsValue::from_f64(next_index as f64))?;
    }
    crate::builtins::make_iter_result(vm, match_val, false)
}

fn regexp_symbol_match_all(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.matchAll] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s = to_string_checked(vm, s_raw)?;
    let s_val = vm.heap.alloc_string(&s)?;

    let default_ctor = vm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let ctor = species_constructor(vm, this, default_ctor, "RegExp.prototype[Symbol.matchAll]")?;

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    let flags_arg = vm.heap.alloc_string(&flags)?;
    let matcher = vm.exec_new_with_target(ctor, &[this, flags_arg], None)?;

    let li_val = vm.get_property(this, "lastIndex")?;
    let last_index = to_length_checked(vm, li_val)?;
    set_last_index_strict(vm, matcher, JsValue::from_f64(last_index as f64))?;

    let global = flags.contains('g');
    let full_unicode = flags.contains('u') || flags.contains('v');

    let iter = vm.heap.alloc_object(vm.iterator_proto)?;
    let hidden_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, false),
    );
    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let next_fn = vm.alloc_builtin(regexp_string_iterator_next)?;
    set_fn_meta(vm, next_fn, "next", 0)?;
    let _ = vm
        .heap
        .define_property(iter, "next", next_fn, method_desc, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        iter,
        REGEXP_ITER_MATCHER,
        matcher,
        hidden_desc,
        &mut vm.shapes,
    )?;
    let _ =
        vm.heap
            .define_property(iter, REGEXP_ITER_STRING, s_val, hidden_desc, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        iter,
        REGEXP_ITER_GLOBAL,
        JsValue::from_bool(global),
        hidden_desc,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        iter,
        REGEXP_ITER_UNICODE,
        JsValue::from_bool(full_unicode),
        hidden_desc,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        iter,
        REGEXP_ITER_DONE,
        JsValue::from_bool(false),
        hidden_desc,
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(iter))
}

fn regexp_symbol_split(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.split] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s = to_string_checked(vm, s_raw)?;
    let s_val = vm.heap.alloc_string(&s)?;

    let default_ctor = vm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let ctor = species_constructor(vm, this, default_ctor, "RegExp.prototype[Symbol.split]")?;

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    let unicode_matching = flags.contains('u') || flags.contains('v');
    let new_flags = if flags.contains('y') {
        flags
    } else {
        format!("{flags}y")
    };
    let new_flags_val = vm.heap.alloc_string(&new_flags)?;
    let splitter = vm.exec_new_with_target(ctor, &[this, new_flags_val], None)?;

    let limit_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let lim: u32 = if limit_arg.is_undefined() {
        u32::MAX
    } else {
        to_uint32_checked(vm, limit_arg)?
    };
    if lim == 0 {
        let arr = vm.heap.alloc_array(Vec::new())?;
        return Ok(JsValue::from_handle(arr));
    }

    let size = s.encode_utf16().count();
    if size == 0 {
        let z = regexp_exec_abstract(vm, splitter, s_val)?;
        let items = if z.is_null() { vec![s_val] } else { Vec::new() };
        let arr = vm.heap.alloc_array(items)?;
        return Ok(JsValue::from_handle(arr));
    }

    let mut out = Vec::new();
    let mut p = 0_usize;
    let mut q = 0_usize;
    while q < size {
        vm.consume_fuel()?;
        vm.check_watchdog()?;
        set_last_index_strict(vm, splitter, JsValue::from_f64(q as f64))?;
        let z = regexp_exec_abstract(vm, splitter, s_val)?;
        if z.is_null() {
            q = advance_string_index(&s, q, unicode_matching);
            continue;
        }
        let e_val = vm.get_property(splitter, "lastIndex")?;
        let e = to_length_checked(vm, e_val)?.min(size);
        if e == p {
            q = advance_string_index(&s, q, unicode_matching);
            continue;
        }
        let part = utf16_slice(&s, p, q);
        out.push(vm.heap.alloc_string(part)?);
        if out.len() == lim as usize {
            let arr = vm.heap.alloc_array(out)?;
            return Ok(JsValue::from_handle(arr));
        }
        p = e;
        let z_len_val = vm.get_property(z, "length")?;
        let z_len = to_length_checked(vm, z_len_val)?;
        let number_of_captures = z_len.saturating_sub(1);
        for i in 1..=number_of_captures {
            let next_capture = vm.get_property(z, &i.to_string())?;
            out.push(next_capture);
            if out.len() == lim as usize {
                let arr = vm.heap.alloc_array(out)?;
                return Ok(JsValue::from_handle(arr));
            }
        }
        q = p;
    }
    let tail = utf16_slice(&s, p, size);
    out.push(vm.heap.alloc_string(tail)?);
    let arr = vm.heap.alloc_array(out)?;
    Ok(JsValue::from_handle(arr))
}

struct ParsedFlags {
    has_indices: bool,
    global: bool,
    ignore_case: bool,
    multiline: bool,
    dot_all: bool,
    unicode: bool,
    unicode_sets: bool,
    sticky: bool,
}

fn parse_flags(raw: &str) -> EcmaResult<ParsedFlags> {
    let mut ignore_case = false;
    let mut multiline = false;
    let mut dot_all = false;
    let mut global = false;
    let mut unicode = false;
    let mut sticky = false;
    let mut has_indices = false;
    let mut unicode_sets = false;
    for ch in raw.chars() {
        match ch {
            'i' if !ignore_case => ignore_case = true,
            'm' if !multiline => multiline = true,
            's' if !dot_all => dot_all = true,
            'g' if !global => global = true,
            'u' if !unicode => unicode = true,
            'y' if !sticky => sticky = true,
            'd' if !has_indices => has_indices = true,
            'v' if !unicode_sets => unicode_sets = true,
            other => {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid or duplicate RegExp flag '{other}'"
                )));
            }
        }
    }
    if unicode && unicode_sets {
        return Err(EcmaError::SyntaxError(
            "Invalid RegExp flags: 'u' and 'v' cannot both be set".into(),
        ));
    }
    Ok(ParsedFlags {
        has_indices,
        global,
        ignore_case,
        multiline,
        dot_all,
        unicode,
        unicode_sets,
        sticky,
    })
}

fn format_flags(flags: &ParsedFlags) -> String {
    let mut out = String::with_capacity(8);
    if flags.has_indices {
        out.push('d');
    }
    if flags.global {
        out.push('g');
    }
    if flags.ignore_case {
        out.push('i');
    }
    if flags.multiline {
        out.push('m');
    }
    if flags.dot_all {
        out.push('s');
    }
    if flags.unicode {
        out.push('u');
    }
    if flags.unicode_sets {
        out.push('v');
    }
    if flags.sticky {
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
        ("Emoji_Modifier", false, true) => "\\u{1F3FB}-\\u{1F3FF}",
        ("Emoji_Modifier", false, false) => "[\\u{1F3FB}-\\u{1F3FF}]",
        ("Emoji_Modifier", true, false) => "[^\\u{1F3FB}-\\u{1F3FF}]",
        ("Extended_Pictographic", false, true) => "\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1FAFF}",
        ("Extended_Pictographic", false, false) => "[\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1FAFF}]",
        ("Extended_Pictographic", true, false) => "[^\\u{2600}-\\u{27BF}\\u{1F000}-\\u{1FAFF}]",
        ("ASCII", false, true) => "\\x00-\\x7F",
        ("ASCII", false, false) => "[\\x00-\\x7F]",
        _ => return None,
    };
    Some((mapped, len))
}

const JS_WHITESPACE_CLASS_BODY: &str = "\\t\\x0B\\x0C\\x20\\xA0\\u{FEFF}\\r\\n\\u{2028}\\u{2029}\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}";
const JS_WHITESPACE_CLASS: &str = "[\\t\\x0B\\x0C\\x20\\xA0\\u{FEFF}\\r\\n\\u{2028}\\u{2029}\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]";
const JS_NON_WHITESPACE_CLASS: &str = "[^\\t\\x0B\\x0C\\x20\\xA0\\u{FEFF}\\r\\n\\u{2028}\\u{2029}\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]";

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
                    } else if next == 's' {
                        out.push_str(JS_WHITESPACE_CLASS_BODY);
                        after_shorthand = true;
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
                    } else if next == 's' {
                        out.push_str(JS_WHITESPACE_CLASS);
                        i += 2;
                    } else if next == 'S' {
                        out.push_str(JS_NON_WHITESPACE_CLASS);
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
                    } else if i + 3 < chars.len()
                        && chars[i + 1] == '\\'
                        && chars[i + 2] == 'S'
                        && chars[i + 3] == ']'
                    {
                        out.push_str(JS_NON_WHITESPACE_CLASS);
                        i += 4;
                    } else if i + 4 < chars.len()
                        && chars[i + 1] == '^'
                        && chars[i + 2] == '\\'
                        && chars[i + 3] == 'S'
                        && chars[i + 4] == ']'
                    {
                        out.push_str(JS_WHITESPACE_CLASS);
                        i += 5;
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

fn is_valid_unicode_prop_chars(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn push_prop_escape(out: &mut String, negated: bool, name: &str) {
    out.push_str(if negated { "\\P{" } else { "\\p{" });
    out.push_str(name);
    out.push('}');
}

fn canonical_general_category(name: &str) -> Option<&'static str> {
    match name {
        "Cased_Letter" | "LC" => Some("LC"),
        "Close_Punctuation" | "Pe" => Some("Pe"),
        "Connector_Punctuation" | "Pc" => Some("Pc"),
        "Control" | "Cc" | "cntrl" => Some("Cc"),
        "Currency_Symbol" | "Sc" => Some("Sc"),
        "Dash_Punctuation" | "Pd" => Some("Pd"),
        "Decimal_Number" | "Nd" | "digit" => Some("Nd"),
        "Enclosing_Mark" | "Me" => Some("Me"),
        "Final_Punctuation" | "Pf" => Some("Pf"),
        "Format" | "Cf" => Some("Cf"),
        "Initial_Punctuation" | "Pi" => Some("Pi"),
        "Letter" | "L" => Some("L"),
        "Letter_Number" | "Nl" => Some("Nl"),
        "Line_Separator" | "Zl" => Some("Zl"),
        "Lowercase_Letter" | "Ll" => Some("Ll"),
        "Mark" | "M" | "Combining_Mark" => Some("M"),
        "Math_Symbol" | "Sm" => Some("Sm"),
        "Modifier_Letter" | "Lm" => Some("Lm"),
        "Modifier_Symbol" | "Sk" => Some("Sk"),
        "Nonspacing_Mark" | "Mn" => Some("Mn"),
        "Number" | "N" => Some("N"),
        "Open_Punctuation" | "Ps" => Some("Ps"),
        "Other" | "C" => Some("C"),
        "Other_Letter" | "Lo" => Some("Lo"),
        "Other_Number" | "No" => Some("No"),
        "Other_Punctuation" | "Po" => Some("Po"),
        "Other_Symbol" | "So" => Some("So"),
        "Paragraph_Separator" | "Zp" => Some("Zp"),
        "Private_Use" | "Co" => Some("Co"),
        "Punctuation" | "P" | "punct" => Some("P"),
        "Separator" | "Z" => Some("Z"),
        "Space_Separator" | "Zs" => Some("Zs"),
        "Spacing_Mark" | "Mc" => Some("Mc"),
        "Surrogate" | "Cs" => Some("Cs"),
        "Symbol" | "S" => Some("S"),
        "Titlecase_Letter" | "Lt" => Some("Lt"),
        "Unassigned" | "Cn" => Some("Cn"),
        "Uppercase_Letter" | "Lu" => Some("Lu"),
        _ => None,
    }
}

fn canonical_script(name: &str) -> Option<&'static str> {
    match name {
        "Adlam" | "Adlm" => Some("Adlam"),
        "Ahom" => Some("Ahom"),
        "Anatolian_Hieroglyphs" | "Hluw" => Some("Anatolian_Hieroglyphs"),
        "Arabic" | "Arab" => Some("Arabic"),
        "Armenian" | "Armn" => Some("Armenian"),
        "Avestan" | "Avst" => Some("Avestan"),
        "Balinese" | "Bali" => Some("Balinese"),
        "Bamum" | "Bamu" => Some("Bamum"),
        "Bassa_Vah" | "Bass" => Some("Bassa_Vah"),
        "Batak" | "Batk" => Some("Batak"),
        "Bengali" | "Beng" => Some("Bengali"),
        "Beria_Erfe" | "Berf" => Some("Beria_Erfe"),
        "Bhaiksuki" | "Bhks" => Some("Bhaiksuki"),
        "Bopomofo" | "Bopo" => Some("Bopomofo"),
        "Brahmi" | "Brah" => Some("Brahmi"),
        "Braille" | "Brai" => Some("Braille"),
        "Buginese" | "Bugi" => Some("Buginese"),
        "Buhid" | "Buhd" => Some("Buhid"),
        "Canadian_Aboriginal" | "Cans" => Some("Canadian_Aboriginal"),
        "Carian" | "Cari" => Some("Carian"),
        "Caucasian_Albanian" | "Aghb" => Some("Caucasian_Albanian"),
        "Chakma" | "Cakm" => Some("Chakma"),
        "Cham" => Some("Cham"),
        "Cherokee" | "Cher" => Some("Cherokee"),
        "Chorasmian" | "Chrs" => Some("Chorasmian"),
        "Common" | "Zyyy" => Some("Common"),
        "Coptic" | "Copt" | "Qaac" => Some("Coptic"),
        "Cuneiform" | "Xsux" => Some("Cuneiform"),
        "Cypriot" | "Cprt" => Some("Cypriot"),
        "Cypro_Minoan" | "Cpmn" => Some("Cypro_Minoan"),
        "Cyrillic" | "Cyrl" => Some("Cyrillic"),
        "Deseret" | "Dsrt" => Some("Deseret"),
        "Devanagari" | "Deva" => Some("Devanagari"),
        "Dives_Akuru" | "Diak" => Some("Dives_Akuru"),
        "Dogra" | "Dogr" => Some("Dogra"),
        "Duployan" | "Dupl" => Some("Duployan"),
        "Egyptian_Hieroglyphs" | "Egyp" => Some("Egyptian_Hieroglyphs"),
        "Elbasan" | "Elba" => Some("Elbasan"),
        "Elymaic" | "Elym" => Some("Elymaic"),
        "Ethiopic" | "Ethi" => Some("Ethiopic"),
        "Garay" | "Gara" => Some("Garay"),
        "Georgian" | "Geor" => Some("Georgian"),
        "Glagolitic" | "Glag" => Some("Glagolitic"),
        "Gothic" | "Goth" => Some("Gothic"),
        "Grantha" | "Gran" => Some("Grantha"),
        "Greek" | "Grek" => Some("Greek"),
        "Gujarati" | "Gujr" => Some("Gujarati"),
        "Gunjala_Gondi" | "Gong" => Some("Gunjala_Gondi"),
        "Gurmukhi" | "Guru" => Some("Gurmukhi"),
        "Gurung_Khema" | "Gukh" => Some("Gurung_Khema"),
        "Han" | "Hani" => Some("Han"),
        "Hangul" | "Hang" => Some("Hangul"),
        "Hanifi_Rohingya" | "Rohg" => Some("Hanifi_Rohingya"),
        "Hanunoo" | "Hano" => Some("Hanunoo"),
        "Hatran" | "Hatr" => Some("Hatran"),
        "Hebrew" | "Hebr" => Some("Hebrew"),
        "Hiragana" | "Hira" => Some("Hiragana"),
        "Imperial_Aramaic" | "Armi" => Some("Imperial_Aramaic"),
        "Inherited" | "Zinh" | "Qaai" => Some("Inherited"),
        "Inscriptional_Pahlavi" | "Phli" => Some("Inscriptional_Pahlavi"),
        "Inscriptional_Parthian" | "Prti" => Some("Inscriptional_Parthian"),
        "Javanese" | "Java" => Some("Javanese"),
        "Kaithi" | "Kthi" => Some("Kaithi"),
        "Kannada" | "Knda" => Some("Kannada"),
        "Katakana" | "Kana" => Some("Katakana"),
        "Kawi" => Some("Kawi"),
        "Kayah_Li" | "Kali" => Some("Kayah_Li"),
        "Kharoshthi" | "Khar" => Some("Kharoshthi"),
        "Khitan_Small_Script" | "Kits" => Some("Khitan_Small_Script"),
        "Khmer" | "Khmr" => Some("Khmer"),
        "Khojki" | "Khoj" => Some("Khojki"),
        "Khudawadi" | "Sind" => Some("Khudawadi"),
        "Kirat_Rai" | "Krai" => Some("Kirat_Rai"),
        "Lao" | "Laoo" => Some("Lao"),
        "Latin" | "Latn" => Some("Latin"),
        "Lepcha" | "Lepc" => Some("Lepcha"),
        "Limbu" | "Limb" => Some("Limbu"),
        "Linear_A" | "Lina" => Some("Linear_A"),
        "Linear_B" | "Linb" => Some("Linear_B"),
        "Lisu" => Some("Lisu"),
        "Lycian" | "Lyci" => Some("Lycian"),
        "Lydian" | "Lydi" => Some("Lydian"),
        "Mahajani" | "Mahj" => Some("Mahajani"),
        "Makasar" | "Maka" => Some("Makasar"),
        "Malayalam" | "Mlym" => Some("Malayalam"),
        "Mandaic" | "Mand" => Some("Mandaic"),
        "Manichaean" | "Mani" => Some("Manichaean"),
        "Marchen" | "Marc" => Some("Marchen"),
        "Masaram_Gondi" | "Gonm" => Some("Masaram_Gondi"),
        "Medefaidrin" | "Medf" => Some("Medefaidrin"),
        "Meetei_Mayek" | "Mtei" => Some("Meetei_Mayek"),
        "Mende_Kikakui" | "Mend" => Some("Mende_Kikakui"),
        "Meroitic_Cursive" | "Merc" => Some("Meroitic_Cursive"),
        "Meroitic_Hieroglyphs" | "Mero" => Some("Meroitic_Hieroglyphs"),
        "Miao" | "Plrd" => Some("Miao"),
        "Modi" => Some("Modi"),
        "Mongolian" | "Mong" => Some("Mongolian"),
        "Mro" | "Mroo" => Some("Mro"),
        "Multani" | "Mult" => Some("Multani"),
        "Myanmar" | "Mymr" => Some("Myanmar"),
        "Nabataean" | "Nbat" => Some("Nabataean"),
        "Nag_Mundari" | "Nagm" => Some("Nag_Mundari"),
        "Nandinagari" | "Nand" => Some("Nandinagari"),
        "New_Tai_Lue" | "Talu" => Some("New_Tai_Lue"),
        "Newa" => Some("Newa"),
        "Nko" | "Nkoo" => Some("Nko"),
        "Nushu" | "Nshu" => Some("Nushu"),
        "Nyiakeng_Puachue_Hmong" | "Hmnp" => Some("Nyiakeng_Puachue_Hmong"),
        "Ogham" | "Ogam" => Some("Ogham"),
        "Ol_Chiki" | "Olck" => Some("Ol_Chiki"),
        "Ol_Onal" | "Onao" => Some("Ol_Onal"),
        "Old_Hungarian" | "Hung" => Some("Old_Hungarian"),
        "Old_Italic" | "Ital" => Some("Old_Italic"),
        "Old_North_Arabian" | "Narb" => Some("Old_North_Arabian"),
        "Old_Permic" | "Perm" => Some("Old_Permic"),
        "Old_Persian" | "Xpeo" => Some("Old_Persian"),
        "Old_Sogdian" | "Sogo" => Some("Old_Sogdian"),
        "Old_South_Arabian" | "Sarb" => Some("Old_South_Arabian"),
        "Old_Turkic" | "Orkh" => Some("Old_Turkic"),
        "Old_Uyghur" | "Ougr" => Some("Old_Uyghur"),
        "Oriya" | "Orya" => Some("Oriya"),
        "Osage" | "Osge" => Some("Osage"),
        "Osmanya" | "Osma" => Some("Osmanya"),
        "Pahawh_Hmong" | "Hmng" => Some("Pahawh_Hmong"),
        "Palmyrene" | "Palm" => Some("Palmyrene"),
        "Pau_Cin_Hau" | "Pauc" => Some("Pau_Cin_Hau"),
        "Phags_Pa" | "Phag" => Some("Phags_Pa"),
        "Phoenician" | "Phnx" => Some("Phoenician"),
        "Psalter_Pahlavi" | "Phlp" => Some("Psalter_Pahlavi"),
        "Rejang" | "Rjng" => Some("Rejang"),
        "Runic" | "Runr" => Some("Runic"),
        "Samaritan" | "Samr" => Some("Samaritan"),
        "Saurashtra" | "Saur" => Some("Saurashtra"),
        "Sharada" | "Shrd" => Some("Sharada"),
        "Shavian" | "Shaw" => Some("Shavian"),
        "Siddham" | "Sidd" => Some("Siddham"),
        "Sidetic" | "Sidt" => Some("Sidetic"),
        "SignWriting" | "Sgnw" => Some("SignWriting"),
        "Sinhala" | "Sinh" => Some("Sinhala"),
        "Sogdian" | "Sogd" => Some("Sogdian"),
        "Sora_Sompeng" | "Sora" => Some("Sora_Sompeng"),
        "Soyombo" | "Soyo" => Some("Soyombo"),
        "Sundanese" | "Sund" => Some("Sundanese"),
        "Sunuwar" | "Sunu" => Some("Sunuwar"),
        "Syloti_Nagri" | "Sylo" => Some("Syloti_Nagri"),
        "Syriac" | "Syrc" => Some("Syriac"),
        "Tagalog" | "Tglg" => Some("Tagalog"),
        "Tagbanwa" | "Tagb" => Some("Tagbanwa"),
        "Tai_Le" | "Tale" => Some("Tai_Le"),
        "Tai_Tham" | "Lana" => Some("Tai_Tham"),
        "Tai_Viet" | "Tavt" => Some("Tai_Viet"),
        "Tai_Yo" | "Tayo" => Some("Tai_Yo"),
        "Takri" | "Takr" => Some("Takri"),
        "Tamil" | "Taml" => Some("Tamil"),
        "Tangsa" | "Tnsa" => Some("Tangsa"),
        "Tangut" | "Tang" => Some("Tangut"),
        "Telugu" | "Telu" => Some("Telugu"),
        "Thaana" | "Thaa" => Some("Thaana"),
        "Thai" => Some("Thai"),
        "Tibetan" | "Tibt" => Some("Tibetan"),
        "Tifinagh" | "Tfng" => Some("Tifinagh"),
        "Tirhuta" | "Tirh" => Some("Tirhuta"),
        "Todhri" | "Todr" => Some("Todhri"),
        "Tolong_Siki" | "Tols" => Some("Tolong_Siki"),
        "Toto" => Some("Toto"),
        "Tulu_Tigalari" | "Tutg" => Some("Tulu_Tigalari"),
        "Ugaritic" | "Ugar" => Some("Ugaritic"),
        "Vai" | "Vaii" => Some("Vai"),
        "Vithkuqi" | "Vith" => Some("Vithkuqi"),
        "Wancho" | "Wcho" => Some("Wancho"),
        "Warang_Citi" | "Wara" => Some("Warang_Citi"),
        "Yezidi" | "Yezi" => Some("Yezidi"),
        "Yi" | "Yiii" => Some("Yi"),
        "Zanabazar_Square" | "Zanb" => Some("Zanabazar_Square"),
        _ => None,
    }
}

fn format_unicode_property_escape(
    expr: &str,
    negated: bool,
    in_class: bool,
    out: &mut String,
) -> EcmaResult<()> {
    if expr.is_empty() {
        return Err(EcmaError::SyntaxError(
            "Invalid RegExp: empty Unicode property escape".into(),
        ));
    }
    if let Some((prop, val)) = expr.split_once('=') {
        if val.contains('=')
            || !is_valid_unicode_prop_chars(prop)
            || !is_valid_unicode_prop_chars(val)
        {
            return Err(EcmaError::SyntaxError(format!(
                "Invalid RegExp: invalid Unicode property escape '{expr}'"
            )));
        }
        match prop {
            "General_Category" | "gc" => {
                let Some(gc) = canonical_general_category(val) else {
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: invalid General_Category value '{val}'"
                    )));
                };
                push_prop_escape(out, negated, gc);
                return Ok(());
            }
            "Script" | "sc" | "Script_Extensions" | "scx" => {
                if matches!(val, "Unknown" | "Zzzz") {
                    match (negated, in_class) {
                        (false, false) => out.push_str(r"[\p{Cn}\p{Co}\p{Cs}]"),
                        (false, true) => out.push_str(r"\p{Cn}\p{Co}\p{Cs}"),
                        (true, false) => out.push_str(r"[^\p{Cn}\p{Co}\p{Cs}]"),
                        (true, true) => {
                            return Err(EcmaError::SyntaxError(format!(
                                "Invalid RegExp: unsupported negated Unicode property '{expr}' in character class"
                            )));
                        }
                    }
                    return Ok(());
                }
                let Some(sc) = canonical_script(val) else {
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: invalid Script value '{val}'"
                    )));
                };
                push_prop_escape(out, negated, sc);
                return Ok(());
            }
            _ => {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid RegExp: invalid or unsupported Unicode property '{prop}={val}'"
                )));
            }
        }
    }

    if !is_valid_unicode_prop_chars(expr) {
        return Err(EcmaError::SyntaxError(format!(
            "Invalid RegExp: invalid Unicode property escape '{expr}'"
        )));
    }
    if let Some(gc) = canonical_general_category(expr) {
        push_prop_escape(out, negated, gc);
        return Ok(());
    }
    let direct = match expr {
        "ASCII_Hex_Digit" | "AHex" => Some("ASCII_Hex_Digit"),
        "Alphabetic" | "Alpha" => Some("Alphabetic"),
        "Emoji" => Some("Emoji"),
        "Emoji_Presentation" | "EPres" => Some("Emoji_Presentation"),
        "Extended_Pictographic" | "ExtPict" => Some("Extended_Pictographic"),
        "Hex_Digit" | "Hex" => Some("Hex_Digit"),
        "ID_Continue" | "IDC" => Some("ID_Continue"),
        "ID_Start" | "IDS" => Some("ID_Start"),
        "Lowercase" | "Lower" => Some("Lowercase"),
        "Pattern_Syntax" | "Pat_Syn" => Some("Pattern_Syntax"),
        "Pattern_White_Space" | "Pat_WS" => Some("Pattern_White_Space"),
        "Uppercase" | "Upper" => Some("Uppercase"),
        "White_Space" | "space" => Some("White_Space"),
        "XID_Continue" | "XIDC" => Some("XID_Continue"),
        "XID_Start" | "XIDS" => Some("XID_Start"),
        _ => None,
    };
    if let Some(name) = direct {
        push_prop_escape(out, negated, name);
        return Ok(());
    }
    match expr {
        "Assigned" => {
            push_prop_escape(out, !negated, "Cn");
            Ok(())
        }
        "ASCII" => {
            let rep = match (negated, in_class) {
                (false, false) => r"[\x00-\x7F]",
                (false, true) => r"\x00-\x7F",
                (true, false) => r"[^\x00-\x7F]",
                (true, true) => r"\u{80}-\u{10FFFF}",
            };
            out.push_str(rep);
            Ok(())
        }
        "Any" => {
            let rep = match (negated, in_class) {
                (false, false) => r"[\u{0000}-\u{10FFFF}]",
                (false, true) => r"\u{0000}-\u{10FFFF}",
                (true, false) => r"(?:[^\u{0000}-\u{10FFFF}])",
                (true, true) => "",
            };
            out.push_str(rep);
            Ok(())
        }
        "Emoji_Modifier" | "EMod" => {
            let rep = match (negated, in_class) {
                (false, false) => r"[\u{1F3FB}-\u{1F3FF}]",
                (false, true) => r"\u{1F3FB}-\u{1F3FF}",
                (true, false) => r"[^\u{1F3FB}-\u{1F3FF}]",
                (true, true) => r"\u{0000}-\u{1F3FA}\u{1F400}-\u{10FFFF}",
            };
            out.push_str(rep);
            Ok(())
        }
        _ => {
            let inline_class = match expr {
                "Bidi_Control" | "Bidi_C" => {
                    Some(r"\u{61C}\u{200E}-\u{200F}\u{202A}-\u{202E}\u{2066}-\u{2069}")
                }
                "Bidi_Mirrored" | "Bidi_M" => Some(concat!(
                    r"\u{28}-\u{29}\u{3C}\u{3E}\u{5B}\u{5D}\u{7B}\u{7D}\u{AB}\u{BB}\u{F3A}-\u{F3D}",
                    r"\u{169B}-\u{169C}\u{2039}-\u{203A}\u{2045}-\u{2046}\u{207D}-\u{207E}",
                    r"\u{208D}-\u{208E}\u{2140}\u{2201}-\u{2204}\u{2208}-\u{220D}\u{2211}",
                    r"\u{2215}-\u{2216}\u{221A}-\u{221D}\u{221F}-\u{2222}\u{2224}\u{2226}",
                    r"\u{222B}-\u{2233}\u{2239}\u{223B}-\u{224C}\u{2252}-\u{2255}\u{225F}-\u{2260}",
                    r"\u{2262}\u{2264}-\u{226B}\u{226D}-\u{228C}\u{228F}-\u{2292}\u{2298}",
                    r"\u{22A2}-\u{22A3}\u{22A6}-\u{22B8}\u{22BE}-\u{22BF}\u{22C9}-\u{22CD}",
                    r"\u{22D0}-\u{22D1}\u{22D6}-\u{22ED}\u{22F0}-\u{22FF}\u{2308}-\u{230B}",
                    r"\u{2320}-\u{2321}\u{2329}-\u{232A}\u{2768}-\u{2775}\u{27C0}\u{27C3}-\u{27C6}",
                    r"\u{27C8}-\u{27C9}\u{27CB}-\u{27CD}\u{27D3}-\u{27D6}\u{27DC}-\u{27DE}",
                    r"\u{27E2}-\u{27EF}\u{2983}-\u{2998}\u{299B}-\u{29A0}\u{29A2}-\u{29AF}\u{29B8}",
                    r"\u{29C0}-\u{29C5}\u{29C9}\u{29CE}-\u{29D2}\u{29D4}-\u{29D5}\u{29D8}-\u{29DC}",
                    r"\u{29E1}\u{29E3}-\u{29E5}\u{29E8}-\u{29E9}\u{29F4}-\u{29F9}\u{29FC}-\u{29FD}",
                    r"\u{2A0A}-\u{2A1C}\u{2A1E}-\u{2A21}\u{2A24}\u{2A26}\u{2A29}\u{2A2B}-\u{2A2E}",
                    r"\u{2A34}-\u{2A35}\u{2A3C}-\u{2A3E}\u{2A57}-\u{2A58}\u{2A64}-\u{2A65}",
                    r"\u{2A6A}-\u{2A6D}\u{2A6F}-\u{2A70}\u{2A73}-\u{2A74}\u{2A79}-\u{2AA3}",
                    r"\u{2AA6}-\u{2AAD}\u{2AAF}-\u{2AD6}\u{2ADC}\u{2ADE}\u{2AE2}-\u{2AE6}",
                    r"\u{2AEC}-\u{2AEE}\u{2AF3}\u{2AF7}-\u{2AFB}\u{2AFD}\u{2BFE}\u{2E02}-\u{2E05}",
                    r"\u{2E09}-\u{2E0A}\u{2E0C}-\u{2E0D}\u{2E1C}-\u{2E1D}\u{2E20}-\u{2E29}",
                    r"\u{2E55}-\u{2E5C}\u{3008}-\u{3011}\u{3014}-\u{301B}\u{FE59}-\u{FE5E}",
                    r"\u{FE64}-\u{FE65}\u{FF08}-\u{FF09}\u{FF1C}\u{FF1E}\u{FF3B}\u{FF3D}\u{FF5B}",
                    r"\u{FF5D}\u{FF5F}-\u{FF60}\u{FF62}-\u{FF63}\u{1D6DB}\u{1D715}\u{1D74F}",
                    r"\u{1D789}\u{1D7C3}",
                )),
                "Cased" => Some(concat!(
                    r"\u{41}-\u{5A}\u{61}-\u{7A}\u{AA}\u{B5}\u{BA}\u{C0}-\u{D6}\u{D8}-\u{F6}",
                    r"\u{F8}-\u{1BA}\u{1BC}-\u{1BF}\u{1C4}-\u{293}\u{296}-\u{2B8}\u{2C0}-\u{2C1}",
                    r"\u{2E0}-\u{2E4}\u{345}\u{370}-\u{373}\u{376}-\u{377}\u{37A}-\u{37D}\u{37F}",
                    r"\u{386}\u{388}-\u{38A}\u{38C}\u{38E}-\u{3A1}\u{3A3}-\u{3F5}\u{3F7}-\u{481}",
                    r"\u{48A}-\u{52F}\u{531}-\u{556}\u{560}-\u{588}\u{10A0}-\u{10C5}\u{10C7}",
                    r"\u{10CD}\u{10D0}-\u{10FA}\u{10FC}-\u{10FF}\u{13A0}-\u{13F5}\u{13F8}-\u{13FD}",
                    r"\u{1C80}-\u{1C8A}\u{1C90}-\u{1CBA}\u{1CBD}-\u{1CBF}\u{1D00}-\u{1DBF}",
                    r"\u{1E00}-\u{1F15}\u{1F18}-\u{1F1D}\u{1F20}-\u{1F45}\u{1F48}-\u{1F4D}",
                    r"\u{1F50}-\u{1F57}\u{1F59}\u{1F5B}\u{1F5D}\u{1F5F}-\u{1F7D}\u{1F80}-\u{1FB4}",
                    r"\u{1FB6}-\u{1FBC}\u{1FBE}\u{1FC2}-\u{1FC4}\u{1FC6}-\u{1FCC}\u{1FD0}-\u{1FD3}",
                    r"\u{1FD6}-\u{1FDB}\u{1FE0}-\u{1FEC}\u{1FF2}-\u{1FF4}\u{1FF6}-\u{1FFC}\u{2071}",
                    r"\u{207F}\u{2090}-\u{209C}\u{2102}\u{2107}\u{210A}-\u{2113}\u{2115}",
                    r"\u{2119}-\u{211D}\u{2124}\u{2126}\u{2128}\u{212A}-\u{212D}\u{212F}-\u{2134}",
                    r"\u{2139}\u{213C}-\u{213F}\u{2145}-\u{2149}\u{214E}\u{2160}-\u{217F}",
                    r"\u{2183}-\u{2184}\u{24B6}-\u{24E9}\u{2C00}-\u{2CE4}\u{2CEB}-\u{2CEE}",
                    r"\u{2CF2}-\u{2CF3}\u{2D00}-\u{2D25}\u{2D27}\u{2D2D}\u{A640}-\u{A66D}",
                    r"\u{A680}-\u{A69D}\u{A722}-\u{A787}\u{A78B}-\u{A78E}\u{A790}-\u{A7DC}",
                    r"\u{A7F1}-\u{A7F6}\u{A7F8}-\u{A7FA}\u{AB30}-\u{AB5A}\u{AB5C}-\u{AB69}",
                    r"\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}\u{FB13}-\u{FB17}\u{FF21}-\u{FF3A}",
                    r"\u{FF41}-\u{FF5A}\u{10400}-\u{1044F}\u{104B0}-\u{104D3}\u{104D8}-\u{104FB}",
                    r"\u{10570}-\u{1057A}\u{1057C}-\u{1058A}\u{1058C}-\u{10592}\u{10594}-\u{10595}",
                    r"\u{10597}-\u{105A1}\u{105A3}-\u{105B1}\u{105B3}-\u{105B9}\u{105BB}-\u{105BC}",
                    r"\u{10780}\u{10783}-\u{10785}\u{10787}-\u{107B0}\u{107B2}-\u{107BA}",
                    r"\u{10C80}-\u{10CB2}\u{10CC0}-\u{10CF2}\u{10D50}-\u{10D65}\u{10D70}-\u{10D85}",
                    r"\u{118A0}-\u{118DF}\u{16E40}-\u{16E7F}\u{16EA0}-\u{16EB8}\u{16EBB}-\u{16ED3}",
                    r"\u{1D400}-\u{1D454}\u{1D456}-\u{1D49C}\u{1D49E}-\u{1D49F}\u{1D4A2}",
                    r"\u{1D4A5}-\u{1D4A6}\u{1D4A9}-\u{1D4AC}\u{1D4AE}-\u{1D4B9}\u{1D4BB}",
                    r"\u{1D4BD}-\u{1D4C3}\u{1D4C5}-\u{1D505}\u{1D507}-\u{1D50A}\u{1D50D}-\u{1D514}",
                    r"\u{1D516}-\u{1D51C}\u{1D51E}-\u{1D539}\u{1D53B}-\u{1D53E}\u{1D540}-\u{1D544}",
                    r"\u{1D546}\u{1D54A}-\u{1D550}\u{1D552}-\u{1D6A5}\u{1D6A8}-\u{1D6C0}",
                    r"\u{1D6C2}-\u{1D6DA}\u{1D6DC}-\u{1D6FA}\u{1D6FC}-\u{1D714}\u{1D716}-\u{1D734}",
                    r"\u{1D736}-\u{1D74E}\u{1D750}-\u{1D76E}\u{1D770}-\u{1D788}\u{1D78A}-\u{1D7A8}",
                    r"\u{1D7AA}-\u{1D7C2}\u{1D7C4}-\u{1D7CB}\u{1DF00}-\u{1DF09}\u{1DF0B}-\u{1DF1E}",
                    r"\u{1DF25}-\u{1DF2A}\u{1E030}-\u{1E06D}\u{1E900}-\u{1E943}\u{1F130}-\u{1F149}",
                    r"\u{1F150}-\u{1F169}\u{1F170}-\u{1F189}",
                )),
                "Changes_When_Casemapped" | "CWCM" => Some(concat!(
                    r"\u{41}-\u{5A}\u{61}-\u{7A}\u{B5}\u{C0}-\u{D6}\u{D8}-\u{F6}\u{F8}-\u{137}",
                    r"\u{139}-\u{18C}\u{18E}-\u{1A9}\u{1AC}-\u{1B9}\u{1BC}-\u{1BD}\u{1BF}",
                    r"\u{1C4}-\u{220}\u{222}-\u{233}\u{23A}-\u{254}\u{256}-\u{257}\u{259}",
                    r"\u{25B}-\u{25C}\u{260}-\u{261}\u{263}-\u{266}\u{268}-\u{26C}\u{26F}",
                    r"\u{271}-\u{272}\u{275}\u{27D}\u{280}\u{282}-\u{283}\u{287}-\u{28C}\u{292}",
                    r"\u{29D}-\u{29E}\u{345}\u{370}-\u{373}\u{376}-\u{377}\u{37B}-\u{37D}\u{37F}",
                    r"\u{386}\u{388}-\u{38A}\u{38C}\u{38E}-\u{3A1}\u{3A3}-\u{3D1}\u{3D5}-\u{3F5}",
                    r"\u{3F7}-\u{3FB}\u{3FD}-\u{481}\u{48A}-\u{52F}\u{531}-\u{556}\u{561}-\u{587}",
                    r"\u{10A0}-\u{10C5}\u{10C7}\u{10CD}\u{10D0}-\u{10FA}\u{10FD}-\u{10FF}",
                    r"\u{13A0}-\u{13F5}\u{13F8}-\u{13FD}\u{1C80}-\u{1C8A}\u{1C90}-\u{1CBA}",
                    r"\u{1CBD}-\u{1CBF}\u{1D79}\u{1D7D}\u{1D8E}\u{1E00}-\u{1E9B}\u{1E9E}",
                    r"\u{1EA0}-\u{1F15}\u{1F18}-\u{1F1D}\u{1F20}-\u{1F45}\u{1F48}-\u{1F4D}",
                    r"\u{1F50}-\u{1F57}\u{1F59}\u{1F5B}\u{1F5D}\u{1F5F}-\u{1F7D}\u{1F80}-\u{1FB4}",
                    r"\u{1FB6}-\u{1FBC}\u{1FBE}\u{1FC2}-\u{1FC4}\u{1FC6}-\u{1FCC}\u{1FD0}-\u{1FD3}",
                    r"\u{1FD6}-\u{1FDB}\u{1FE0}-\u{1FEC}\u{1FF2}-\u{1FF4}\u{1FF6}-\u{1FFC}\u{2126}",
                    r"\u{212A}-\u{212B}\u{2132}\u{214E}\u{2160}-\u{217F}\u{2183}-\u{2184}",
                    r"\u{24B6}-\u{24E9}\u{2C00}-\u{2C70}\u{2C72}-\u{2C73}\u{2C75}-\u{2C76}",
                    r"\u{2C7E}-\u{2CE3}\u{2CEB}-\u{2CEE}\u{2CF2}-\u{2CF3}\u{2D00}-\u{2D25}\u{2D27}",
                    r"\u{2D2D}\u{A640}-\u{A66D}\u{A680}-\u{A69B}\u{A722}-\u{A72F}\u{A732}-\u{A76F}",
                    r"\u{A779}-\u{A787}\u{A78B}-\u{A78D}\u{A790}-\u{A794}\u{A796}-\u{A7AE}",
                    r"\u{A7B0}-\u{A7DC}\u{A7F5}-\u{A7F6}\u{AB53}\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}",
                    r"\u{FB13}-\u{FB17}\u{FF21}-\u{FF3A}\u{FF41}-\u{FF5A}\u{10400}-\u{1044F}",
                    r"\u{104B0}-\u{104D3}\u{104D8}-\u{104FB}\u{10570}-\u{1057A}\u{1057C}-\u{1058A}",
                    r"\u{1058C}-\u{10592}\u{10594}-\u{10595}\u{10597}-\u{105A1}\u{105A3}-\u{105B1}",
                    r"\u{105B3}-\u{105B9}\u{105BB}-\u{105BC}\u{10C80}-\u{10CB2}\u{10CC0}-\u{10CF2}",
                    r"\u{10D50}-\u{10D65}\u{10D70}-\u{10D85}\u{118A0}-\u{118DF}\u{16E40}-\u{16E7F}",
                    r"\u{16EA0}-\u{16EB8}\u{16EBB}-\u{16ED3}\u{1E900}-\u{1E943}",
                )),
                "Diacritic" | "Dia" => Some(concat!(
                    r"\u{5E}\u{60}\u{A8}\u{AF}\u{B4}\u{B7}-\u{B8}\u{2B0}-\u{34E}\u{350}-\u{357}",
                    r"\u{35D}-\u{362}\u{374}-\u{375}\u{37A}\u{384}-\u{385}\u{483}-\u{487}\u{559}",
                    r"\u{591}-\u{5BD}\u{5BF}\u{5C1}-\u{5C2}\u{5C4}-\u{5C5}\u{5C7}\u{64B}-\u{652}",
                    r"\u{657}-\u{658}\u{6DF}-\u{6E0}\u{6E5}-\u{6E6}\u{6EA}-\u{6EC}\u{730}-\u{74A}",
                    r"\u{7A6}-\u{7B0}\u{7EB}-\u{7F5}\u{818}-\u{819}\u{898}-\u{89F}\u{8C9}-\u{8D2}",
                    r"\u{8E3}-\u{8FE}\u{93C}\u{94D}\u{951}-\u{954}\u{971}\u{9BC}\u{9CD}\u{A3C}",
                    r"\u{A4D}\u{ABC}\u{ACD}\u{AFD}-\u{AFF}\u{B3C}\u{B4D}\u{B55}\u{BCD}\u{C3C}",
                    r"\u{C4D}\u{CBC}\u{CCD}\u{D3B}-\u{D3C}\u{D4D}\u{DCA}\u{E3A}\u{E47}-\u{E4C}",
                    r"\u{E4E}\u{EBA}\u{EC8}-\u{ECC}\u{F18}-\u{F19}\u{F35}\u{F37}\u{F39}",
                    r"\u{F3E}-\u{F3F}\u{F82}-\u{F84}\u{F86}-\u{F87}\u{FC6}\u{1037}",
                    r"\u{1039}-\u{103A}\u{1063}-\u{1064}\u{1069}-\u{106D}\u{1087}-\u{108D}\u{108F}",
                    r"\u{109A}-\u{109B}\u{135D}-\u{135F}\u{1714}-\u{1715}\u{1734}\u{17C9}-\u{17D3}",
                    r"\u{17DD}\u{1939}-\u{193B}\u{1A60}\u{1A75}-\u{1A7C}\u{1A7F}\u{1AB0}-\u{1ABE}",
                    r"\u{1AC1}-\u{1ACB}\u{1ACF}-\u{1ADD}\u{1AE0}-\u{1AEB}\u{1B34}\u{1B44}",
                    r"\u{1B6B}-\u{1B73}\u{1BAA}-\u{1BAB}\u{1BE6}\u{1BF2}-\u{1BF3}\u{1C36}-\u{1C37}",
                    r"\u{1C78}-\u{1C7D}\u{1CD0}-\u{1CE8}\u{1CED}\u{1CF4}\u{1CF7}-\u{1CF9}",
                    r"\u{1D2C}-\u{1D6A}\u{1D9B}-\u{1DBE}\u{1DC4}-\u{1DCF}\u{1DF5}-\u{1DFF}\u{1FBD}",
                    r"\u{1FBF}-\u{1FC1}\u{1FCD}-\u{1FCF}\u{1FDD}-\u{1FDF}\u{1FED}-\u{1FEF}",
                    r"\u{1FFD}-\u{1FFE}\u{2CEF}-\u{2CF1}\u{2E2F}\u{302A}-\u{302F}\u{3099}-\u{309C}",
                    r"\u{30FC}\u{A66F}\u{A67C}-\u{A67D}\u{A67F}\u{A69C}-\u{A69D}\u{A6F0}-\u{A6F1}",
                    r"\u{A700}-\u{A721}\u{A788}-\u{A78A}\u{A7F1}\u{A7F8}-\u{A7F9}\u{A806}\u{A82C}",
                    r"\u{A8C4}\u{A8E0}-\u{A8F1}\u{A92B}-\u{A92E}\u{A953}\u{A9B3}\u{A9C0}\u{A9E5}",
                    r"\u{AA7B}-\u{AA7D}\u{AABF}-\u{AAC2}\u{AAF6}\u{AB5B}-\u{AB5F}\u{AB69}-\u{AB6B}",
                    r"\u{ABEC}-\u{ABED}\u{FB1E}\u{FE20}-\u{FE2F}\u{FF3E}\u{FF40}\u{FF70}",
                    r"\u{FF9E}-\u{FF9F}\u{FFE3}\u{102E0}\u{10780}-\u{10785}\u{10787}-\u{107B0}",
                    r"\u{107B2}-\u{107BA}\u{10A38}-\u{10A3A}\u{10A3F}\u{10AE5}-\u{10AE6}",
                    r"\u{10D22}-\u{10D27}\u{10D4E}\u{10D69}-\u{10D6D}\u{10EFA}\u{10EFD}-\u{10EFF}",
                    r"\u{10F46}-\u{10F50}\u{10F82}-\u{10F85}\u{11046}\u{11070}\u{110B9}-\u{110BA}",
                    r"\u{11133}-\u{11134}\u{11173}\u{111C0}\u{111CA}-\u{111CC}\u{11235}-\u{11236}",
                    r"\u{112E9}-\u{112EA}\u{1133B}-\u{1133C}\u{1134D}\u{11366}-\u{1136C}",
                    r"\u{11370}-\u{11374}\u{113CE}-\u{113D0}\u{113D2}-\u{113D3}\u{113E1}-\u{113E2}",
                    r"\u{11442}\u{11446}\u{114C2}-\u{114C3}\u{115BF}-\u{115C0}\u{1163F}",
                    r"\u{116B6}-\u{116B7}\u{1172B}\u{11839}-\u{1183A}\u{1193D}-\u{1193E}\u{11943}",
                    r"\u{119E0}\u{11A34}\u{11A47}\u{11A99}\u{11C3F}\u{11D42}\u{11D44}-\u{11D45}",
                    r"\u{11D97}\u{11DD9}\u{11F41}-\u{11F42}\u{11F5A}\u{13447}-\u{13455}\u{1612F}",
                    r"\u{16AF0}-\u{16AF4}\u{16B30}-\u{16B36}\u{16D6B}-\u{16D6C}\u{16F8F}-\u{16F9F}",
                    r"\u{16FF0}-\u{16FF1}\u{1AFF0}-\u{1AFF3}\u{1AFF5}-\u{1AFFB}\u{1AFFD}-\u{1AFFE}",
                    r"\u{1CF00}-\u{1CF2D}\u{1CF30}-\u{1CF46}\u{1D167}-\u{1D169}\u{1D16D}-\u{1D172}",
                    r"\u{1D17B}-\u{1D182}\u{1D185}-\u{1D18B}\u{1D1AA}-\u{1D1AD}\u{1E030}-\u{1E06D}",
                    r"\u{1E130}-\u{1E136}\u{1E2AE}\u{1E2EC}-\u{1E2EF}\u{1E5EE}-\u{1E5EF}",
                    r"\u{1E8D0}-\u{1E8D6}\u{1E944}-\u{1E946}\u{1E948}-\u{1E94A}",
                )),
                "Emoji_Modifier_Base" | "EBase" => Some(concat!(
                    r"\u{261D}\u{26F9}\u{270A}-\u{270D}\u{1F385}\u{1F3C2}-\u{1F3C4}\u{1F3C7}",
                    r"\u{1F3CA}-\u{1F3CC}\u{1F442}-\u{1F443}\u{1F446}-\u{1F450}\u{1F466}-\u{1F478}",
                    r"\u{1F47C}\u{1F481}-\u{1F483}\u{1F485}-\u{1F487}\u{1F48F}\u{1F491}\u{1F4AA}",
                    r"\u{1F574}-\u{1F575}\u{1F57A}\u{1F590}\u{1F595}-\u{1F596}\u{1F645}-\u{1F647}",
                    r"\u{1F64B}-\u{1F64F}\u{1F6A3}\u{1F6B4}-\u{1F6B6}\u{1F6C0}\u{1F6CC}\u{1F90C}",
                    r"\u{1F90F}\u{1F918}-\u{1F91F}\u{1F926}\u{1F930}-\u{1F939}\u{1F93C}-\u{1F93E}",
                    r"\u{1F977}\u{1F9B5}-\u{1F9B6}\u{1F9B8}-\u{1F9B9}\u{1F9BB}\u{1F9CD}-\u{1F9CF}",
                    r"\u{1F9D1}-\u{1F9DD}\u{1FAC3}-\u{1FAC5}\u{1FAF0}-\u{1FAF8}",
                )),
                "Extender" | "Ext" => Some(concat!(
                    r"\u{B7}\u{2D0}-\u{2D1}\u{640}\u{7FA}\u{A71}\u{AFB}\u{B55}\u{E46}\u{EC6}",
                    r"\u{180A}\u{1843}\u{1AA7}\u{1C36}\u{1C7B}\u{3005}\u{3031}-\u{3035}",
                    r"\u{309D}-\u{309E}\u{30FC}-\u{30FE}\u{A015}\u{A60C}\u{A9CF}\u{A9E6}\u{AA70}",
                    r"\u{AADD}\u{AAF3}-\u{AAF4}\u{FF70}\u{10781}-\u{10782}\u{10D4E}\u{10D6A}",
                    r"\u{10D6F}\u{11237}\u{1135D}\u{113D2}-\u{113D3}\u{115C6}-\u{115C8}\u{11A98}",
                    r"\u{11DD9}\u{16B42}-\u{16B43}\u{16FE0}-\u{16FE1}\u{16FE3}\u{16FF2}-\u{16FF3}",
                    r"\u{1E13C}-\u{1E13D}\u{1E5EF}\u{1E944}-\u{1E946}",
                )),
                "Math" => Some(concat!(
                    r"\u{2B}\u{3C}-\u{3E}\u{5E}\u{7C}\u{7E}\u{AC}\u{B1}\u{D7}\u{F7}\u{3D0}-\u{3D2}",
                    r"\u{3D5}\u{3F0}-\u{3F1}\u{3F4}-\u{3F6}\u{606}-\u{608}\u{2016}",
                    r"\u{2032}-\u{2034}\u{2040}\u{2044}\u{2052}\u{2061}-\u{2064}\u{207A}-\u{207E}",
                    r"\u{208A}-\u{208E}\u{20D0}-\u{20DC}\u{20E1}\u{20E5}-\u{20E6}\u{20EB}-\u{20EF}",
                    r"\u{2102}\u{2107}\u{210A}-\u{2113}\u{2115}\u{2118}-\u{211D}\u{2124}",
                    r"\u{2128}-\u{2129}\u{212C}-\u{212D}\u{212F}-\u{2131}\u{2133}-\u{2138}",
                    r"\u{213C}-\u{2149}\u{214B}\u{2190}-\u{21A7}\u{21A9}-\u{21AE}\u{21B0}-\u{21B1}",
                    r"\u{21B6}-\u{21B7}\u{21BC}-\u{21DB}\u{21DD}\u{21E4}-\u{21E5}\u{21F4}-\u{22FF}",
                    r"\u{2308}-\u{230B}\u{2320}-\u{2321}\u{237C}\u{239B}-\u{23B5}\u{23B7}\u{23D0}",
                    r"\u{23DC}-\u{23E2}\u{25A0}-\u{25A1}\u{25AE}-\u{25B7}\u{25BC}-\u{25C1}",
                    r"\u{25C6}-\u{25C7}\u{25CA}-\u{25CB}\u{25CF}-\u{25D3}\u{25E2}\u{25E4}",
                    r"\u{25E7}-\u{25EC}\u{25F8}-\u{25FF}\u{2605}-\u{2606}\u{2640}\u{2642}",
                    r"\u{2660}-\u{2663}\u{266D}-\u{266F}\u{27C0}-\u{27FF}\u{2900}-\u{2AFF}",
                    r"\u{2B30}-\u{2B44}\u{2B47}-\u{2B4C}\u{FB29}\u{FE61}-\u{FE66}\u{FE68}\u{FF0B}",
                    r"\u{FF1C}-\u{FF1E}\u{FF3C}\u{FF3E}\u{FF5C}\u{FF5E}\u{FFE2}\u{FFE9}-\u{FFEC}",
                    r"\u{10D8E}-\u{10D8F}\u{1CEF0}\u{1D400}-\u{1D454}\u{1D456}-\u{1D49C}",
                    r"\u{1D49E}-\u{1D49F}\u{1D4A2}\u{1D4A5}-\u{1D4A6}\u{1D4A9}-\u{1D4AC}",
                    r"\u{1D4AE}-\u{1D4B9}\u{1D4BB}\u{1D4BD}-\u{1D4C3}\u{1D4C5}-\u{1D505}",
                    r"\u{1D507}-\u{1D50A}\u{1D50D}-\u{1D514}\u{1D516}-\u{1D51C}\u{1D51E}-\u{1D539}",
                    r"\u{1D53B}-\u{1D53E}\u{1D540}-\u{1D544}\u{1D546}\u{1D54A}-\u{1D550}",
                    r"\u{1D552}-\u{1D6A5}\u{1D6A8}-\u{1D7CB}\u{1D7CE}-\u{1D7FF}\u{1EE00}-\u{1EE03}",
                    r"\u{1EE05}-\u{1EE1F}\u{1EE21}-\u{1EE22}\u{1EE24}\u{1EE27}\u{1EE29}-\u{1EE32}",
                    r"\u{1EE34}-\u{1EE37}\u{1EE39}\u{1EE3B}\u{1EE42}\u{1EE47}\u{1EE49}\u{1EE4B}",
                    r"\u{1EE4D}-\u{1EE4F}\u{1EE51}-\u{1EE52}\u{1EE54}\u{1EE57}\u{1EE59}\u{1EE5B}",
                    r"\u{1EE5D}\u{1EE5F}\u{1EE61}-\u{1EE62}\u{1EE64}\u{1EE67}-\u{1EE6A}",
                    r"\u{1EE6C}-\u{1EE72}\u{1EE74}-\u{1EE77}\u{1EE79}-\u{1EE7C}\u{1EE7E}",
                    r"\u{1EE80}-\u{1EE89}\u{1EE8B}-\u{1EE9B}\u{1EEA1}-\u{1EEA3}\u{1EEA5}-\u{1EEA9}",
                    r"\u{1EEAB}-\u{1EEBB}\u{1EEF0}-\u{1EEF1}\u{1F8D0}-\u{1F8D8}",
                )),
                "Sentence_Terminal" | "STerm" => Some(concat!(
                    r"\u{21}\u{2E}\u{3F}\u{589}\u{61D}-\u{61F}\u{6D4}\u{700}-\u{702}\u{7F9}\u{837}",
                    r"\u{839}\u{83D}-\u{83E}\u{964}-\u{965}\u{104A}-\u{104B}\u{1362}",
                    r"\u{1367}-\u{1368}\u{166E}\u{1735}-\u{1736}\u{17D4}-\u{17D5}\u{1803}\u{1809}",
                    r"\u{1944}-\u{1945}\u{1AA8}-\u{1AAB}\u{1B4E}-\u{1B4F}\u{1B5A}-\u{1B5B}",
                    r"\u{1B5E}-\u{1B5F}\u{1B7D}-\u{1B7F}\u{1C3B}-\u{1C3C}\u{1C7E}-\u{1C7F}\u{2024}",
                    r"\u{203C}-\u{203D}\u{2047}-\u{2049}\u{2CF9}-\u{2CFB}\u{2E2E}\u{2E3C}",
                    r"\u{2E53}-\u{2E54}\u{3002}\u{A4FF}\u{A60E}-\u{A60F}\u{A6F3}\u{A6F7}",
                    r"\u{A876}-\u{A877}\u{A8CE}-\u{A8CF}\u{A92F}\u{A9C8}-\u{A9C9}\u{AA5D}-\u{AA5F}",
                    r"\u{AAF0}-\u{AAF1}\u{ABEB}\u{FE12}\u{FE15}-\u{FE16}\u{FE52}\u{FE56}-\u{FE57}",
                    r"\u{FF01}\u{FF0E}\u{FF1F}\u{FF61}\u{10A56}-\u{10A57}\u{10F55}-\u{10F59}",
                    r"\u{10F86}-\u{10F89}\u{11047}-\u{11048}\u{110BE}-\u{110C1}\u{11141}-\u{11143}",
                    r"\u{111C5}-\u{111C6}\u{111CD}\u{111DE}-\u{111DF}\u{11238}-\u{11239}",
                    r"\u{1123B}-\u{1123C}\u{112A9}\u{113D4}-\u{113D5}\u{1144B}-\u{1144C}",
                    r"\u{115C2}-\u{115C3}\u{115C9}-\u{115D7}\u{11641}-\u{11642}\u{1173C}-\u{1173E}",
                    r"\u{11944}\u{11946}\u{11A42}-\u{11A43}\u{11A9B}-\u{11A9C}\u{11C41}-\u{11C42}",
                    r"\u{11EF7}-\u{11EF8}\u{11F43}-\u{11F44}\u{16A6E}-\u{16A6F}\u{16AF5}",
                    r"\u{16B37}-\u{16B38}\u{16B44}\u{16D6E}-\u{16D6F}\u{16E98}\u{1BC9F}\u{1DA88}",
                )),
                "Soft_Dotted" | "SD" => Some(concat!(
                    r"\u{69}-\u{6A}\u{12F}\u{249}\u{268}\u{29D}\u{2B2}\u{3F3}\u{456}\u{458}",
                    r"\u{1D62}\u{1D96}\u{1DA4}\u{1DA8}\u{1E2D}\u{1ECB}\u{2071}\u{2148}-\u{2149}",
                    r"\u{2C7C}\u{1D422}-\u{1D423}\u{1D456}-\u{1D457}\u{1D48A}-\u{1D48B}",
                    r"\u{1D4BE}-\u{1D4BF}\u{1D4F2}-\u{1D4F3}\u{1D526}-\u{1D527}\u{1D55A}-\u{1D55B}",
                    r"\u{1D58E}-\u{1D58F}\u{1D5C2}-\u{1D5C3}\u{1D5F6}-\u{1D5F7}\u{1D62A}-\u{1D62B}",
                    r"\u{1D65E}-\u{1D65F}\u{1D692}-\u{1D693}\u{1DF1A}\u{1E04C}-\u{1E04D}\u{1E068}",
                )),
                "Terminal_Punctuation" | "Term" => Some(concat!(
                    r"\u{21}\u{2C}\u{2E}\u{3A}-\u{3B}\u{3F}\u{37E}\u{387}\u{589}\u{5C3}\u{60C}",
                    r"\u{61B}\u{61D}-\u{61F}\u{6D4}\u{700}-\u{70A}\u{70C}\u{7F8}-\u{7F9}",
                    r"\u{830}-\u{835}\u{837}-\u{83E}\u{85E}\u{964}-\u{965}\u{E5A}-\u{E5B}\u{F08}",
                    r"\u{F0D}-\u{F12}\u{104A}-\u{104B}\u{1361}-\u{1368}\u{166E}\u{16EB}-\u{16ED}",
                    r"\u{1735}-\u{1736}\u{17D4}-\u{17D6}\u{17DA}\u{1802}-\u{1805}\u{1808}-\u{1809}",
                    r"\u{1944}-\u{1945}\u{1AA8}-\u{1AAB}\u{1B4E}-\u{1B4F}\u{1B5A}-\u{1B5B}",
                    r"\u{1B5D}-\u{1B5F}\u{1B7D}-\u{1B7F}\u{1C3B}-\u{1C3F}\u{1C7E}-\u{1C7F}\u{2024}",
                    r"\u{203C}-\u{203D}\u{2047}-\u{2049}\u{2CF9}-\u{2CFB}\u{2E2E}\u{2E3C}\u{2E41}",
                    r"\u{2E4C}\u{2E4E}-\u{2E4F}\u{2E53}-\u{2E54}\u{3001}-\u{3002}\u{A4FE}-\u{A4FF}",
                    r"\u{A60D}-\u{A60F}\u{A6F3}-\u{A6F7}\u{A876}-\u{A877}\u{A8CE}-\u{A8CF}\u{A92F}",
                    r"\u{A9C7}-\u{A9C9}\u{AA5D}-\u{AA5F}\u{AADF}\u{AAF0}-\u{AAF1}\u{ABEB}\u{FE12}",
                    r"\u{FE15}-\u{FE16}\u{FE50}-\u{FE52}\u{FE54}-\u{FE57}\u{FF01}\u{FF0C}\u{FF0E}",
                    r"\u{FF1A}-\u{FF1B}\u{FF1F}\u{FF61}\u{FF64}\u{1039F}\u{103D0}\u{10857}",
                    r"\u{1091F}\u{10A56}-\u{10A57}\u{10AF0}-\u{10AF5}\u{10B3A}-\u{10B3F}",
                    r"\u{10B99}-\u{10B9C}\u{10F55}-\u{10F59}\u{10F86}-\u{10F89}\u{11047}-\u{1104D}",
                    r"\u{110BE}-\u{110C1}\u{11141}-\u{11143}\u{111C5}-\u{111C6}\u{111CD}",
                    r"\u{111DE}-\u{111DF}\u{11238}-\u{1123C}\u{112A9}\u{113D4}-\u{113D5}",
                    r"\u{1144B}-\u{1144D}\u{1145A}-\u{1145B}\u{115C2}-\u{115C5}\u{115C9}-\u{115D7}",
                    r"\u{11641}-\u{11642}\u{1173C}-\u{1173E}\u{11944}\u{11946}\u{11A42}-\u{11A43}",
                    r"\u{11A9B}-\u{11A9C}\u{11AA1}-\u{11AA2}\u{11C41}-\u{11C43}\u{11C71}",
                    r"\u{11EF7}-\u{11EF8}\u{11F43}-\u{11F44}\u{12470}-\u{12474}\u{16A6E}-\u{16A6F}",
                    r"\u{16AF5}\u{16B37}-\u{16B39}\u{16B44}\u{16D6E}-\u{16D6F}\u{16E97}-\u{16E98}",
                    r"\u{1BC9F}\u{1DA87}-\u{1DA8A}",
                )),
                "Dash" => Some(
                    r"\u{2D}\u{58A}\u{5BE}\u{1400}\u{1806}\u{2010}-\u{2015}\u{2053}\u{207B}\u{208B}\u{2212}\u{2E17}\u{2E1A}\u{2E3A}-\u{2E3B}\u{2E40}\u{2E5D}\u{301C}\u{3030}\u{30A0}\u{FE31}-\u{FE32}\u{FE58}\u{FE63}\u{FF0D}\u{10D6E}\u{10EAD}",
                ),
                "Default_Ignorable_Code_Point" | "DI" => Some(
                    r"\u{AD}\u{34F}\u{61C}\u{115F}-\u{1160}\u{17B4}-\u{17B5}\u{180B}-\u{180F}\u{200B}-\u{200F}\u{202A}-\u{202E}\u{2060}-\u{206F}\u{3164}\u{FE00}-\u{FE0F}\u{FEFF}\u{FFA0}\u{FFF0}-\u{FFF8}\u{1BCA0}-\u{1BCA3}\u{1D173}-\u{1D17A}\u{E0000}-\u{E0FFF}",
                ),
                "Deprecated" | "Dep" => Some(
                    r"\u{149}\u{673}\u{F77}\u{F79}\u{17A3}-\u{17A4}\u{206A}-\u{206F}\u{2329}-\u{232A}\u{E0001}",
                ),
                "Emoji_Component" | "EComp" => Some(
                    r"\u{23}\u{2A}\u{30}-\u{39}\u{200D}\u{20E3}\u{FE0F}\u{1F1E6}-\u{1F1FF}\u{1F3FB}-\u{1F3FF}\u{1F9B0}-\u{1F9B3}\u{E0020}-\u{E007F}",
                ),
                "IDS_Binary_Operator" | "IDSB" => {
                    Some(r"\u{2FF0}-\u{2FF1}\u{2FF4}-\u{2FFD}\u{31EF}")
                }
                "IDS_Trinary_Operator" | "IDST" => Some(r"\u{2FF2}-\u{2FF3}"),
                "Ideographic" | "Ideo" => Some(
                    r"\u{3006}-\u{3007}\u{3021}-\u{3029}\u{3038}-\u{303A}\u{3400}-\u{4DBF}\u{4E00}-\u{9FFF}\u{F900}-\u{FA6D}\u{FA70}-\u{FAD9}\u{16FE4}\u{16FF2}-\u{16FF6}\u{17000}-\u{18CD5}\u{18CFF}-\u{18D1E}\u{18D80}-\u{18DF2}\u{1B170}-\u{1B2FB}\u{20000}-\u{2A6DF}\u{2A700}-\u{2B81D}\u{2B820}-\u{2CEAD}\u{2CEB0}-\u{2EBE0}\u{2EBF0}-\u{2EE5D}\u{2F800}-\u{2FA1D}\u{30000}-\u{3134A}\u{31350}-\u{33479}",
                ),
                "Join_Control" | "Join_C" => Some(r"\u{200C}-\u{200D}"),
                "Logical_Order_Exception" | "LOE" => Some(
                    r"\u{E40}-\u{E44}\u{EC0}-\u{EC4}\u{19B5}-\u{19B7}\u{19BA}\u{AAB5}-\u{AAB6}\u{AAB9}\u{AABB}-\u{AABC}",
                ),
                "Noncharacter_Code_Point" | "NChar" => Some(
                    r"\u{FDD0}-\u{FDEF}\u{FFFE}-\u{FFFF}\u{1FFFE}-\u{1FFFF}\u{2FFFE}-\u{2FFFF}\u{3FFFE}-\u{3FFFF}\u{4FFFE}-\u{4FFFF}\u{5FFFE}-\u{5FFFF}\u{6FFFE}-\u{6FFFF}\u{7FFFE}-\u{7FFFF}\u{8FFFE}-\u{8FFFF}\u{9FFFE}-\u{9FFFF}\u{AFFFE}-\u{AFFFF}\u{BFFFE}-\u{BFFFF}\u{CFFFE}-\u{CFFFF}\u{DFFFE}-\u{DFFFF}\u{EFFFE}-\u{EFFFF}\u{FFFFE}-\u{FFFFF}\u{10FFFE}-\u{10FFFF}",
                ),
                "Quotation_Mark" | "QMark" => Some(
                    r"\u{22}\u{27}\u{AB}\u{BB}\u{2018}-\u{201F}\u{2039}-\u{203A}\u{2E42}\u{300C}-\u{300F}\u{301D}-\u{301F}\u{FE41}-\u{FE44}\u{FF02}\u{FF07}\u{FF62}-\u{FF63}",
                ),
                "Radical" => Some(r"\u{2E80}-\u{2E99}\u{2E9B}-\u{2EF3}\u{2F00}-\u{2FD5}"),
                "Regional_Indicator" | "RI" => Some(r"\u{1F1E6}-\u{1F1FF}"),
                "Unified_Ideograph" | "UIdeo" => Some(
                    r"\u{3400}-\u{4DBF}\u{4E00}-\u{9FFF}\u{FA0E}-\u{FA0F}\u{FA11}\u{FA13}-\u{FA14}\u{FA1F}\u{FA21}\u{FA23}-\u{FA24}\u{FA27}-\u{FA29}\u{20000}-\u{2A6DF}\u{2A700}-\u{2B81D}\u{2B820}-\u{2CEAD}\u{2CEB0}-\u{2EBE0}\u{2EBF0}-\u{2EE5D}\u{30000}-\u{3134A}\u{31350}-\u{33479}",
                ),
                "Variation_Selector" | "VS" => {
                    Some(r"\u{180B}-\u{180D}\u{180F}\u{FE00}-\u{FE0F}\u{E0100}-\u{E01EF}")
                }
                _ => None,
            };
            if let Some(ranges) = inline_class {
                match (negated, in_class) {
                    (false, false) => {
                        out.push('[');
                        out.push_str(ranges);
                        out.push(']');
                    }
                    (false, true) => out.push_str(ranges),
                    (true, false) => {
                        out.push_str("[^");
                        out.push_str(ranges);
                        out.push(']');
                    }
                    (true, true) => {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: unsupported negated Unicode property '{expr}' in character class"
                        )));
                    }
                }
                Ok(())
            } else {
                Err(EcmaError::SyntaxError(format!(
                    "Invalid RegExp: unknown Unicode property '{expr}'"
                )))
            }
        }
    }
}

fn is_unicode_property_of_strings(expr: &str) -> bool {
    matches!(
        expr,
        "Basic_Emoji"
            | "Emoji_Keycap_Sequence"
            | "RGI_Emoji_Modifier_Sequence"
            | "RGI_Emoji_Flag_Sequence"
            | "RGI_Emoji_Tag_Sequence"
            | "RGI_Emoji_ZWJ_Sequence"
            | "RGI_Emoji"
    )
}

fn consume_class_atom(chars: &[char], i: usize) -> Option<(usize, bool)> {
    if i >= chars.len() || chars[i] == ']' {
        return None;
    }
    if chars[i] != '\\' {
        return Some((i + 1, false));
    }
    if i + 1 >= chars.len() {
        return Some((i + 1, false));
    }
    match chars[i + 1] {
        'd' | 'D' | 's' | 'S' | 'w' | 'W' => Some((i + 2, true)),
        'p' | 'P' if i + 2 < chars.len() && chars[i + 2] == '{' => {
            let mut j = i + 3;
            while j < chars.len() && chars[j] != '}' {
                j += 1;
            }
            let next = if j < chars.len() { j + 1 } else { chars.len() };
            Some((next, true))
        }
        'q' | 'u' if i + 2 < chars.len() && chars[i + 2] == '{' => {
            let mut j = i + 3;
            while j < chars.len() && chars[j] != '}' {
                j += 1;
            }
            let next = if j < chars.len() { j + 1 } else { chars.len() };
            Some((next, false))
        }
        'u' => Some(((i + 6).min(chars.len()), false)),
        'x' => Some(((i + 4).min(chars.len()), false)),
        'c' => Some(((i + 3).min(chars.len()), false)),
        _ => Some((i + 2, false)),
    }
}

fn is_class_set_reserved_double_punctuator(ch: char) -> bool {
    matches!(
        ch,
        '&' | '!'
            | '#'
            | '$'
            | '%'
            | '*'
            | '+'
            | ','
            | '.'
            | ':'
            | ';'
            | '<'
            | '='
            | '>'
            | '?'
            | '@'
            | '^'
            | '`'
            | '~'
    )
}

/// Validates ES2024 `unicodeSets` (`v` flag) character class syntax:
/// rejects unescaped `ClassSetSyntaxCharacter` (`(`, `)`, `{`, `}`, `/`, `|`, lone `-`),
/// unclosed nested classes, and `ClassSetReservedDoublePunctuator` pairs (except binary
/// `&&` / `--` between two class set operands).
fn validate_unicode_sets_char_classes(pattern: &str) -> EcmaResult<()> {
    if !pattern.contains('[') {
        return Ok(());
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                i = if i + 1 < chars.len() { i + 2 } else { i + 1 };
            }
            '[' => {
                validate_unicode_sets_class_body(&chars, &mut i)?;
            }
            _ => i += 1,
        }
    }
    Ok(())
}

fn validate_unicode_sets_class_body(chars: &[char], i: &mut usize) -> EcmaResult<()> {
    *i += 1; // consume '['
    if *i < chars.len() && chars[*i] == '^' {
        *i += 1;
    }
    let mut has_operand = false;
    let mut mode: Option<char> = None; // Some('&') or Some('-')
    let mut expect_operand = false;
    while *i < chars.len() {
        let ch = chars[*i];
        match ch {
            ']' => {
                if expect_operand {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: incomplete class set operation".into(),
                    ));
                }
                *i += 1;
                return Ok(());
            }
            '(' | ')' | '{' | '}' | '/' | '|' => {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid RegExp: unescaped '{ch}' in character class with v flag"
                )));
            }
            '[' => {
                validate_unicode_sets_class_body(chars, i)?;
                has_operand = true;
                expect_operand = false;
            }
            '\\' => {
                let Some((next, _is_cc)) = consume_class_atom(chars, *i) else {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: unterminated escape in character class".into(),
                    ));
                };
                *i = next;
                has_operand = true;
                expect_operand = false;
            }
            '-' => {
                if chars.get(*i + 1) == Some(&'-') {
                    if !has_operand
                        || expect_operand
                        || mode == Some('&')
                        || chars.get(*i + 2) == Some(&'-')
                    {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid '--' in character class with v flag".into(),
                        ));
                    }
                    mode = Some('-');
                    expect_operand = true;
                    *i += 2;
                } else {
                    if !has_operand || expect_operand || mode.is_some() {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid '-' in character class with v flag".into(),
                        ));
                    }
                    *i += 1;
                    let Some((after_second, second_is_cc)) = consume_class_atom(chars, *i) else {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid character class range".into(),
                        ));
                    };
                    if second_is_cc {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid character class range".into(),
                        ));
                    }
                    *i = after_second;
                    has_operand = true;
                    expect_operand = false;
                }
            }
            '&' if chars.get(*i + 1) == Some(&'&') => {
                if !has_operand
                    || expect_operand
                    || mode == Some('-')
                    || chars.get(*i + 2) == Some(&'&')
                {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: invalid '&&' in character class with v flag".into(),
                    ));
                }
                mode = Some('&');
                expect_operand = true;
                *i += 2;
            }
            _ => {
                if is_class_set_reserved_double_punctuator(ch) && chars.get(*i + 1) == Some(&ch) {
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: invalid double punctuator '{ch}{ch}' in character class with v flag"
                    )));
                }
                *i += 1;
                has_operand = true;
                expect_operand = false;
            }
        }
    }
    Err(EcmaError::SyntaxError(
        "Invalid RegExp: unterminated character class".into(),
    ))
}

/// Validates that no character class range in Unicode (`u`/`v`) mode uses a
/// character class escape (`\d`, `\D`, `\s`, `\S`, `\w`, `\W`, `\p{...}`, `\P{...}`)
/// as either endpoint.
fn validate_unicode_char_class_ranges(pattern: &str, unicode_sets: bool) -> EcmaResult<()> {
    if !pattern.contains('[') || !pattern.contains('-') {
        return Ok(());
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                i = if i + 1 < chars.len() { i + 2 } else { i + 1 };
            }
            '[' => {
                i += 1;
                let mut depth = 1usize;
                if i < chars.len() && chars[i] == '^' {
                    i += 1;
                }
                while i < chars.len() {
                    if chars[i] == ']' {
                        depth -= 1;
                        i += 1;
                        if depth == 0 {
                            break;
                        }
                        continue;
                    }
                    if unicode_sets && chars[i] == '[' {
                        depth += 1;
                        i += 1;
                        if i < chars.len() && chars[i] == '^' {
                            i += 1;
                        }
                        continue;
                    }
                    if unicode_sets && chars[i] == '-' && i + 1 < chars.len() && chars[i + 1] == '-'
                    {
                        i += 2;
                        continue;
                    }
                    let Some((after_first, first_is_cc)) = consume_class_atom(&chars, i) else {
                        break;
                    };
                    if after_first < chars.len() && chars[after_first] == '-' {
                        if unicode_sets
                            && after_first + 1 < chars.len()
                            && chars[after_first + 1] == '-'
                        {
                            i = after_first + 2;
                            continue;
                        }
                        let after_dash = after_first + 1;
                        if let Some((after_second, second_is_cc)) =
                            consume_class_atom(&chars, after_dash)
                        {
                            if first_is_cc || second_is_cc {
                                return Err(EcmaError::SyntaxError(
                                    "Invalid RegExp: invalid character class range".into(),
                                ));
                            }
                            i = after_second;
                            continue;
                        }
                    }
                    i = after_first;
                }
            }
            _ => i += 1,
        }
    }
    Ok(())
}

/// In Annex B non-Unicode mode (`!u && !v`), numeric escapes `\1`..`\N` whose decimal value
/// exceeds the total capturing group count are treated as legacy octal escapes (`\0`..`\377`)
/// or identity escapes (`\8`, `\9`). Leading-zero octal escapes (`\00`..`\0377`) outside
/// character classes are converted to `\xHH` as well.
fn preprocess_annex_b_backrefs(pattern: &str, has_u_or_v: bool) -> Cow<'_, str> {
    if has_u_or_v || !pattern.contains('\\') {
        return Cow::Borrowed(pattern);
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut capture_count = 0usize;
    let mut has_candidate = false;
    let mut in_class = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_class {
            if ch == '\\' {
                i += if i + 1 < chars.len() { 2 } else { 1 };
            } else {
                if ch == ']' {
                    in_class = false;
                }
                i += 1;
            }
        } else if ch == '\\' {
            if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                has_candidate = true;
            }
            i += if i + 1 < chars.len() { 2 } else { 1 };
        } else if ch == '[' {
            in_class = true;
            i += 1;
        } else if ch == '(' {
            let next = chars.get(i + 1).copied();
            let is_capturing = match next {
                Some('?') => {
                    chars.get(i + 2) == Some(&'<') && !matches!(chars.get(i + 3), Some('=' | '!'))
                }
                _ => true,
            };
            if is_capturing {
                capture_count += 1;
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    if !has_candidate {
        return Cow::Borrowed(pattern);
    }
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut changed = false;
    let mut closed_captures = 0usize;
    let mut open_groups: Vec<bool> = Vec::new();
    in_class = false;
    i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if in_class {
            if ch == '\\' {
                out.push('\\');
                if i + 1 < chars.len() {
                    out.push(chars[i + 1]);
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                if ch == ']' {
                    in_class = false;
                }
                out.push(ch);
                i += 1;
            }
        } else if ch == '\\' {
            if i + 1 >= chars.len() {
                out.push('\\');
                i += 1;
            } else if chars[i + 1] == '0' {
                if i + 2 < chars.len() && ('0'..='7').contains(&chars[i + 2]) {
                    if let Some((byte, len)) = try_octal_class_escape(&chars, i) {
                        out.push_str(&format!("\\x{byte:02x}"));
                        changed = true;
                        i += len;
                    } else {
                        out.push('\\');
                        out.push('0');
                        i += 2;
                    }
                } else {
                    out.push('\\');
                    out.push('0');
                    i += 2;
                }
            } else if ('1'..='9').contains(&chars[i + 1]) {
                let mut j = i + 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let mut dec_val = 0usize;
                for &d in &chars[i + 1..j] {
                    dec_val = dec_val
                        .saturating_mul(10)
                        .saturating_add((d as u32 - '0' as u32) as usize);
                }
                if dec_val >= 1 && dec_val <= capture_count {
                    if dec_val > closed_captures {
                        // Forward reference to a capturing group that has not yet
                        // been defined always matches the empty string in JS.
                        out.push_str("(?:)");
                        changed = true;
                    } else {
                        for &c in &chars[i..j] {
                            out.push(c);
                        }
                    }
                    i = j;
                } else if let Some((byte, len)) = try_octal_class_escape(&chars, i) {
                    out.push_str(&format!("\\x{byte:02x}"));
                    changed = true;
                    i += len;
                } else {
                    // `\8` or `\9`: identity escape in Annex B non-Unicode mode.
                    out.push(chars[i + 1]);
                    changed = true;
                    i += 2;
                }
            } else {
                out.push('\\');
                out.push(chars[i + 1]);
                i += 2;
            }
        } else if ch == '[' {
            in_class = true;
            out.push('[');
            i += 1;
        } else if ch == '(' {
            let next = chars.get(i + 1).copied();
            let is_capturing = match next {
                Some('?') => {
                    chars.get(i + 2) == Some(&'<') && !matches!(chars.get(i + 3), Some('=' | '!'))
                }
                _ => true,
            };
            open_groups.push(is_capturing);
            out.push('(');
            i += 1;
        } else if ch == ')' {
            if open_groups.pop() == Some(true) {
                closed_captures += 1;
            }
            out.push(')');
            i += 1;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(pattern)
    }
}

fn preprocess_unicode_property_escapes(
    pattern: &str,
    has_u_or_v: bool,
    unicode_sets: bool,
) -> EcmaResult<Cow<'_, str>> {
    if !has_u_or_v || (!pattern.contains("\\p") && !pattern.contains("\\P")) {
        return Ok(Cow::Borrowed(pattern));
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len());
    let mut i = 0;
    let mut in_class = false;
    let mut class_negated = false;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\\' {
            if i + 1 >= chars.len() {
                out.push('\\');
                i += 1;
                continue;
            }
            let next = chars[i + 1];
            if matches!(next, 'p' | 'P') {
                if i + 2 >= chars.len() || chars[i + 2] != '{' {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: incomplete Unicode property escape".into(),
                    ));
                }
                let negated = next == 'P';
                let mut j = i + 3;
                while j < chars.len() && chars[j] != '}' {
                    j += 1;
                }
                if j >= chars.len() {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: unterminated Unicode property escape".into(),
                    ));
                }
                let expr: String = chars[i + 3..j].iter().collect();
                if is_unicode_property_of_strings(&expr) {
                    if !unicode_sets {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: Unicode property of strings '{expr}' requires the 'v' flag"
                        )));
                    }
                    if negated {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: cannot negate Unicode property of strings '{expr}' with \\P"
                        )));
                    }
                    if in_class && class_negated {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: cannot negate Unicode property of strings '{expr}' in negated character class"
                        )));
                    }
                    if expr == "Emoji_Keycap_Sequence" && !in_class {
                        out.push_str(r"(?:[#*0-9]\u{FE0F}\u{20E3})");
                        i = j + 1;
                        continue;
                    }
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: unsupported Unicode property of strings '{expr}'"
                    )));
                }
                format_unicode_property_escape(&expr, negated, in_class, &mut out)?;
                i = j + 1;
            } else {
                out.push('\\');
                out.push(next);
                i += 2;
            }
        } else if in_class && ch == ']' {
            in_class = false;
            class_negated = false;
            out.push(']');
            i += 1;
        } else if !in_class && ch == '[' {
            in_class = true;
            class_negated = chars.get(i + 1) == Some(&'^');
            out.push('[');
            i += 1;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    Ok(Cow::Owned(out))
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

fn utf16_offset_to_byte_floor(s: &str, target_u16: usize) -> usize {
    let mut u16_pos = 0_usize;
    for (byte_idx, ch) in s.char_indices() {
        let width = ch.len_utf16();
        if u16_pos + width > target_u16 {
            return byte_idx;
        }
        u16_pos += width;
    }
    s.len()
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

/// How much prefix before `start` a regex pattern needs when matching at `start > 0`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LeftContextKind {
    /// No left-context assertions (`^`, `\b`, `\B`, lookbehind): `&input[start..]` is exact.
    None,
    /// Uses `^`, `\b`, or `\B` (no lookbehind): 1 UTF-8 char before `start` is exact in O(1).
    PrevChar,
    /// Contains lookbehind `(?<=` or `(?<!`: must match against full `input`.
    Full,
}

fn left_context_kind(pattern: &str) -> LeftContextKind {
    if pattern.contains("(?<=") || pattern.contains("(?<!") {
        return LeftContextKind::Full;
    }
    let bytes = pattern.as_bytes();
    let mut in_class = false;
    let mut escaped = false;
    for &b in bytes {
        if escaped {
            escaped = false;
            if !in_class && (b == b'b' || b == b'B') {
                return LeftContextKind::PrevChar;
            }
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'^' if !in_class => return LeftContextKind::PrevChar,
            _ => {}
        }
    }
    LeftContextKind::None
}

pub(crate) fn has_left_context_assertion(pattern: &str) -> bool {
    left_context_kind(pattern) != LeftContextKind::None
}

#[inline]
fn prev_char_boundary(input: &str, start: usize) -> usize {
    let mut i = start.saturating_sub(1);
    while i > 0 && !input.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Searches `regex` in `input` starting at byte offset `start`, preserving left-context
/// assertions (`^`, `\b`, `\B`, lookbehind) without O(N²) full-input re-scanning.
fn find_from_offset(
    regex: &regexr::Regex,
    input: &str,
    start: usize,
    sticky: bool,
) -> Result<Option<(usize, usize)>, ()> {
    if start == 0 {
        return regex
            .try_find(input)
            .map(|opt| opt.map(|m| (m.start(), m.end())))
            .map_err(|_| ());
    }
    match left_context_kind(regex.as_str()) {
        LeftContextKind::None => regex
            .try_find(&input[start..])
            .map(|opt| opt.map(|m| (start + m.start(), start + m.end())))
            .map_err(|_| ()),
        LeftContextKind::PrevChar => {
            let base = prev_char_boundary(input, start);
            let rel_start = start - base;
            let slice = &input[base..];
            Ok(regex
                .find_iter(slice)
                .take_while(|m| !sticky || m.start() <= rel_start)
                .find(|m| m.start() >= rel_start)
                .map(|m| (base + m.start(), base + m.end())))
        }
        LeftContextKind::Full => Ok(regex
            .find_iter(input)
            .take_while(|m| !sticky || m.start() <= start)
            .find(|m| m.start() >= start)
            .map(|m| (m.start(), m.end()))),
    }
}

/// Captures `regex` in `input` starting at byte offset `start`, returning `(captures, slice_base)`
/// so caller computes absolute offsets as `base + m.start()` / `base + m.end()`.
fn captures_from_offset<'t>(
    regex: &regexr::Regex,
    input: &'t str,
    start: usize,
    sticky: bool,
) -> Result<Option<(regexr::Captures<'t>, usize)>, ()> {
    if start == 0 {
        return regex
            .try_captures(input)
            .map(|opt| opt.map(|c| (c, 0)))
            .map_err(|_| ());
    }
    match left_context_kind(regex.as_str()) {
        LeftContextKind::None => regex
            .try_captures(&input[start..])
            .map(|opt| opt.map(|c| (c, start)))
            .map_err(|_| ()),
        LeftContextKind::PrevChar => {
            let base = prev_char_boundary(input, start);
            let rel_start = start - base;
            let slice = &input[base..];
            Ok(regex
                .captures_iter(slice)
                .take_while(|c| !sticky || c.get(0).is_some_and(|m| m.start() <= rel_start))
                .find(|c| c.get(0).is_some_and(|m| m.start() >= rel_start))
                .map(|c| (c, base)))
        }
        LeftContextKind::Full => Ok(regex
            .captures_iter(input)
            .take_while(|c| !sticky || c.get(0).is_some_and(|m| m.start() <= start))
            .find(|c| c.get(0).is_some_and(|m| m.start() >= start))
            .map(|c| (c, 0))),
    }
}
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
    let (regex, global, sticky, full_unicode, last_index, flags) = match vm.heap.get(h) {
        Some(HeapObject::RegExp(re)) => (
            Arc::clone(&re.regex),
            re.global,
            re.sticky,
            re.flags.contains('u') || re.flags.contains('v'),
            re.last_index,
            if re.sticky {
                re.flags.clone()
            } else {
                String::new()
            },
        ),
        _ => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let sticky_anchored = if sticky && left_context_kind(regex.as_str()) == LeftContextKind::None {
        Some(get_or_compile_sticky_anchored(vm, &regex, &flags)?)
    } else {
        None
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
            } else if full_unicode {
                utf16_offset_to_byte_floor(input, last_index)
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
                    let found = if let Some(anchored) = &sticky_anchored {
                        anchored
                            .try_find(&input[start..])
                            .map(|opt| opt.map(|m| (start + m.start(), start + m.end())))
                            .map_err(|_| ())
                    } else {
                        find_from_offset(&regex, input, start, sticky)
                    };
                    match found {
                        Ok(Some((abs_start, abs_end))) if !sticky || abs_start == start => {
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
    let (regex, global, sticky, has_indices, full_unicode, last_index, flags) = match vm.heap.get(h)
    {
        Some(HeapObject::RegExp(re)) => (
            Arc::clone(&re.regex),
            re.global,
            re.sticky,
            re.flags.contains('d'),
            re.flags.contains('u') || re.flags.contains('v'),
            re.last_index,
            if re.sticky {
                re.flags.clone()
            } else {
                String::new()
            },
        ),
        _ => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let sticky_anchored = if sticky && left_context_kind(regex.as_str()) == LeftContextKind::None {
        Some(get_or_compile_sticky_anchored(vm, &regex, &flags)?)
    } else {
        None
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
    let last_index = if stateful {
        get_regexp_last_index(vm, this, h, last_index)?
    } else {
        last_index
    };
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
                } else if full_unicode {
                    utf16_offset_to_byte_floor(input, last_index)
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
            let advance = |_abs_start: usize, abs_end: usize| {
                if is_ascii {
                    abs_end
                } else {
                    crate::builtins::string::byte_to_utf16_offset(input, false, abs_end)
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
                    let found = if let Some(anchored) = &sticky_anchored {
                        anchored
                            .try_captures(&input[start..])
                            .map(|opt| opt.map(|c| (c, start)))
                            .map_err(|_| ())
                    } else {
                        captures_from_offset(&regex, input, start, sticky)
                    };
                    match found {
                        Ok(Some((caps, base))) => {
                            if let Some(m0) = caps.get(0) {
                                let abs_start = base + m0.start();
                                if sticky && abs_start != start {
                                    ExecOutcome::NoMatch { cache_update: None }
                                } else {
                                    let abs_end = base + m0.end();
                                    let (groups, last_paren) = capture_groups(&caps, base);
                                    let spans = collect_spans(&caps, base);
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
                set_regexp_last_index_strict(vm, h, 0)?;
            }
            return Ok(JsValue::null());
        }
        ExecOutcome::BacktrackLimit => {
            if stateful {
                set_regexp_last_index_strict(vm, h, 0)?;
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
        set_regexp_last_index_strict(vm, h, next)?;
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
    if has_indices {
        let non_ascii_owned = if let Some(ih) = input_val.as_handle() {
            vm.heap
                .flatten_string(ih)
                .filter(|s| !s.is_ascii())
                .map(str::to_owned)
        } else {
            None
        };
        let mut indices_items = Vec::with_capacity(spans.len());
        for g in spans.as_slice() {
            let entry = match g {
                Some((s, e)) => {
                    let (s_u16, e_u16) = if let Some(text) = &non_ascii_owned {
                        (
                            crate::builtins::string::byte_to_utf16_offset(text, false, *s),
                            crate::builtins::string::byte_to_utf16_offset(text, false, *e),
                        )
                    } else {
                        (*s, *e)
                    };
                    let pair = vm.heap.alloc_array(vec![
                        JsValue::from_f64(s_u16 as f64),
                        JsValue::from_f64(e_u16 as f64),
                    ])?;
                    JsValue::from_handle(pair)
                }
                None => JsValue::undefined(),
            };
            indices_items.push(entry);
        }
        let indices_arr = vm.heap.alloc_array(indices_items)?;
        let indices_bag = vm.resolve_prop_target(indices_arr)?;
        let arr_bag = vm.resolve_prop_target(arr)?;
        let data_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        let _ = vm.heap.define_property(
            indices_bag,
            "groups",
            JsValue::undefined(),
            data_desc,
            &mut vm.shapes,
        )?;
        let _ = vm.heap.define_property(
            arr_bag,
            "index",
            JsValue::from_f64(match_index_u16 as f64),
            data_desc,
            &mut vm.shapes,
        )?;
        let _ = vm
            .heap
            .define_property(arr_bag, "input", input_val, data_desc, &mut vm.shapes)?;
        let _ = vm.heap.define_property(
            arr_bag,
            "groups",
            JsValue::undefined(),
            data_desc,
            &mut vm.shapes,
        )?;
        let _ = vm.heap.define_property(
            arr_bag,
            "indices",
            JsValue::from_handle(indices_arr),
            data_desc,
            &mut vm.shapes,
        )?;
    }
    if let Some((a_start, a_end, groups, last_paren)) = statics
        && let Some(ih) = input_val.as_handle()
    {
        vm.record_regexp_match(ih, a_start, a_end, groups, last_paren);
    }
    if !has_indices {
        vm.array_props.insert(
            arr,
            crate::vm::ArrayPropBag::RegExpMatch {
                index: u32::try_from(match_index_u16).unwrap_or(u32::MAX),
                input: input_val,
                groups: JsValue::undefined(),
            },
        );
        vm.array_props_len = vm.array_props.len() as u64;
    }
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

fn require_regexp_ctor_this(vm: &Vm, this: JsValue, prop: &str) -> EcmaResult<()> {
    let ctor = vm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    if !same_value_js(vm, this, ctor) {
        return Err(EcmaError::TypeError(format!(
            "get RegExp.{prop} called on incompatible receiver"
        )));
    }
    Ok(())
}

fn regexp_static_last_match(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "lastMatch")?;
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
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "leftContext")?;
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
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "rightContext")?;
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

fn regexp_static_input(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "input")?;
    if let Some(m) = &vm.last_regexp_match {
        return Ok(JsValue::from_handle(m.input));
    }
    vm.heap.alloc_string("")
}

fn regexp_static_last_paren(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "lastParen")?;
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
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let ctor = vm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    if !same_value_js(vm, this, ctor) {
        return Err(EcmaError::TypeError(format!(
            "get RegExp.${N} called on incompatible receiver"
        )));
    }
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
