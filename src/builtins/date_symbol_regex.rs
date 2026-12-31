//! `Symbol` and `regexr`-backed `RegExp` built-ins.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use regexr::RegexBuilder;
use std::collections::HashMap as FxHashMap;

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{
    DICT_MODE_THRESHOLD, HeapObject, JsRegExp, JsSymbol, NamedGroups, RegExpInfo,
    SharedCompiledRegex,
};
use crate::shape::{ShapeId, SlotAttrs};
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

/// Monotonic unique identifier source for `Symbol(...)` allocations.
static NEXT_SYMBOL_ID: AtomicU64 = AtomicU64::new(1);

/// Maximum allowed `RegExp` pattern length in bytes.
const MAX_PATTERN_BYTES: usize = 16 * 1024;

/// Maximum allowed `RegExp` input haystack length in bytes.
pub(super) const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum expanded HIR node count passed to `regexr::RegexBuilder::size_limit`.
const REGEX_SIZE_LIMIT: u32 = 65_536;

/// Maximum group/class nesting depth passed to `regexr::RegexBuilder::nest_limit`.
const REGEX_NEST_LIMIT: u32 = 256;

/// Maximum backtracking steps allowed for backreference patterns.
const REGEX_BACKTRACK_LIMIT: u64 = 50_000;

/// Maximum number of compiled `RegExp` entries retained in [`Vm::regex_cache`].
const REGEX_CACHE_LIMIT: usize = 512;

/// Maximum number of entries retained in the process-wide shared `RegExp` cache.
const GLOBAL_REGEX_CACHE_LIMIT: usize = 2048;

type GlobalRegexCache = Mutex<FxHashMap<(String, String), Arc<SharedCompiledRegex>>>;

/// Process-wide cross-realm cache of lazily compiled `regexr` state keyed by `(source, flags)`.
static GLOBAL_REGEX_CACHE: LazyLock<GlobalRegexCache> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

/// Internal `[[SymbolData]]` slot attached to boxed `Symbol` wrapper objects.
pub(crate) struct SymbolData(pub Handle);

impl crate::property::HostData for SymbolData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(JsValue::from_handle(self.0));
    }
}

fn this_symbol_value(vm: &Vm, this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Symbol receiver".into()));
    };
    if vm.heap.symbol(h).is_some() {
        return Ok(h);
    }
    if let Some(sd) = vm.heap.host_data::<SymbolData>(h)
        && vm.heap.symbol(sd.0).is_some()
    {
        return Ok(sd.0);
    }
    Err(EcmaError::TypeError("Expected Symbol receiver".into()))
}

/// Installs the global `Symbol` function, well-known symbols, registry, and prototype methods.
pub(crate) fn install_symbol(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let to_string_fn = vm.alloc_builtin(symbol_to_string)?;
    set_fn_meta(vm, to_string_fn, "toString", 0)?;
    let _ =
        vm.heap
            .define_property(proto, "toString", to_string_fn, method_desc, &mut vm.shapes)?;
    let value_of_fn = vm.alloc_builtin(symbol_value_of)?;
    set_fn_meta(vm, value_of_fn, "valueOf", 0)?;
    let _ = vm
        .heap
        .define_property(proto, "valueOf", value_of_fn, method_desc, &mut vm.shapes)?;
    let desc_getter = vm.alloc_builtin(symbol_get_description)?;
    set_getter_meta(vm, desc_getter, "get description")?;
    let getter_attrs = crate::property::PropertyAttributes::new(false, false, true);
    vm.define_accessor(proto, "description", Some(desc_getter), None, getter_attrs)?;

    let sym_ctor_id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: symbol_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(sym_ctor_id))?);
    if let Some(nid) = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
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
            let val = if let Some(&existing) = vm.well_known_symbols.get(prop) {
                existing
            } else {
                let id = NEXT_SYMBOL_ID.fetch_add(1, Ordering::Relaxed);
                vm.symbol_descriptions.insert(id, Some(desc.into()));
                let h = vm.heap.alloc(HeapObject::Symbol(JsSymbol {
                    id,
                    description: Some(desc.into()),
                }))?;
                let val = JsValue::from_handle(h);
                vm.symbol_cells.insert(id, h);
                vm.well_known_symbols.insert(prop, val);
                val
            };
            if prop == "replace" && vm.symbol_replace_key.is_none() {
                vm.symbol_replace_key = Some(vm.to_property_key(val).into_owned());
            }
            if prop == "dispose" || prop == "asyncDispose" {
                if let Some(ctor_h) = ctor.as_handle() {
                    let ctor_bag = vm.resolve_prop_target(ctor_h)?;
                    let frozen_desc = crate::property::PropertyDescriptor::data(
                        crate::property::PropertyAttributes::new(false, false, false),
                    );
                    let _ = vm.heap.define_property(
                        ctor_bag,
                        prop,
                        val,
                        frozen_desc,
                        &mut vm.shapes,
                    )?;
                }
            } else {
                vm.set_native_prop(nid, prop, val)?;
            }
        }
        let for_fn = vm.alloc_builtin(symbol_for)?;
        let key_for_fn = vm.alloc_builtin(symbol_key_for)?;
        set_fn_meta(vm, for_fn, "for", 1)?;
        set_fn_meta(vm, key_for_fn, "keyFor", 1)?;
        vm.set_native_prop(nid, "for", for_fn)?;
        vm.set_native_prop(nid, "keyFor", key_for_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    if let Ok(to_prim_sym) = vm.get_property(ctor, "toPrimitive")
        && to_prim_sym
            .as_handle()
            .is_some_and(|h| h.kind() == crate::value::HeapKind::Symbol)
    {
        let key = vm.to_property_key(to_prim_sym).into_owned();
        let to_prim_fn = vm.alloc_builtin(symbol_to_primitive)?;
        set_fn_meta(vm, to_prim_fn, "[Symbol.toPrimitive]", 1)?;
        let to_prim_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = vm
            .heap
            .define_property(proto, &key, to_prim_fn, to_prim_desc, &mut vm.shapes)?;
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.cur_realm.globals.insert("Symbol".into(), ctor);
    crate::builtins::intl::set_to_string_tag(vm, proto, "Symbol")?;
    Ok(())
}

fn symbol_for(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key_val = vm.to_js_string_value(arg)?;
    let key = key_val
        .as_handle()
        .and_then(|h| vm.heap.get_string_key(h))
        .map(Cow::into_owned)
        .unwrap_or_else(|| vm.format_value(key_val));
    if let Some(&existing) = vm.symbol_registry.get(&key) {
        return Ok(JsValue::from_handle(existing));
    }
    let id = NEXT_SYMBOL_ID.fetch_add(1, Ordering::Relaxed);
    let h = vm.heap.alloc(HeapObject::Symbol(JsSymbol {
        id,
        description: Some(key.clone()),
    }))?;
    vm.symbol_registry.insert(key.clone(), h);
    vm.symbol_cells.insert(id, h);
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
    let Some(sym) = vm.heap.symbol(h) else {
        return Err(EcmaError::TypeError(
            "Symbol.keyFor requires a Symbol".into(),
        ));
    };
    match vm.symbol_reverse_registry.get(&sym.id) {
        Some(k) => vm.heap.alloc_string_from_key(k),
        None => Ok(JsValue::undefined()),
    }
}

fn symbol_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.active_new_target.is_some_and(|nt| !nt.is_undefined()) {
        return Err(EcmaError::TypeError("Symbol is not a constructor".into()));
    }
    let description = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let desc_val = vm.to_js_string_value(v)?;
            let key = desc_val
                .as_handle()
                .and_then(|h| vm.heap.get_string_key(h))
                .map(Cow::into_owned)
                .unwrap_or_else(|| vm.format_value(desc_val));
            Some(key)
        }
        _ => None,
    };
    let id = NEXT_SYMBOL_ID.fetch_add(1, Ordering::Relaxed);
    vm.symbol_descriptions.insert(id, description.clone());
    let h = vm
        .heap
        .alloc(HeapObject::Symbol(JsSymbol { id, description }))?;
    vm.symbol_cells.insert(id, h);
    Ok(JsValue::from_handle(h))
}

fn symbol_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let sym_h = this_symbol_value(vm, this)?;
    let desc = match vm.heap.symbol(sym_h) {
        Some(sym) => sym.description.clone(),
        _ => return Err(EcmaError::TypeError("Expected Symbol receiver".into())),
    };
    match desc {
        Some(d) => {
            if let Some(units) = crate::heap::decode_utf16_key(&d) {
                let mut out = Vec::with_capacity(7 + units.len() + 1);
                out.extend("Symbol(".encode_utf16());
                out.extend_from_slice(&units);
                out.push(b')' as u16);
                vm.heap
                    .alloc_utf16_string_vec(out)
                    .map(JsValue::from_handle)
            } else {
                vm.heap.alloc_string(format!("Symbol({d})"))
            }
        }
        None => vm.heap.alloc_string("Symbol()"),
    }
}

fn symbol_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let sym_h = this_symbol_value(vm, this)?;
    Ok(JsValue::from_handle(sym_h))
}

fn symbol_to_primitive(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let sym_h = this_symbol_value(vm, this)?;
    Ok(JsValue::from_handle(sym_h))
}

fn symbol_get_description(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let sym_h = this_symbol_value(vm, this)?;
    let desc = match vm.heap.symbol(sym_h) {
        Some(sym) => sym.description.clone(),
        _ => return Err(EcmaError::TypeError("Expected Symbol receiver".into())),
    };
    match desc {
        Some(d) => vm.heap.alloc_string_from_key(&d),
        None => Ok(JsValue::undefined()),
    }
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

    let to_string_fn = vm.alloc_builtin(regexp_to_string)?;
    set_fn_meta(vm, to_string_fn, "toString", 0)?;
    let _ =
        vm.heap
            .define_property(proto, "toString", to_string_fn, method_desc, &mut vm.shapes)?;

    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() {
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

    let regexp_ctor_id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: regexp_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(regexp_ctor_id))?);
    let ctor_nid = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0));
    if let Some(nid) = ctor_nid {
        let esc_fn = vm.alloc_builtin(regexp_escape)?;
        set_fn_meta(vm, esc_fn, "escape", 1)?;
        vm.set_native_prop(nid, "escape", esc_fn)?;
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
            let setter = if name == "input" || name == "$_" {
                Some(vm.alloc_builtin(regexp_static_set_input)?)
            } else {
                None
            };
            vm.define_accessor(ctor_h, name, Some(getter), setter, attrs)?;
        }
        if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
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
    vm.cur_realm.globals.insert("RegExp".into(), ctor);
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
    vm.cur_realm.regexp_proto == Some(h)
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
        let val = get_regexp_prop(vm, this, prop)?;
        if vm.is_truthy(val) {
            out.push(ch);
        }
    }
    vm.heap.alloc_string(&out)
}

fn regexp_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype.toString called on non-object".into(),
        ));
    }
    let pattern_val = get_regexp_prop(vm, this, "source")?;
    let pattern = to_string_checked(vm, pattern_val)?;
    let flags_val = get_regexp_prop(vm, this, "flags")?;
    let flags = to_string_checked(vm, flags_val)?;
    vm.heap.alloc_string(format!("/{pattern}/{flags}"))
}

pub(crate) fn escape_regexp_pattern(source: &str) -> String {
    if source.is_empty() {
        return "(?:)".to_owned();
    }
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    let mut in_class = false;
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                out.push('\\');
                if let Some(next) = chars.next() {
                    match next {
                        '\n' => out.push('n'),
                        '\r' => out.push('r'),
                        '\u{2028}' => out.push_str("u2028"),
                        '\u{2029}' => out.push_str("u2029"),
                        other => out.push(other),
                    }
                }
            }
            '/' if !in_class => {
                out.push('\\');
                out.push('/');
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            '[' if !in_class => {
                in_class = true;
                out.push(ch);
            }
            ']' if in_class => {
                in_class = false;
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

pub(crate) fn escape_regexp_pattern_u16(units: &[u16]) -> Vec<u16> {
    if units.is_empty() {
        return "(?:)".encode_utf16().collect();
    }
    let mut out = Vec::with_capacity(units.len());
    let mut i = 0;
    let mut in_class = false;
    while i < units.len() {
        let u = units[i];
        i += 1;
        match u {
            0x005C => {
                out.push(0x005C);
                if i < units.len() {
                    let next = units[i];
                    i += 1;
                    match next {
                        0x000A => out.push(b'n' as u16),
                        0x000D => out.push(b'r' as u16),
                        0x2028 => out.extend("u2028".encode_utf16()),
                        0x2029 => out.extend("u2029".encode_utf16()),
                        other => out.push(other),
                    }
                }
            }
            0x002F if !in_class => {
                out.push(0x005C);
                out.push(0x002F);
            }
            0x000A => out.extend("\\n".encode_utf16()),
            0x000D => out.extend("\\r".encode_utf16()),
            0x2028 => out.extend("\\u2028".encode_utf16()),
            0x2029 => out.extend("\\u2029".encode_utf16()),
            0x005B if !in_class => {
                in_class = true;
                out.push(u);
            }
            0x005D if in_class => {
                in_class = false;
                out.push(u);
            }
            _ => out.push(u),
        }
    }
    out
}

fn decode_utf16_key_to_regex_pattern(source: &str) -> Option<String> {
    use std::fmt::Write;
    let units = crate::heap::decode_utf16_key(source)?;
    let mut out = String::with_capacity(units.len() * 2);
    let mut i = 0;
    while i < units.len() {
        let u = units[i];
        if (0xD800..=0xDBFF).contains(&u) {
            if let Some(&lo) = units.get(i + 1)
                && (0xDC00..=0xDFFF).contains(&lo)
            {
                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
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
        if (0xDC00..=0xDFFF).contains(&u) {
            let _ = write!(out, "\\u{u:04x}");
            i += 1;
            continue;
        }
        if let Some(ch) = char::from_u32(u as u32) {
            out.push(ch);
        }
        i += 1;
    }
    Some(out)
}

fn regexp_get_source(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = require_object_this(this, "source")?;
    let raw_src = match vm.heap.regexp(h) {
        Some(re) => re.source.clone(),
        _ if is_regexp_proto(vm, h) => return vm.heap.alloc_string("(?:)"),
        _ => {
            return Err(EcmaError::TypeError(
                "get RegExp.prototype.source called on incompatible receiver".into(),
            ));
        }
    };
    if let Some(units) = crate::heap::decode_utf16_key(&raw_src) {
        let escaped = escape_regexp_pattern_u16(&units);
        return vm
            .heap
            .alloc_utf16_string_vec(escaped)
            .map(JsValue::from_handle);
    }
    let src = escape_regexp_pattern(&raw_src);
    vm.heap.alloc_string(&src)
}

fn regexp_flag_getter(
    vm: &Vm,
    this: JsValue,
    prop: &str,
    extract: fn(&JsRegExp) -> bool,
) -> EcmaResult<JsValue> {
    let h = require_object_this(this, prop)?;
    match vm.heap.regexp(h) {
        Some(re) => Ok(JsValue::from_bool(extract(re))),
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
    let (shared, info) = if let Some((shared, info)) = vm.regex_cache.get(&cache_key) {
        (Arc::clone(shared), Arc::clone(info))
    } else {
        let existing = {
            let map = GLOBAL_REGEX_CACHE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.get(&cache_key).map(Arc::clone)
        };
        let decoded_compile_source = decode_utf16_key_to_regex_pattern(source);
        let compile_source = decoded_compile_source.as_deref().unwrap_or(source);
        let shared = match existing {
            Some(shared) => shared,
            None => {
                let (effective, ast) = prepare_and_validate_regex(compile_source, &parsed)?;
                let fast = crate::builtins::regexp_fast::FastMatcher::compile(
                    compile_source,
                    ignore_case,
                    multiline,
                    dot_all,
                    sticky,
                    parsed.unicode,
                    parsed.unicode_sets,
                )
                .or_else(|| {
                    crate::builtins::regexp_fast::FastMatcher::from_ast(
                        compile_source,
                        &ast,
                        ignore_case,
                        multiline,
                        sticky,
                        parsed.unicode || parsed.unicode_sets,
                    )
                });
                let candidate = Arc::new(SharedCompiledRegex {
                    effective,
                    compiled: OnceLock::new(),
                    anchored: OnceLock::new(),
                    fast,
                });
                let mut map = GLOBAL_REGEX_CACHE
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(shared) = map.get(&cache_key) {
                    Arc::clone(shared)
                } else {
                    if map.len() >= GLOBAL_REGEX_CACHE_LIMIT {
                        map.clear();
                    }
                    map.insert(cache_key.clone(), Arc::clone(&candidate));
                    candidate
                }
            }
        };
        let info = Arc::new(RegExpInfo {
            groups: named_groups(vm, compile_source),
        });
        if vm.regex_cache.len() < REGEX_CACHE_LIMIT {
            vm.regex_cache
                .insert(cache_key.clone(), (Arc::clone(&shared), Arc::clone(&info)));
        }
        (shared, info)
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
        shared,
        info,
    })
}

/// Collects the named groups of `source` and interns the shape of their `groups` object.
fn named_groups(vm: &mut Vm, source: &str) -> Option<NamedGroups> {
    let mut names: Vec<(String, Vec<usize>)> = Vec::new();
    for (name, index) in collect_named_group_indices(source) {
        match names.iter_mut().find(|(n, _)| *n == name) {
            Some((_, indices)) => indices.push(index),
            None => names.push((name, vec![index])),
        }
    }
    if names.is_empty() {
        return None;
    }
    let mut shape = (names.len() < DICT_MODE_THRESHOLD).then_some(ShapeId::ROOT);
    for (name, _) in &names {
        shape = shape.and_then(|from| {
            let key = vm.shapes.atoms.key(name);
            match vm.shapes.try_transition_key(from, key, SlotAttrs::DEFAULT) {
                Ok((next, _, true)) => Some(next),
                _ => None,
            }
        });
    }
    Some(NamedGroups {
        names: names
            .into_iter()
            .map(|(name, indices)| (name, indices.into_boxed_slice()))
            .collect(),
        shape,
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

/// Runs syntax validation and preprocessing, then parses and translates to HIR without
/// building NFA/DFA/JIT state.
fn prepare_and_validate_regex(
    source: &str,
    parsed: &ParsedFlags,
) -> EcmaResult<(String, regexr::parser::Ast)> {
    let has_u_or_v = parsed.unicode || parsed.unicode_sets;
    validate_inline_modifiers(source)?;
    validate_duplicate_named_groups(source, has_u_or_v)?;
    validate_consecutive_quantifiers(source)?;
    if parsed.unicode_sets {
        validate_unicode_sets_char_classes(source)?;
    }
    if has_u_or_v {
        validate_unicode_restrictions(source, parsed.unicode_sets)?;
        validate_unicode_char_class_ranges(source, parsed.unicode_sets)?;
    }
    let annex_b = preprocess_annex_b_backrefs(source, has_u_or_v);
    let v_sets = if parsed.unicode_sets {
        preprocess_unicode_sets_char_classes(&annex_b, parsed.ignore_case)?
    } else {
        Cow::Borrowed(annex_b.as_ref())
    };
    let preprocessed =
        preprocess_unicode_property_escapes(&v_sets, has_u_or_v, parsed.unicode_sets)?;
    let named_fixed = preprocess_named_groups(&preprocessed);
    let effective = build_effective_pattern(
        &named_fixed,
        parsed.ignore_case,
        parsed.multiline,
        parsed.dot_all,
        has_u_or_v,
    );
    let ast = regexr::parser::parse_with_nest_limit(&effective, REGEX_NEST_LIMIT)
        .map_err(|err| EcmaError::SyntaxError(format!("Invalid RegExp: {err}")))?;
    let _hir = regexr::hir::translate_with_limit(&ast, REGEX_SIZE_LIMIT)
        .map_err(|err| EcmaError::SyntaxError(format!("Invalid RegExp: {err}")))?;
    Ok((effective, ast))
}

/// Compiles an already-validated effective pattern into a `regexr::Regex`.
pub(crate) fn compile_effective_regex(effective: &str) -> EcmaResult<regexr::Regex> {
    compile_regex_with_limits(effective)
}

/// Returns the start-anchored matcher of a sticky regex, or `None` when the pattern needs
/// the text before the match start.
pub(super) fn sticky_anchored(
    shared: &SharedCompiledRegex,
) -> EcmaResult<Option<Arc<regexr::Regex>>> {
    if let Some(anchored) = shared.anchored.get() {
        return Ok(anchored.clone());
    }
    let anchored = if left_context_kind(&shared.effective) == LeftContextKind::None {
        let source = format!(r"\A(?:{})", shared.effective);
        Some(Arc::new(compile_regex_with_limits(&source)?))
    } else {
        None
    };
    Ok(shared.anchored.get_or_init(|| anchored).clone())
}

/// Validates a RegExp literal pattern and flags at parse time.
pub(crate) fn validate_regexp_literal(source: &str, raw_flags: &str) -> EcmaResult<()> {
    if source.len() > MAX_PATTERN_BYTES {
        return Err(EcmaError::SyntaxError(
            "RegExp pattern exceeds maximum allowed length".into(),
        ));
    }
    let parsed = parse_flags(raw_flags)?;
    let _ = prepare_and_validate_regex(source, &parsed)?;
    Ok(())
}

/// Allocates a compiled `RegExp` object from pattern source and raw flags.
pub(crate) fn alloc_regexp(vm: &mut Vm, source: &str, raw_flags: &str) -> EcmaResult<JsValue> {
    let re = compile_js_regexp(vm, source, raw_flags)?;
    let h = vm.heap.alloc(HeapObject::RegExp(Box::new(re)))?;
    Ok(JsValue::from_handle(h))
}

/// Extracts `(regex, global, last_index, handle)` when `val` is a `RegExp`, compiling it lazily.
#[allow(clippy::type_complexity)]
pub(crate) fn extract_regexp(
    vm: &Vm,
    val: JsValue,
) -> EcmaResult<Option<(Arc<regexr::Regex>, bool, usize, Handle)>> {
    let Some(h) = val.as_handle() else {
        return Ok(None);
    };
    match vm.heap.regexp(h) {
        Some(re) => Ok(Some((Arc::clone(re.regex()?), re.global, re.last_index, h))),
        _ => Ok(None),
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
    let sym_ctor = vm.cur_realm.globals.get("Symbol").copied()?;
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
    Ok(val.as_handle().and_then(|h| vm.heap.regexp(h)).is_some())
}

fn regexp_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let pattern = args.first().copied().unwrap_or_else(JsValue::undefined);
    let flags_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    vm.push_root(pattern);
    vm.push_root(flags_arg);
    let pattern_is_re = is_regexp_value(vm, pattern)?;
    // ES2024 §22.2.4.1 step 4: When called without `new`, pattern is a RegExp, flags is
    // undefined, and SameValue(RegExp, pattern.constructor), return pattern unchanged.
    if pattern_is_re && flags_arg.is_undefined() {
        let is_construct = this.as_handle().is_some_and(|h| {
            if h.kind() != crate::value::HeapKind::Object {
                return false;
            }
            let mut cur = vm.heap.obj(h).and_then(|o| o.proto());
            let mut depth = 0usize;
            while let Some(ph) = cur {
                if Some(ph) == vm.cur_realm.regexp_proto {
                    return true;
                }
                if depth >= 64 {
                    break;
                }
                cur = vm.heap.obj(ph).and_then(|o| o.proto());
                depth += 1;
            }
            false
        });
        if !is_construct {
            let pattern_ctor = vm.get_property(pattern, "constructor")?;
            let regexp_ctor_val = vm
                .cur_realm
                .globals
                .get("RegExp")
                .copied()
                .unwrap_or_else(JsValue::undefined);
            if pattern_ctor.to_bits() == regexp_ctor_val.to_bits() {
                return Ok(pattern);
            }
        }
    }
    // ES2024 §22.2.4.1 steps 4-6: Read P and F before RegExpAlloc(newTarget) so a
    // newTarget.prototype getter mutating `pattern` cannot alter copied slots,
    // while deferring ToString(P) / ToString(F) until RegExpInitialize (step 8).
    let (pre_source, p_val, pre_flags, f_val) = if pattern_is_re {
        let (pre_src, p_v) = match pattern.as_handle().and_then(|h| vm.heap.regexp(h)) {
            Some(re) => (Some(re.source.clone()), JsValue::undefined()),
            _ => (None, vm.get_property(pattern, "source")?),
        };
        let (pre_fl, f_v) = if !flags_arg.is_undefined() {
            (None, flags_arg)
        } else {
            match pattern.as_handle().and_then(|h| vm.heap.regexp(h)) {
                Some(re) => (Some(re.flags.clone()), JsValue::undefined()),
                _ => (None, vm.get_property(pattern, "flags")?),
            }
        };
        (pre_src, p_v, pre_fl, f_v)
    } else {
        (None, pattern, None, flags_arg)
    };
    // ES2024 §22.2.4.1 step 7: RegExpAlloc(newTarget) looks up newTarget.prototype
    // before RegExpInitialize coerces P and F via ToString.
    vm.push_root(p_val);
    vm.push_root(f_val);
    if let Some(nt) = vm.active_new_target
        && !nt.is_nullish()
        && Some(nt) != vm.cur_realm.globals.get("RegExp").copied()
    {
        let _ = vm.get_property(nt, "prototype")?;
    }
    let source = match pre_source {
        Some(s) => s,
        None if p_val.is_undefined() => String::new(),
        None => {
            let sv = vm.to_js_string_value(p_val)?;
            sv.as_handle()
                .and_then(|h| vm.heap.get_string_key(h))
                .map(std::borrow::Cow::into_owned)
                .unwrap_or_else(|| vm.format_value(sv))
        }
    };
    let raw_flags = match pre_flags {
        Some(s) => s,
        None if f_val.is_undefined() => String::new(),
        None => to_string_checked(vm, f_val)?,
    };
    alloc_regexp(vm, &source, &raw_flags)
}

fn regexp_compile(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| vm.heap.regexp(*h).is_some()) else {
        return Err(EcmaError::TypeError(
            "RegExp.prototype.compile called on incompatible receiver".into(),
        ));
    };
    if vm.effective_builtin_proto(h, vm.cur_realm.regexp_proto) != vm.cur_realm.regexp_proto {
        return Err(EcmaError::TypeError(
            "RegExp.prototype.compile cannot be called on a RegExp subclass".into(),
        ));
    }
    let pattern = args.first().copied().unwrap_or_else(JsValue::undefined);
    let flags_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    vm.push_root(this);
    vm.push_root(flags_arg);
    let (source, raw_flags) = if let Some(ph) = pattern.as_handle()
        && let Some(re) = vm.heap.regexp(ph)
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
            to_string_checked(vm, pattern)?
        };
        let fl = if flags_arg.is_undefined() {
            String::new()
        } else {
            to_string_checked(vm, flags_arg)?
        };
        (src, fl)
    };
    let compiled = compile_js_regexp(vm, &source, &raw_flags)?;
    if let Some(re) = vm.heap.regexp_mut(h) {
        *re = compiled;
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

fn advance_string_index_u16(units: &[u16], index: usize, unicode: bool) -> usize {
    if !unicode || index.saturating_add(1) >= units.len() {
        return index.saturating_add(1);
    }
    let first = units[index];
    let second = units[index + 1];
    if (0xD800..=0xDBFF).contains(&first) && (0xDC00..=0xDFFF).contains(&second) {
        index.saturating_add(2)
    } else {
        index.saturating_add(1)
    }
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

fn get_regexp_prop(vm: &mut Vm, rx: JsValue, name: &str) -> EcmaResult<JsValue> {
    if let Some(h) = rx.as_handle()
        && h.kind() == crate::value::HeapKind::RegExp
    {
        if vm.array_props_len > 0
            && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied()
            && let Some((val, desc)) = vm.heap.get_property_descriptor(bag, name, &vm.shapes)
        {
            return match desc.kind {
                crate::property::PropertyKind::Data => Ok(val),
                crate::property::PropertyKind::Accessor { getter, .. } => match getter {
                    Some(getter_fn) => vm.call_value(getter_fn, rx, &[]),
                    None => Ok(JsValue::undefined()),
                },
            };
        }
        let proto = vm.effective_builtin_proto(h, vm.cur_realm.regexp_proto);
        return vm.get_proto_property(proto, rx, name);
    }
    vm.get_property(rx, name)
}

fn get_regexp_flags(vm: &mut Vm, rx: JsValue) -> EcmaResult<JsValue> {
    get_regexp_prop(vm, rx, "flags")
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
            crate::value::HeapKind::RegExp if vm.array_props_len > 0 => vm
                .array_props
                .get(&h)
                .copied()
                .map(|crate::vm::ArrayPropBag::Obj(b)| b),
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

pub(super) fn set_regexp_last_index_strict(
    vm: &mut Vm,
    handle: Handle,
    next: usize,
) -> EcmaResult<()> {
    let next_val = Vm::number_to_value(next as f64);
    if vm.array_props_len > 0
        && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&handle).copied()
    {
        if check_last_index_descriptor(vm, JsValue::from_handle(handle), bag, next_val)? {
            return Ok(());
        }
        if vm
            .heap
            .get_property_descriptor(bag, "lastIndex", &vm.shapes)
            .is_some()
        {
            let _ = vm
                .heap
                .set_property(bag, "lastIndex", next_val, &mut vm.shapes)?;
        }
    }
    set_last_index(vm, handle, next);
    Ok(())
}

fn get_regexp_last_index_value(vm: &mut Vm, rx: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = rx.as_handle()
        && h.kind() == crate::value::HeapKind::RegExp
    {
        if vm.array_props_len > 0
            && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h).copied()
            && let Some((val, desc)) = vm
                .heap
                .get_property_descriptor(bag, "lastIndex", &vm.shapes)
        {
            return match desc.kind {
                crate::property::PropertyKind::Data => Ok(val),
                crate::property::PropertyKind::Accessor { getter, .. } => match getter {
                    Some(getter_fn) => vm.call_value(getter_fn, rx, &[]),
                    None => Ok(JsValue::undefined()),
                },
            };
        }
        if let Some(re) = vm.heap.regexp(h) {
            return Ok(Vm::number_to_value(re.last_index as f64));
        }
    }
    vm.get_property(rx, "lastIndex")
}

pub(super) fn get_regexp_last_index(
    vm: &mut Vm,
    this: JsValue,
    handle: Handle,
    raw: usize,
) -> EcmaResult<usize> {
    if vm.array_props_len > 0
        && let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&handle).copied()
        && let Some((val, desc)) = vm
            .heap
            .get_property_descriptor(bag, "lastIndex", &vm.shapes)
    {
        let li_val = match desc.kind {
            crate::property::PropertyKind::Data => val,
            crate::property::PropertyKind::Accessor { getter, .. } => match getter {
                Some(getter_fn) => vm.call_value(getter_fn, this, &[])?,
                None => JsValue::undefined(),
            },
        };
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

/// `ToString(val)` as a flat heap string. A string primitive is used in place.
fn subject_string(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = val.as_handle()
        && h.kind() == crate::value::HeapKind::String
    {
        let _ = vm.heap.flatten_string(h);
        return Ok(val);
    }
    vm.to_js_string_value(val)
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

pub(super) fn regexp_symbol_match(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.match] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s_val = subject_string(vm, s_raw)?;
    vm.push_root(s_val);
    if let Some(h) = crate::builtins::regexp_fast::unmodified(vm, this) {
        if !vm.heap.regexp(h).is_some_and(|re| re.global) {
            return regexp_exec(vm, this, &[s_val]);
        }
        if let Some(result) = crate::builtins::regexp_fast::match_global(vm, h, s_val)? {
            return Ok(result);
        }
    }
    let s = vm.format_value(s_val);

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    if !flags.contains('g') {
        return regexp_exec_abstract(vm, this, s_val);
    }

    let full_unicode = flags.contains('u') || flags.contains('v');
    set_last_index_strict(vm, this, JsValue::from_int(0))?;
    let mut matches = vm.rooted_vec();
    loop {
        vm.consume_fuel()?;
        vm.check_stop_signal()?;
        let result = regexp_exec_abstract(vm, this, s_val)?;
        if result.is_null() {
            if matches.is_empty(vm) {
                return Ok(JsValue::null());
            }
            let items = matches.take(vm);
            let arr = vm.heap.alloc_array(items)?;
            return Ok(JsValue::from_handle(arr));
        }
        let match_val = vm.get_property(result, "0")?;
        let match_str = to_string_checked(vm, match_val)?;
        let match_str_val = vm.heap.alloc_string(&match_str)?;
        matches.push(vm, match_str_val);
        if match_str.is_empty() {
            let li_val = get_regexp_last_index_value(vm, this)?;
            let this_index = to_length_checked(vm, li_val)?;
            let next_index = advance_string_index(&s, this_index, full_unicode);
            set_last_index_strict(vm, this, Vm::number_to_value(next_index as f64))?;
        }
    }
}

pub(super) fn regexp_symbol_search(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.search] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s_val = subject_string(vm, s_raw)?;
    vm.push_root(s_val);
    if let Some(h) = crate::builtins::regexp_fast::unmodified(vm, this)
        && let Some(result) = crate::builtins::regexp_fast::search(vm, h, s_val)?
    {
        return Ok(result);
    }

    let prev_last_index = get_regexp_last_index_value(vm, this)?;
    vm.push_root(prev_last_index);
    let zero = JsValue::from_int(0);
    if !same_value_js(vm, prev_last_index, zero) {
        set_last_index_strict(vm, this, zero)?;
    }

    let result = regexp_exec_abstract(vm, this, s_val)?;
    vm.push_root(result);
    let current_last_index = get_regexp_last_index_value(vm, this)?;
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
                        let cap_str = to_string_checked(vm, cap_val)?;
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

pub(super) fn regexp_symbol_replace(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.replace] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s_val = subject_string(vm, s_raw)?;
    vm.push_root(s_val);

    let replace_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let functional_replace = Vm::is_callable_value(replace_arg);
    let template_val = if functional_replace {
        replace_arg
    } else {
        subject_string(vm, replace_arg)?
    };
    vm.push_root(template_val);
    // Coercion above can run user code, so the guard comes after it.
    if let Some(h) = crate::builtins::regexp_fast::unmodified(vm, this)
        && let Some(result) =
            crate::builtins::regexp_fast::replace(vm, h, s_val, template_val, functional_replace)?
    {
        return Ok(result);
    }
    let s = vm.format_value(s_val);
    let length_s = s.encode_utf16().count();
    let replace_template = (!functional_replace).then(|| vm.format_value(template_val));

    let flags_val = get_regexp_prop(vm, this, "flags")?;
    let flags_str = to_string_checked(vm, flags_val)?;
    let global = flags_str.contains('g');
    let full_unicode = if global {
        let full_unicode = flags_str.contains('u') || flags_str.contains('v');
        set_last_index_strict(vm, this, JsValue::from_int(0))?;
        full_unicode
    } else {
        false
    };

    let mut results = vm.rooted_vec();
    loop {
        vm.consume_fuel()?;
        vm.check_stop_signal()?;
        let result = regexp_exec_abstract(vm, this, s_val)?;
        if result.is_null() {
            break;
        }
        results.push(vm, result);
        if !global {
            break;
        }
        let match_val = vm.get_property(result, "0")?;
        let match_str = to_string_checked(vm, match_val)?;
        if match_str.is_empty() {
            let li_val = get_regexp_last_index_value(vm, this)?;
            let this_index = to_length_checked(vm, li_val)?;
            let next_index = advance_string_index(&s, this_index, full_unicode);
            set_last_index_strict(vm, this, Vm::number_to_value(next_index as f64))?;
        }
    }

    let results_len = results.len(vm);
    let mut accumulated = String::new();
    let mut next_source_pos = 0_usize;
    for result_idx in 0..results_len {
        let Some(result) = results.get(vm, result_idx) else {
            break;
        };
        let iter_mark = vm.save_roots();
        let result_len_val = vm.get_property(result, "length")?;
        let result_len = to_length_checked(vm, result_len_val)?;
        let n_captures = result_len.saturating_sub(1);

        let matched_val = vm.get_property(result, "0")?;
        let matched = to_string_checked(vm, matched_val)?;
        let matched_js = vm.heap.alloc_string(&matched)?;
        vm.push_root(matched_js);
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
        let mut replacer_args = if functional_replace {
            let mut rv = vm.rooted_vec_with_capacity(n_captures + 4);
            rv.push(vm, matched_js);
            Some(rv)
        } else {
            None
        };
        for n in 1..=n_captures {
            let cap_n = vm.get_property(result, &n.to_string())?;
            if cap_n.is_undefined() {
                captures.push(None);
                if let Some(rv) = replacer_args.as_mut() {
                    rv.push(vm, JsValue::undefined());
                }
            } else {
                let cap_str = to_string_checked(vm, cap_n)?;
                if let Some(rv) = replacer_args.as_mut() {
                    let cap_js = vm.heap.alloc_string(&cap_str)?;
                    rv.push(vm, cap_js);
                }
                captures.push(Some(cap_str));
            }
        }

        let named_captures = vm.get_property(result, "groups")?;
        vm.push_root(named_captures);
        let replacement = if let Some(mut rv) = replacer_args {
            rv.push(vm, JsValue::from_f64(position as f64));
            rv.push(vm, s_val);
            if !named_captures.is_undefined() {
                rv.push(vm, named_captures);
            }
            let rep_val = vm.call_value_rooted(replace_arg, JsValue::undefined(), rv)?;
            to_string_checked(vm, rep_val)?
        } else {
            if named_captures.is_null() {
                return Err(EcmaError::TypeError(
                    "Cannot convert undefined or null to object".into(),
                ));
            }
            let tpl = replace_template.as_deref().unwrap_or("");
            get_substitution(vm, &matched, &s, position, &captures, named_captures, tpl)?
        };
        vm.restore_roots(iter_mark);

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

pub(super) fn regexp_string_iterator_next(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "Method %RegExpStringIteratorPrototype%.next called on incompatible receiver".into(),
        ));
    }
    let Some(this_h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Method %RegExpStringIteratorPrototype%.next called on incompatible receiver".into(),
        ));
    };
    let done_val = vm
        .heap
        .get_own_property(this_h, REGEXP_ITER_DONE, &vm.shapes);
    let Some(done) = done_val.and_then(|v| v.as_bool()) else {
        return Err(EcmaError::TypeError(
            "Method %RegExpStringIteratorPrototype%.next called on incompatible receiver".into(),
        ));
    };
    if done {
        return crate::builtins::make_iter_result(vm, JsValue::undefined(), true);
    }

    let matcher = vm.get_property(this, REGEXP_ITER_MATCHER)?;
    vm.push_root(matcher);
    let s_val = vm.get_property(this, REGEXP_ITER_STRING)?;
    vm.push_root(s_val);
    let global = vm
        .get_property(this, REGEXP_ITER_GLOBAL)?
        .as_bool()
        .unwrap_or(false);
    let full_unicode = vm
        .get_property(this, REGEXP_ITER_UNICODE)?
        .as_bool()
        .unwrap_or(false);

    // An unmodified matcher steps without reading anything back from the result array.
    let fast = crate::builtins::regexp_fast::unmodified(vm, matcher);
    let (match_val, empty) = match fast {
        Some(h) => {
            let _ = s_val.as_handle().and_then(|sh| vm.heap.flatten_string(sh));
            exec_to_array(vm, matcher, h, s_val)?
        }
        None => (regexp_exec_abstract(vm, matcher, s_val)?, false),
    };
    vm.push_root(match_val);
    if match_val.is_null() {
        vm.set_property(this, REGEXP_ITER_DONE, JsValue::from_bool(true))?;
        return crate::builtins::make_iter_result(vm, JsValue::undefined(), true);
    }
    if !global {
        vm.set_property(this, REGEXP_ITER_DONE, JsValue::from_bool(true))?;
        return crate::builtins::make_iter_result(vm, match_val, false);
    }
    let empty = if fast.is_some() {
        empty
    } else {
        let match_str_val = vm.get_property(match_val, "0")?;
        to_string_checked(vm, match_str_val)?.is_empty()
    };
    if empty {
        let li_val = get_regexp_last_index_value(vm, matcher)?;
        let this_index = to_length_checked(vm, li_val)?;
        let next_index = match s_val.as_handle().filter(|sh| vm.heap.string_is_utf16(*sh)) {
            Some(sh) => {
                let units = vm.heap.collect_utf16_units(sh);
                advance_string_index_u16(&units, this_index, full_unicode)
            }
            None => {
                let s_str = to_string_checked(vm, s_val)?;
                advance_string_index(&s_str, this_index, full_unicode)
            }
        };
        set_last_index_strict(vm, matcher, Vm::number_to_value(next_index as f64))?;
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
    let s_val = subject_string(vm, s_raw)?;
    vm.push_root(s_val);

    let default_ctor = vm
        .cur_realm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let ctor = species_constructor(vm, this, default_ctor, "RegExp.prototype[Symbol.matchAll]")?;
    vm.push_root(ctor);

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    let flags_arg = vm.heap.alloc_string(&flags)?;
    vm.push_root(flags_arg);
    let matcher = vm.exec_new_with_target(ctor, &[this, flags_arg], None)?;
    vm.push_root(matcher);

    let li_val = vm.get_property(this, "lastIndex")?;
    let last_index = to_length_checked(vm, li_val)?;
    set_last_index_strict(vm, matcher, Vm::number_to_value(last_index as f64))?;

    let global = flags.contains('g');
    let full_unicode = flags.contains('u') || flags.contains('v');

    let proto = super::iterator::regexp_string_iter_proto(vm).or(vm.cur_realm.iterator_proto);
    let iter = vm.heap.alloc_object(proto)?;
    let hidden_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, false),
    );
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

pub(super) fn regexp_symbol_split(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype[Symbol.split] called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s_val = subject_string(vm, s_raw)?;
    vm.push_root(s_val);

    let default_ctor = vm
        .cur_realm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let ctor = species_constructor(vm, this, default_ctor, "RegExp.prototype[Symbol.split]")?;
    vm.push_root(ctor);
    // The intrinsic splitter is unobservable. A `limit` needing coercion can run user code
    // between construction and matching, so it takes the generic path.
    let limit_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if crate::builtins::regexp_fast::is_intrinsic_ctor(vm, ctor)
        && (limit_arg.is_undefined() || limit_arg.is_number())
        && let Some(h) = crate::builtins::regexp_fast::unmodified(vm, this)
    {
        let lim = if limit_arg.is_undefined() {
            u32::MAX
        } else {
            to_uint32_checked(vm, limit_arg)?
        };
        if let Some(result) = crate::builtins::regexp_fast::split(vm, h, s_val, lim)? {
            return Ok(result);
        }
    }
    let s = vm.format_value(s_val);

    let flags_val = get_regexp_flags(vm, this)?;
    let flags = to_string_checked(vm, flags_val)?;
    let unicode_matching = flags.contains('u') || flags.contains('v');
    let new_flags = if flags.contains('y') {
        flags
    } else {
        format!("{flags}y")
    };
    let new_flags_val = vm.heap.alloc_string(&new_flags)?;
    vm.push_root(new_flags_val);
    let splitter = vm.exec_new_with_target(ctor, &[this, new_flags_val], None)?;
    vm.push_root(splitter);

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

    let mut out = vm.rooted_vec();
    let mut p = 0_usize;
    let mut q = 0_usize;
    while q < size {
        vm.consume_fuel()?;
        vm.check_stop_signal()?;
        set_last_index_strict(vm, splitter, Vm::number_to_value(q as f64))?;
        let z = regexp_exec_abstract(vm, splitter, s_val)?;
        if z.is_null() {
            q = advance_string_index(&s, q, unicode_matching);
            continue;
        }
        let iter_mark = vm.save_roots();
        vm.push_root(z);
        let e_val = vm.get_property(splitter, "lastIndex")?;
        let e = to_length_checked(vm, e_val)?.min(size);
        if e == p {
            vm.restore_roots(iter_mark);
            q = advance_string_index(&s, q, unicode_matching);
            continue;
        }
        let part = utf16_slice(&s, p, q);
        let part_val = vm.heap.alloc_string(part)?;
        out.push(vm, part_val);
        if out.len(vm) == lim as usize {
            let items = out.take(vm);
            let arr = vm.heap.alloc_array(items)?;
            return Ok(JsValue::from_handle(arr));
        }
        p = e;
        let z_len_val = vm.get_property(z, "length")?;
        let z_len = to_length_checked(vm, z_len_val)?;
        let number_of_captures = z_len.saturating_sub(1);
        for i in 1..=number_of_captures {
            let next_capture = vm.get_property(z, &i.to_string())?;
            out.push(vm, next_capture);
            if out.len(vm) == lim as usize {
                let items = out.take(vm);
                let arr = vm.heap.alloc_array(items)?;
                return Ok(JsValue::from_handle(arr));
            }
        }
        vm.restore_roots(iter_mark);
        q = p;
    }
    let tail = utf16_slice(&s, p, size);
    let tail_val = vm.heap.alloc_string(tail)?;
    out.push(vm, tail_val);
    let items = out.take(vm);
    let arr = vm.heap.alloc_array(items)?;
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

fn quantifier_brace_end(chars: &[char], start: usize) -> Option<usize> {
    let mut j = start + 1;
    let digits_start = j;
    while j < chars.len() && chars[j].is_ascii_digit() {
        j += 1;
    }
    if j == digits_start || j >= chars.len() {
        return None;
    }
    if chars[j] == '}' {
        return Some(j);
    }
    if chars[j] == ',' {
        j += 1;
        while j < chars.len() && chars[j].is_ascii_digit() {
            j += 1;
        }
        if j < chars.len() && chars[j] == '}' {
            return Some(j);
        }
    }
    None
}

fn try_surrogate_pair_u_escape(chars: &[char], i: usize) -> Option<char> {
    if i + 11 >= chars.len()
        || chars[i] != '\\'
        || chars[i + 1] != 'u'
        || chars[i + 6] != '\\'
        || chars[i + 7] != 'u'
    {
        return None;
    }
    let mut hi = 0u32;
    for &c in &chars[i + 2..i + 6] {
        hi = (hi << 4) | c.to_digit(16)?;
    }
    if !(0xD800..=0xDBFF).contains(&hi) {
        return None;
    }
    let mut lo = 0u32;
    for &c in &chars[i + 8..i + 12] {
        lo = (lo << 4) | c.to_digit(16)?;
    }
    if !(0xDC00..=0xDFFF).contains(&lo) {
        return None;
    }
    char::from_u32(0x10000 + (((hi - 0xD800) << 10) | (lo - 0xDC00)))
}

fn try_normalize_braced_u_escape(chars: &[char], i: usize) -> Option<(String, usize)> {
    if chars.get(i) != Some(&'\\')
        || chars.get(i + 1) != Some(&'u')
        || chars.get(i + 2) != Some(&'{')
    {
        return None;
    }
    let start = i + 3;
    let mut j = start;
    while j < chars.len() && chars[j] != '}' {
        if !chars[j].is_ascii_hexdigit() {
            return None;
        }
        j += 1;
    }
    if j == start || j >= chars.len() {
        return None;
    }
    let mut first_nz = start;
    while first_nz + 1 < j && chars[first_nz] == '0' {
        first_nz += 1;
    }
    let trimmed_len = j - first_nz;
    if trimmed_len > 6 {
        return None;
    }
    let mut val = 0_u32;
    for &c in &chars[first_nz..j] {
        let digit = c.to_digit(16)?;
        val = (val << 4) | digit;
    }
    if val > 0x10_FFFF {
        return None;
    }
    if (0xD800..=0xDFFF).contains(&val) {
        let mapped = utf16_unit_to_pua_char(val as u16);
        return Some((format!("\\u{{{:X}}}", mapped as u32), j + 1 - i));
    }
    if first_nz == start {
        return None;
    }
    let mut rep = String::with_capacity(trimmed_len + 4);
    rep.push_str("\\u{");
    for &c in &chars[first_nz..j] {
        rep.push(c);
    }
    rep.push('}');
    Some((rep, j + 1 - i))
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

/// Returns `true` if `source` contains a lone surrogate escape (`\uD800`..`\uDFFF`
/// not forming a surrogate pair, or `\u{D800}`..`\u{DFFF}`).
pub(super) fn pattern_has_surrogate_escape(source: &str) -> bool {
    if !source.contains("\\u") {
        return false;
    }
    let chars: Vec<char> = source.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\\' {
            if try_surrogate_pair_u_escape(&chars, i).is_some() {
                i += 12;
                continue;
            }
            if try_surrogate_u_escape(&chars, i) {
                return true;
            }
            if chars.get(i + 1) == Some(&'u') && chars.get(i + 2) == Some(&'{') {
                let start = i + 3;
                let mut j = start;
                let mut val = 0u32;
                let mut ok = false;
                while j < chars.len() && chars[j] != '}' {
                    if let Some(d) = chars[j].to_digit(16) {
                        val = val.saturating_mul(16).saturating_add(d);
                        ok = true;
                        j += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && j < chars.len() && (0xD800..=0xDFFF).contains(&val) {
                    return true;
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    false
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
        ("ASCII", false, true) => "\\x00-\\x7F",
        ("ASCII", false, false) => "[\\x00-\\x7F]",
        _ => return None,
    };
    Some((mapped, len))
}

const JS_WHITESPACE_CLASS_BODY: &str = "\\t\\x0B\\x0C\\x20\\xA0\\u{FEFF}\\r\\n\\u{2028}\\u{2029}\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}";
const JS_WHITESPACE_CLASS: &str = "[\\t\\x0B\\x0C\\x20\\xA0\\u{FEFF}\\r\\n\\u{2028}\\u{2029}\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]";
const JS_NON_WHITESPACE_CLASS: &str = "[^\\t\\x0B\\x0C\\x20\\xA0\\u{FEFF}\\r\\n\\u{2028}\\u{2029}\\u{1680}\\u{2000}-\\u{200A}\\u{202F}\\u{205F}\\u{3000}]";
const JS_UI_WORD_CLASS_BODY: &str = "a-zA-Z0-9_\\u{017F}\\u{212A}";
const JS_UI_WORD_CLASS: &str = "[a-zA-Z0-9_\\u{017F}\\u{212A}]";
const JS_UI_NON_WORD_CLASS: &str = "[^a-zA-Z0-9_\\u{017F}\\u{212A}]";
const JS_UI_WORD_BOUNDARY: &str = "(?:(?<=[a-zA-Z0-9_\\u{017F}\\u{212A}])(?![a-zA-Z0-9_\\u{017F}\\u{212A}])|(?<![a-zA-Z0-9_\\u{017F}\\u{212A}])(?=[a-zA-Z0-9_\\u{017F}\\u{212A}]))";
const JS_UI_NON_WORD_BOUNDARY: &str = "(?:(?<=[a-zA-Z0-9_\\u{017F}\\u{212A}])(?=[a-zA-Z0-9_\\u{017F}\\u{212A}])|(?<![a-zA-Z0-9_\\u{017F}\\u{212A}])(?![a-zA-Z0-9_\\u{017F}\\u{212A}]))";

/// Returns `true` if `chars[i..]` starts with the literal surrogate-pair class sequence
/// `[\ud800-\udbff][\udc00-\udfff]` (case-insensitive ASCII).
fn starts_with_surrogate_pair_class(chars: &[char], i: usize) -> bool {
    const NEEDLE: &[u8] = b"[\\ud800-\\udbff][\\udc00-\\udfff]";
    if i + NEEDLE.len() > chars.len() {
        return false;
    }
    chars[i..i + NEEDLE.len()]
        .iter()
        .zip(NEEDLE.iter())
        .all(|(&c, &b)| c.is_ascii() && (c as u8).eq_ignore_ascii_case(&b))
}

fn has_ascii_hex_digits(chars: &[char], start: usize, count: usize) -> bool {
    start + count <= chars.len()
        && chars[start..start + count]
            .iter()
            .all(char::is_ascii_hexdigit)
}

/// Length of what follows `\x`, `\u` or `\c` in a complete escape, or 0. `\u{...}` is an
/// escape only in Unicode mode.
fn escape_tail_len(chars: &[char], start: usize, kind: char, unicode: bool) -> usize {
    let rest = &chars[start..];
    let hex = rest.iter().take_while(|c| c.is_ascii_hexdigit()).count();
    match kind {
        'x' if hex >= 2 => 2,
        'u' if hex >= 4 => 4,
        'u' if unicode && rest.first() == Some(&'{') => {
            rest.iter().position(|&c| c == '}').map_or(0, |end| end + 1)
        }
        'c' if rest.first().is_some_and(char::is_ascii_alphabetic) => 1,
        _ => 0,
    }
}

/// Encodes a single UTF-16 code unit into a unique valid Rust `char`.
/// Non-surrogate BMP code units map to themselves; surrogates `0xD800..=0xDFFF`
/// map bijectively into Plane 16 (`0x10_0000..=0x10_07FF`).
#[inline]
pub(super) const fn utf16_unit_to_pua_char(unit: u16) -> char {
    if unit >= 0xD800 && unit <= 0xDFFF {
        match char::from_u32(0x10_0000 + (unit as u32 - 0xD800)) {
            Some(c) => c,
            None => '\u{FFFD}',
        }
    } else {
        match char::from_u32(unit as u32) {
            Some(c) => c,
            None => '\u{FFFD}',
        }
    }
}

/// Encodes a flat UTF-8 string into Plane-16 UTF-16 code-unit representation
/// if and only if it contains at least one astral character (`> U+FFFF`).
pub(super) fn encode_str_to_pua_if_astral(s: &str) -> Option<String> {
    if !s.chars().any(|c| (c as u32) > 0xFFFF) {
        return None;
    }
    let mut out = String::with_capacity(s.len() + 16);
    let mut buf = [0u16; 2];
    for ch in s.chars() {
        if (ch as u32) <= 0xFFFF {
            out.push(ch);
        } else {
            for &mut u in ch.encode_utf16(&mut buf) {
                out.push(utf16_unit_to_pua_char(u));
            }
        }
    }
    Some(out)
}

/// ECMAScript §22.2.2.8.2 non-Unicode `Canonicalize(ch)` for BMP code points.
/// Notably, non-ASCII characters whose uppercase is ASCII (e.g. U+017F `ſ` -> `S`,
/// U+212A `K` -> `K`) do NOT fold to ASCII.
fn non_u_canonicalize(ch: char) -> char {
    let cp = ch as u32;
    if cp > 0xFFFF {
        return ch;
    }
    let mut upper_iter = ch.to_uppercase();
    let Some(upper) = upper_iter.next() else {
        return ch;
    };
    if upper_iter.next().is_some() || (upper as u32) > 0xFFFF {
        return ch;
    }
    if cp >= 0x80 && (upper as u32) < 0x80 {
        return ch;
    }
    upper
}

static NON_U_CASE_FOLDS: LazyLock<FxHashMap<char, Box<[char]>>> = LazyLock::new(|| {
    let mut groups: FxHashMap<char, Vec<char>> = FxHashMap::default();
    for cp in 0x0080u32..=0xFFFFu32 {
        if (0xD800..=0xDFFF).contains(&cp) {
            continue;
        }
        if let Some(ch) = char::from_u32(cp) {
            let canon = non_u_canonicalize(ch);
            groups.entry(canon).or_default().push(ch);
        }
    }
    let mut map: FxHashMap<char, Box<[char]>> = FxHashMap::default();
    for (_, group) in groups {
        if group.len() > 1 {
            let boxed: Box<[char]> = group.into_boxed_slice();
            for &ch in boxed.iter() {
                map.insert(ch, boxed.clone());
            }
        }
    }
    map
});

fn push_escaped_class_char(out: &mut String, ch: char) {
    match ch {
        '\\' | ']' | '[' | '-' | '^' => {
            out.push('\\');
            out.push(ch);
        }
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        c if (c as u32) > 0x7F => {
            let _ = write!(out, "\\u{{{:X}}}", c as u32);
        }
        c => out.push(c),
    }
}

#[inline]
fn push_non_u_pua_char(out: &mut String, ch: char) {
    if (ch as u32) <= 0xFFFF {
        out.push(ch);
    } else {
        let mut buf = [0u16; 2];
        for &mut u in ch.encode_utf16(&mut buf) {
            out.push(utf16_unit_to_pua_char(u));
        }
    }
}

fn push_non_u_folded_char(out: &mut String, ch: char, in_class: bool) {
    if (ch as u32) > 0xFFFF {
        push_non_u_pua_char(out, ch);
        return;
    }
    if ch.is_ascii_alphabetic() {
        let lo = ch.to_ascii_lowercase();
        let hi = ch.to_ascii_uppercase();
        if in_class {
            out.push(lo);
            out.push(hi);
        } else {
            out.push('[');
            out.push(lo);
            out.push(hi);
            out.push(']');
        }
        return;
    }
    if (ch as u32) >= 0x80
        && let Some(eq) = NON_U_CASE_FOLDS.get(&ch)
    {
        if !in_class {
            out.push('[');
        }
        for &c in eq.iter() {
            let _ = write!(out, "\\u{{{:X}}}", c as u32);
        }
        if !in_class {
            out.push(']');
        }
        return;
    }
    if in_class {
        push_escaped_class_char(out, ch);
    } else if (ch as u32) > 0xFFFF {
        let _ = write!(out, "\\u{{{:X}}}", ch as u32);
    } else {
        out.push(ch);
    }
}

/// Sorted `(code_point, partner)` pairs for Unicode simple case folding (ECMAScript `/iu` and `/iv`).
static U_CASE_FOLD_PAIRS: LazyLock<Box<[(u32, u32)]>> = LazyLock::new(|| {
    let mut groups: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    for cp in 0x0000u32..=0x10_FFFFu32 {
        let Some(ch) = char::from_u32(cp) else {
            continue;
        };
        let folded = v_simple_case_fold_char(ch) as u32;
        groups.entry(folded).or_default().push(cp);
    }
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for (_, group) in groups {
        if group.len() > 1 {
            for &a in &group {
                for &b in &group {
                    if a != b {
                        pairs.push((a, b));
                    }
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs.into_boxed_slice()
});

fn emit_sorted_char_extras(out: &mut String, mut extras: Vec<char>) {
    if extras.is_empty() {
        return;
    }
    extras.sort_unstable();
    extras.dedup();
    let mut idx = 0;
    while idx < extras.len() {
        let start = extras[idx];
        let mut end = start;
        while idx + 1 < extras.len() && (extras[idx + 1] as u32) == (end as u32) + 1 {
            idx += 1;
            end = extras[idx];
        }
        if start == end {
            push_escaped_class_char(out, start);
        } else if (end as u32) == (start as u32) + 1 {
            push_escaped_class_char(out, start);
            push_escaped_class_char(out, end);
        } else {
            push_escaped_class_char(out, start);
            out.push('-');
            push_escaped_class_char(out, end);
        }
        idx += 1;
    }
}

/// Appends Unicode simple case-fold partners of characters in `lo..=hi` that lie outside
/// `lo..=hi` when the range span is `>= 0x1000` (ranges `< 0x1000` are already folded by `regexr`).
fn push_u_folded_range_extras(out: &mut String, lo: char, hi: char) {
    if lo > hi {
        return;
    }
    let lo_cp = lo as u32;
    let hi_cp = hi as u32;
    if hi_cp.saturating_sub(lo_cp) < 0x1000 {
        return;
    }
    let pairs = &*U_CASE_FOLD_PAIRS;
    let start = pairs.partition_point(|&(cp, _)| cp < lo_cp);
    let end = pairs.partition_point(|&(cp, _)| cp <= hi_cp);
    let mut extras: Vec<char> = Vec::new();
    for &(_, partner_cp) in &pairs[start..end] {
        if (partner_cp < lo_cp || partner_cp > hi_cp)
            && let Some(partner) = char::from_u32(partner_cp)
        {
            extras.push(partner);
        }
    }
    emit_sorted_char_extras(out, extras);
}

/// Appends the non-`u` case-folded partners of characters in `lo..=hi` that lie outside `lo..=hi`.
fn push_non_u_folded_range_extras(out: &mut String, lo: char, hi: char) {
    if lo > hi {
        return;
    }
    let mut extras: Vec<char> = Vec::new();
    let lo_cp = lo as u32;
    let hi_cp = (hi as u32).min(0xFFFF);
    for cp in lo_cp..=hi_cp {
        if (0xD800..=0xDFFF).contains(&cp) {
            continue;
        }
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        if c.is_ascii_alphabetic() {
            let partner = if c.is_ascii_lowercase() {
                c.to_ascii_uppercase()
            } else {
                c.to_ascii_lowercase()
            };
            if partner < lo || partner > hi {
                extras.push(partner);
            }
        } else if cp >= 0x80
            && let Some(eq) = NON_U_CASE_FOLDS.get(&c)
        {
            for &partner in eq.iter() {
                if partner < lo || partner > hi {
                    extras.push(partner);
                }
            }
        }
    }
    if extras.is_empty() {
        return;
    }
    extras.sort_unstable();
    extras.dedup();
    let mut idx = 0;
    while idx < extras.len() {
        let start = extras[idx];
        let mut end = start;
        while idx + 1 < extras.len() && (extras[idx + 1] as u32) == (end as u32) + 1 {
            idx += 1;
            end = extras[idx];
        }
        if start == end {
            push_escaped_class_char(out, start);
        } else if (end as u32) == (start as u32) + 1 {
            push_escaped_class_char(out, start);
            push_escaped_class_char(out, end);
        } else {
            push_escaped_class_char(out, start);
            out.push('-');
            push_escaped_class_char(out, end);
        }
        idx += 1;
    }
}

fn try_parse_u16_hex_escape(chars: &[char], i: usize) -> Option<(u16, usize)> {
    if i + 1 >= chars.len() || chars[i] != '\\' {
        return None;
    }
    match chars[i + 1] {
        'x' if i + 3 < chars.len() => {
            let mut val = 0u16;
            for &c in &chars[i + 2..i + 4] {
                val = (val << 4) | (c.to_digit(16)? as u16);
            }
            Some((val, 4))
        }
        'u' if i + 5 < chars.len() => {
            let mut val = 0u16;
            for &c in &chars[i + 2..i + 6] {
                val = (val << 4) | (c.to_digit(16)? as u16);
            }
            Some((val, 6))
        }
        _ => None,
    }
}

fn translate_js_pattern(
    source: &str,
    has_u_or_v: bool,
    initial_ignore_case: bool,
    initial_multiline: bool,
    initial_dot_all: bool,
) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len() + 8);
    let mut i = 0;
    let mut in_class = false;
    let mut at_class_start = false;
    let mut after_shorthand = false;
    let mut expecting_range_end = false;
    let mut after_range = false;
    let mut range_start_char: Option<char> = None;
    let mut last_class_char: Option<char> = None;
    let mut pending_range_extras: Option<(char, char)> = None;
    let mut can_quantify = false;
    let mut ignore_case = initial_ignore_case;
    let mut dot_all = initial_dot_all;
    let mut multiline = initial_multiline;
    let mut flag_stack: Vec<(bool, bool, bool)> = Vec::new();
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
                    expecting_range_end = false;
                    after_range = false;
                    last_class_char = None;
                    range_start_char = None;
                }
                '\\' if has_u_or_v && try_normalize_braced_u_escape(&chars, i).is_some() => {
                    if let Some((rep, len)) = try_normalize_braced_u_escape(&chars, i) {
                        out.push_str(&rep);
                        i += len;
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    after_range = expecting_range_end;
                    expecting_range_end = false;
                    last_class_char = None;
                    range_start_char = None;
                }
                '\\' if has_u_or_v && try_surrogate_pair_u_escape(&chars, i).is_some() => {
                    if let Some(paired) = try_surrogate_pair_u_escape(&chars, i) {
                        out.push_str(&format!("\\u{{{:X}}}", paired as u32));
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    after_range = expecting_range_end;
                    expecting_range_end = false;
                    last_class_char = None;
                    range_start_char = None;
                    i += 12;
                }
                '\\' if try_surrogate_u_escape(&chars, i) => {
                    if let Some((unit, _)) = try_parse_u16_hex_escape(&chars, i) {
                        let mapped = utf16_unit_to_pua_char(unit);
                        let _ = write!(out, "\\u{{{:X}}}", mapped as u32);
                        if !has_u_or_v
                            && expecting_range_end
                            && let Some(lo) = range_start_char.take()
                        {
                            pending_range_extras = Some((lo, mapped));
                        }
                        last_class_char = (!expecting_range_end).then_some(mapped);
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    after_range = expecting_range_end;
                    expecting_range_end = false;
                    i += 6;
                }
                '\\' if try_octal_class_escape(&chars, i).is_some() => {
                    if let Some((byte, len)) = try_octal_class_escape(&chars, i) {
                        let c = byte as char;
                        if !has_u_or_v && ignore_case && !expecting_range_end {
                            out.push_str(&format!("\\x{byte:02x}"));
                            if c.is_ascii_alphabetic() {
                                let p = if c.is_ascii_lowercase() {
                                    c.to_ascii_uppercase()
                                } else {
                                    c.to_ascii_lowercase()
                                };
                                out.push(p);
                            }
                        } else {
                            out.push_str(&format!("\\x{byte:02x}"));
                        }
                        if expecting_range_end {
                            if !has_u_or_v
                                && ignore_case
                                && let Some(lo) = range_start_char.take()
                            {
                                pending_range_extras = Some((lo, c));
                            }
                            last_class_char = None;
                        } else {
                            last_class_char = Some(c);
                        }
                        i += len;
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    after_range = expecting_range_end;
                    expecting_range_end = false;
                }
                '\\' if !has_u_or_v && try_parse_u16_hex_escape(&chars, i).is_some() => {
                    if let Some((unit, len)) = try_parse_u16_hex_escape(&chars, i) {
                        let c = utf16_unit_to_pua_char(unit);
                        if ignore_case && !expecting_range_end && chars.get(i + len) != Some(&'-') {
                            push_non_u_folded_char(&mut out, c, true);
                        } else if (c as u32) > 0x7F {
                            let _ = write!(out, "\\u{{{:X}}}", c as u32);
                        } else {
                            out.extend(&chars[i..i + len]);
                        }
                        if expecting_range_end {
                            if ignore_case && let Some(lo) = range_start_char.take() {
                                pending_range_extras = Some((lo, c));
                            }
                            last_class_char = None;
                        } else {
                            last_class_char = Some(c);
                        }
                        i += len;
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    after_range = expecting_range_end;
                    expecting_range_end = false;
                }
                '\\' if i + 1 < chars.len() => {
                    let next = chars[i + 1];
                    if next == '/' {
                        out.push('/');
                        after_shorthand = false;
                    } else if next == '\n' {
                        out.push_str("\\n");
                        after_shorthand = false;
                    } else if next == '\r' {
                        out.push_str("\\r");
                        after_shorthand = false;
                    } else if next == '\u{2028}' {
                        out.push_str("\\u{2028}");
                        after_shorthand = false;
                    } else if next == '\u{2029}' {
                        out.push_str("\\u{2029}");
                        after_shorthand = false;
                    } else if next == 's' {
                        out.push_str(JS_WHITESPACE_CLASS_BODY);
                        after_shorthand = true;
                    } else if next == 'w' && has_u_or_v && ignore_case {
                        out.push_str(JS_UI_WORD_CLASS_BODY);
                        after_shorthand = true;
                    } else if !has_u_or_v && next == 'c' {
                        if let Some(&ctrl) = chars.get(i + 2) {
                            if ctrl.is_ascii_alphabetic() {
                                out.push_str("\\c");
                                out.push(ctrl);
                                after_shorthand = false;
                                at_class_start = false;
                                after_range = expecting_range_end;
                                expecting_range_end = false;
                                last_class_char = None;
                                range_start_char = None;
                                i += 3;
                                continue;
                            } else if ctrl.is_ascii_digit() || ctrl == '_' {
                                let byte = (ctrl as u8) & 0x1F;
                                out.push_str(&format!("\\x{byte:02x}"));
                                after_shorthand = false;
                                at_class_start = false;
                                after_range = expecting_range_end;
                                expecting_range_end = false;
                                last_class_char = None;
                                range_start_char = None;
                                i += 3;
                                continue;
                            }
                        }
                        out.push_str("\\\\c");
                        after_shorthand = false;
                    } else if !has_u_or_v && next == 'x' && !has_ascii_hex_digits(&chars, i + 2, 2)
                    {
                        out.push('x');
                        after_shorthand = false;
                    } else if !has_u_or_v && next == 'u' && !has_ascii_hex_digits(&chars, i + 2, 4)
                    {
                        out.push('u');
                        after_shorthand = false;
                    } else if !has_u_or_v
                        && !matches!(
                            next,
                            '^' | '-'
                                | ']'
                                | '['
                                | '\\'
                                | 'b'
                                | 'f'
                                | 'n'
                                | 'r'
                                | 't'
                                | 'v'
                                | 'd'
                                | 'D'
                                | 's'
                                | 'S'
                                | 'w'
                                | 'W'
                                | 'c'
                                | 'x'
                                | 'u'
                                | '0'
                        )
                    {
                        if ignore_case && !expecting_range_end && chars.get(i + 2) != Some(&'-') {
                            push_non_u_folded_char(&mut out, next, true);
                        } else {
                            push_non_u_pua_char(&mut out, next);
                        }
                        after_shorthand = false;
                    } else {
                        out.push('\\');
                        out.push(next);
                        after_shorthand = matches!(next, 'w' | 'W' | 'd' | 'D' | 's' | 'S');
                    }
                    at_class_start = false;
                    after_range = !after_shorthand && expecting_range_end;
                    expecting_range_end = false;
                    last_class_char = None;
                    range_start_char = None;
                    i += 2;
                    // Copy the rest too, so the whole escape counts as one class atom.
                    let tail = escape_tail_len(&chars, i, next, has_u_or_v);
                    out.extend(&chars[i..i + tail]);
                    i += tail;
                }
                '-' => {
                    let at_end = i + 1 < chars.len() && chars[i + 1] == ']';
                    let before_shorthand = !has_u_or_v
                        && i + 2 < chars.len()
                        && chars[i + 1] == '\\'
                        && matches!(chars[i + 2], 'd' | 'D' | 'w' | 'W' | 's' | 'S');
                    if expecting_range_end {
                        out.push_str("\\-");
                        expecting_range_end = false;
                        after_range = true;
                        range_start_char = None;
                        last_class_char = None;
                    } else if at_class_start
                        || after_shorthand
                        || after_range
                        || at_end
                        || before_shorthand
                    {
                        out.push_str("\\-");
                        after_range = false;
                        range_start_char = None;
                        last_class_char = None;
                    } else {
                        out.push('-');
                        expecting_range_end = true;
                        after_range = false;
                        range_start_char = last_class_char;
                        last_class_char = None;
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
                    after_range = expecting_range_end;
                    expecting_range_end = false;
                    last_class_char = Some('[');
                    range_start_char = None;
                    i += 1;
                }
                ']' => {
                    if let Some((lo, hi)) = pending_range_extras.take() {
                        if has_u_or_v {
                            push_u_folded_range_extras(&mut out, lo, hi);
                        } else {
                            push_non_u_folded_range_extras(&mut out, lo, hi);
                        }
                    }
                    in_class = false;
                    at_class_start = false;
                    after_shorthand = false;
                    expecting_range_end = false;
                    after_range = false;
                    last_class_char = None;
                    range_start_char = None;
                    can_quantify = true;
                    out.push(']');
                    i += 1;
                }
                _ => {
                    if let Some((lo, hi)) = pending_range_extras.take() {
                        if has_u_or_v {
                            push_u_folded_range_extras(&mut out, lo, hi);
                        } else {
                            push_non_u_folded_range_extras(&mut out, lo, hi);
                        }
                    }
                    if !has_u_or_v && ignore_case {
                        if expecting_range_end {
                            out.push(ch);
                            if let Some(lo) = range_start_char.take() {
                                pending_range_extras = Some((lo, ch));
                            }
                            last_class_char = None;
                        } else if chars.get(i + 1) == Some(&'-')
                            && chars.get(i + 2).is_some_and(|&c| c != ']')
                        {
                            out.push(ch);
                            last_class_char = Some(ch);
                        } else {
                            push_non_u_folded_char(&mut out, ch, true);
                            last_class_char = Some(ch);
                        }
                    } else if !has_u_or_v && (ch as u32) > 0xFFFF {
                        push_non_u_pua_char(&mut out, ch);
                        last_class_char = None;
                    } else {
                        out.push(ch);
                        if has_u_or_v
                            && ignore_case
                            && expecting_range_end
                            && let Some(lo) = range_start_char.take()
                        {
                            pending_range_extras = Some((lo, ch));
                        }
                        last_class_char = (!expecting_range_end).then_some(ch);
                    }
                    at_class_start = false;
                    after_shorthand = false;
                    after_range = expecting_range_end;
                    expecting_range_end = false;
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
                    can_quantify = true;
                }
                '\\' if has_u_or_v && try_normalize_braced_u_escape(&chars, i).is_some() => {
                    if let Some((rep, len)) = try_normalize_braced_u_escape(&chars, i) {
                        out.push_str(&rep);
                        i += len;
                    }
                    can_quantify = true;
                }
                '\\' if has_u_or_v && try_surrogate_pair_u_escape(&chars, i).is_some() => {
                    if let Some(paired) = try_surrogate_pair_u_escape(&chars, i) {
                        out.push_str(&format!("\\u{{{:X}}}", paired as u32));
                    }
                    i += 12;
                    can_quantify = true;
                }
                '\\' if try_surrogate_u_escape(&chars, i) => {
                    if let Some((unit, _)) = try_parse_u16_hex_escape(&chars, i) {
                        let mapped = utf16_unit_to_pua_char(unit);
                        let _ = write!(out, "\\u{{{:X}}}", mapped as u32);
                    }
                    i += 6;
                    can_quantify = true;
                }
                '\\' if !has_u_or_v && try_parse_u16_hex_escape(&chars, i).is_some() => {
                    if let Some((unit, len)) = try_parse_u16_hex_escape(&chars, i) {
                        let c = utf16_unit_to_pua_char(unit);
                        if ignore_case {
                            push_non_u_folded_char(&mut out, c, false);
                        } else if (c as u32) > 0x7F {
                            let _ = write!(out, "\\u{{{:X}}}", c as u32);
                        } else {
                            out.extend(&chars[i..i + len]);
                        }
                        i += len;
                    }
                    can_quantify = true;
                }
                '\\' if i + 1 < chars.len() => {
                    let next = chars[i + 1];
                    if next == '/' {
                        out.push('/');
                        i += 2;
                    } else if next == '\n' {
                        out.push_str("\\n");
                        i += 2;
                    } else if next == '\r' {
                        out.push_str("\\r");
                        i += 2;
                    } else if next == '\u{2028}' {
                        out.push_str("\\u{2028}");
                        i += 2;
                    } else if next == '\u{2029}' {
                        out.push_str("\\u{2029}");
                        i += 2;
                    } else if next == 'A' || next == 'z' {
                        if has_u_or_v {
                            out.push('\\');
                            out.push(next);
                        } else if ignore_case {
                            push_non_u_folded_char(&mut out, next, false);
                        } else {
                            out.push(next);
                        }
                        i += 2;
                    } else if next == 'Z' {
                        if has_u_or_v {
                            out.push_str(r"(?=(?:\r\n|[\r\n\u{2028}\u{2029}])?\z)");
                        } else if ignore_case {
                            push_non_u_folded_char(&mut out, 'Z', false);
                        } else {
                            out.push('Z');
                        }
                        i += 2;
                    } else if next == 's' {
                        out.push_str(JS_WHITESPACE_CLASS);
                        i += 2;
                    } else if next == 'S' {
                        out.push_str(JS_NON_WHITESPACE_CLASS);
                        i += 2;
                    } else if next == 'w' && has_u_or_v && ignore_case {
                        out.push_str(JS_UI_WORD_CLASS);
                        i += 2;
                    } else if next == 'W' && has_u_or_v && ignore_case {
                        out.push_str(JS_UI_NON_WORD_CLASS);
                        i += 2;
                    } else if next == 'b' && has_u_or_v && ignore_case {
                        out.push_str(JS_UI_WORD_BOUNDARY);
                        i += 2;
                    } else if next == 'B' && has_u_or_v && ignore_case {
                        out.push_str(JS_UI_NON_WORD_BOUNDARY);
                        i += 2;
                    } else if has_u_or_v
                        && matches!(next, 'p' | 'P' | 'u')
                        && i + 2 < chars.len()
                        && chars[i + 2] == '{'
                    {
                        let mut j = i + 3;
                        while j < chars.len() && chars[j] != '}' {
                            j += 1;
                        }
                        if j < chars.len() {
                            let is_lu = ignore_case
                                && matches!(next, 'p' | 'P')
                                && chars[i + 3..j].iter().eq(['L', 'u'].iter());
                            if is_lu {
                                if next == 'p' {
                                    out.push_str(r"(?:\p{Lu}|\p{Ll}|\p{Lt})");
                                } else {
                                    out.push_str(r"(?:\P{Lu}|[a-z])");
                                }
                            } else {
                                for &c in &chars[i..=j] {
                                    out.push(c);
                                }
                            }
                            i = j + 1;
                        } else {
                            out.push('\\');
                            out.push(next);
                            i += 2;
                        }
                    } else if !has_u_or_v && next == 'c' {
                        if let Some(&ctrl) = chars.get(i + 2)
                            && ctrl.is_ascii_alphabetic()
                        {
                            out.push_str("\\c");
                            out.push(ctrl);
                            i += 3;
                        } else {
                            out.push_str("\\\\c");
                            i += 2;
                        }
                    } else if !has_u_or_v && next == 'x' && !has_ascii_hex_digits(&chars, i + 2, 2)
                    {
                        if ignore_case {
                            out.push_str("[xX]");
                        } else {
                            out.push('x');
                        }
                        i += 2;
                    } else if !has_u_or_v && next == 'u' && !has_ascii_hex_digits(&chars, i + 2, 4)
                    {
                        if ignore_case {
                            out.push_str("[uU]");
                        } else {
                            out.push('u');
                        }
                        i += 2;
                    } else if !has_u_or_v && next == 'k' && chars.get(i + 2) != Some(&'<') {
                        if ignore_case {
                            out.push_str("[kK]");
                        } else {
                            out.push('k');
                        }
                        i += 2;
                    } else if !has_u_or_v
                        && !matches!(
                            next,
                            '^' | '$'
                                | '\\'
                                | '.'
                                | '*'
                                | '+'
                                | '?'
                                | '('
                                | ')'
                                | '['
                                | ']'
                                | '{'
                                | '}'
                                | '|'
                                | 'b'
                                | 'B'
                                | 'f'
                                | 'n'
                                | 'r'
                                | 't'
                                | 'v'
                                | 'd'
                                | 'D'
                                | 's'
                                | 'S'
                                | 'w'
                                | 'W'
                                | 'c'
                                | 'x'
                                | 'u'
                                | 'k'
                                | '0'..='9'
                        )
                    {
                        if ignore_case {
                            push_non_u_folded_char(&mut out, next, false);
                        } else {
                            push_non_u_pua_char(&mut out, next);
                        }
                        i += 2;
                    } else {
                        out.push('\\');
                        out.push(next);
                        i += 2;
                    }
                    can_quantify = true;
                }
                '{' => {
                    if let Some(end) = quantifier_brace_end(&chars, i)
                        && (has_u_or_v || can_quantify)
                    {
                        for &c in &chars[i..=end] {
                            out.push(c);
                        }
                        i = end + 1;
                        can_quantify = false;
                    } else if !has_u_or_v {
                        out.push_str("\\{");
                        i += 1;
                        can_quantify = true;
                    } else {
                        out.push('{');
                        i += 1;
                        can_quantify = false;
                    }
                }
                '}' => {
                    if !has_u_or_v {
                        out.push_str("\\}");
                        can_quantify = true;
                    } else {
                        out.push('}');
                    }
                    i += 1;
                }
                ']' => {
                    if !has_u_or_v {
                        out.push_str("\\]");
                        can_quantify = true;
                    } else {
                        out.push(']');
                    }
                    i += 1;
                }
                '(' => {
                    flag_stack.push((ignore_case, dot_all, multiline));
                    out.push('(');
                    i += 1;
                    can_quantify = false;
                    if i < chars.len() && chars[i] == '?' {
                        out.push('?');
                        i += 1;
                        if i < chars.len() {
                            match chars[i] {
                                ':' | '=' | '!' => {
                                    out.push(chars[i]);
                                    i += 1;
                                }
                                '<' => {
                                    out.push('<');
                                    i += 1;
                                    if i < chars.len() && matches!(chars[i], '=' | '!') {
                                        out.push(chars[i]);
                                        i += 1;
                                    } else {
                                        while i < chars.len() {
                                            let c = chars[i];
                                            out.push(c);
                                            i += 1;
                                            if c == '>' {
                                                break;
                                            }
                                        }
                                    }
                                }
                                _ => {
                                    let mut j = i;
                                    while j < chars.len()
                                        && (chars[j].is_ascii_alphabetic() || chars[j] == '-')
                                    {
                                        j += 1;
                                    }
                                    if j < chars.len() && chars[j] == ':' {
                                        let mut in_remove = false;
                                        let mut add_flags = String::new();
                                        let mut rem_flags = String::new();
                                        for &c in &chars[i..j] {
                                            if c == '-' {
                                                in_remove = true;
                                            } else if c == 'i' {
                                                ignore_case = !in_remove;
                                                if has_u_or_v {
                                                    if in_remove {
                                                        rem_flags.push('i');
                                                    } else {
                                                        add_flags.push('i');
                                                    }
                                                }
                                            } else if c == 's' {
                                                dot_all = !in_remove;
                                                if in_remove {
                                                    rem_flags.push('s');
                                                } else {
                                                    add_flags.push('s');
                                                }
                                            } else if c == 'm' {
                                                multiline = !in_remove;
                                                if in_remove {
                                                    rem_flags.push('m');
                                                } else {
                                                    add_flags.push('m');
                                                }
                                            } else if in_remove {
                                                rem_flags.push(c);
                                            } else {
                                                add_flags.push(c);
                                            }
                                        }
                                        if has_u_or_v {
                                            for &c in &chars[i..=j] {
                                                out.push(c);
                                            }
                                        } else {
                                            out.push_str(&add_flags);
                                            if !rem_flags.is_empty() {
                                                out.push('-');
                                                out.push_str(&rem_flags);
                                            }
                                            out.push(':');
                                        }
                                        i = j + 1;
                                    }
                                }
                            }
                        }
                    }
                }
                ')' => {
                    if let Some((prev_i, prev_s, prev_m)) = flag_stack.pop() {
                        ignore_case = prev_i;
                        dot_all = prev_s;
                        multiline = prev_m;
                    }
                    out.push(')');
                    can_quantify = true;
                    i += 1;
                }
                '.' => {
                    if dot_all {
                        out.push_str(r"[\u{0000}-\u{10FFFF}]");
                    } else {
                        out.push_str(r"[^\r\n\u{2028}\u{2029}]");
                    }
                    can_quantify = true;
                    i += 1;
                }
                '^' => {
                    if multiline {
                        out.push_str(r"(?:\A|(?<=[\r\n\u{2028}\u{2029}]))");
                    } else {
                        out.push_str(r"\A");
                    }
                    can_quantify = false;
                    i += 1;
                }
                '$' => {
                    if multiline {
                        out.push_str(r"(?:\z|(?=[\r\n\u{2028}\u{2029}]))");
                    } else {
                        out.push_str(r"\z");
                    }
                    can_quantify = false;
                    i += 1;
                }
                '|' | '*' | '+' | '?' => {
                    out.push(ch);
                    can_quantify = false;
                    i += 1;
                }
                '[' => {
                    if has_u_or_v && starts_with_surrogate_pair_class(&chars, i) {
                        out.push_str("[\\u{10000}-\\u{10FFFF}]");
                        i += 30;
                        can_quantify = true;
                    } else if i + 1 < chars.len() && chars[i + 1] == ']' {
                        out.push_str("(?:[^\u{0000}-\u{10ffff}])");
                        i += 2;
                        can_quantify = true;
                    } else if i + 2 < chars.len() && chars[i + 1] == '^' && chars[i + 2] == ']' {
                        out.push_str("[\\s\\S]");
                        i += 3;
                        can_quantify = true;
                    } else if i + 3 < chars.len()
                        && chars[i + 1] == '\\'
                        && chars[i + 2] == 'S'
                        && chars[i + 3] == ']'
                    {
                        out.push_str(JS_NON_WHITESPACE_CLASS);
                        i += 4;
                        can_quantify = true;
                    } else if i + 4 < chars.len()
                        && chars[i + 1] == '^'
                        && chars[i + 2] == '\\'
                        && chars[i + 3] == 'S'
                        && chars[i + 4] == ']'
                    {
                        out.push_str(JS_WHITESPACE_CLASS);
                        i += 5;
                        can_quantify = true;
                    } else if i + 1 < chars.len() && chars[i + 1] == '^' {
                        in_class = true;
                        at_class_start = true;
                        after_shorthand = false;
                        expecting_range_end = false;
                        after_range = false;
                        last_class_char = None;
                        range_start_char = None;
                        pending_range_extras = None;
                        can_quantify = false;
                        out.push_str("[^");
                        i += 2;
                    } else {
                        in_class = true;
                        at_class_start = true;
                        after_shorthand = false;
                        expecting_range_end = false;
                        after_range = false;
                        last_class_char = None;
                        range_start_char = None;
                        pending_range_extras = None;
                        can_quantify = false;
                        out.push('[');
                        i += 1;
                    }
                }
                _ => {
                    if !has_u_or_v && ignore_case {
                        push_non_u_folded_char(&mut out, ch, false);
                    } else if !has_u_or_v && (ch as u32) > 0xFFFF {
                        push_non_u_pua_char(&mut out, ch);
                    } else {
                        out.push(ch);
                    }
                    can_quantify = true;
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

fn script_extensions_exact(canonical: &str) -> Option<&'static str> {
    match canonical {
        "Common" => Some(concat!(
            r"\u{0}-\u{40}\u{5B}-\u{60}\u{7B}-\u{A9}\u{AB}-\u{B6}\u{B8}-\u{B9}",
            r"\u{BB}-\u{BF}\u{D7}\u{F7}\u{2B9}-\u{2BB}\u{2BD}-\u{2C6}\u{2C8}",
            r"\u{2CC}\u{2CE}-\u{2D6}\u{2D8}\u{2DA}-\u{2DF}\u{2E5}-\u{2E9}",
            r"\u{2EC}-\u{2FF}\u{37E}\u{385}\u{387}\u{605}\u{6DD}\u{8E2}\u{E3F}",
            r"\u{FD5}-\u{FD8}\u{2000}-\u{200B}\u{200E}-\u{202E}\u{2030}-\u{204E}",
            r"\u{2050}-\u{2059}\u{205B}-\u{205C}\u{205E}-\u{2064}\u{2066}-\u{2070}",
            r"\u{2074}-\u{207E}\u{2080}-\u{208E}\u{20A0}-\u{20C1}\u{2100}-\u{2125}",
            r"\u{2127}-\u{2129}\u{212C}-\u{2131}\u{2133}-\u{214D}\u{214F}-\u{215F}",
            r"\u{2189}-\u{218B}\u{2190}-\u{2429}\u{2440}-\u{244A}\u{2460}-\u{27FF}",
            r"\u{2900}-\u{2B73}\u{2B76}-\u{2BFF}\u{2E00}-\u{2E16}\u{2E18}-\u{2E2F}",
            r"\u{2E32}-\u{2E3B}\u{2E3D}-\u{2E40}\u{2E42}\u{2E44}-\u{2E5D}\u{3000}",
            r"\u{3004}\u{3012}\u{3020}\u{3036}\u{3248}-\u{325F}\u{327F}",
            r"\u{32B1}-\u{32BF}\u{32CC}-\u{32CF}\u{3371}-\u{337A}\u{3380}-\u{33DF}",
            r"\u{33FF}\u{4DC0}-\u{4DFF}\u{A708}-\u{A721}\u{A788}-\u{A78A}\u{AB5B}",
            r"\u{AB6A}-\u{AB6B}\u{FE10}-\u{FE19}\u{FE30}-\u{FE44}\u{FE47}-\u{FE52}",
            r"\u{FE54}-\u{FE66}\u{FE68}-\u{FE6B}\u{FEFF}\u{FF01}-\u{FF20}",
            r"\u{FF3B}-\u{FF40}\u{FF5B}-\u{FF60}\u{FFE0}-\u{FFE6}\u{FFE8}-\u{FFEE}",
            r"\u{FFF9}-\u{FFFD}\u{10190}-\u{1019C}\u{101D0}-\u{101FC}",
            r"\u{1CC00}-\u{1CCFC}\u{1CD00}-\u{1CEB3}\u{1CEBA}-\u{1CED0}",
            r"\u{1CEE0}-\u{1CEF0}\u{1CF50}-\u{1CFC3}\u{1D000}-\u{1D0F5}",
            r"\u{1D100}-\u{1D126}\u{1D129}-\u{1D166}\u{1D16A}-\u{1D17A}",
            r"\u{1D183}-\u{1D184}\u{1D18C}-\u{1D1A9}\u{1D1AE}-\u{1D1EA}",
            r"\u{1D2C0}-\u{1D2D3}\u{1D2E0}-\u{1D2F3}\u{1D300}-\u{1D356}",
            r"\u{1D372}-\u{1D378}\u{1D400}-\u{1D454}\u{1D456}-\u{1D49C}",
            r"\u{1D49E}-\u{1D49F}\u{1D4A2}\u{1D4A5}-\u{1D4A6}\u{1D4A9}-\u{1D4AC}",
            r"\u{1D4AE}-\u{1D4B9}\u{1D4BB}\u{1D4BD}-\u{1D4C3}\u{1D4C5}-\u{1D505}",
            r"\u{1D507}-\u{1D50A}\u{1D50D}-\u{1D514}\u{1D516}-\u{1D51C}",
            r"\u{1D51E}-\u{1D539}\u{1D53B}-\u{1D53E}\u{1D540}-\u{1D544}\u{1D546}",
            r"\u{1D54A}-\u{1D550}\u{1D552}-\u{1D6A5}\u{1D6A8}-\u{1D7CB}",
            r"\u{1D7CE}-\u{1D7FF}\u{1EC71}-\u{1ECB4}\u{1ED01}-\u{1ED3D}",
            r"\u{1F000}-\u{1F02B}\u{1F030}-\u{1F093}\u{1F0A0}-\u{1F0AE}",
            r"\u{1F0B1}-\u{1F0BF}\u{1F0C1}-\u{1F0CF}\u{1F0D1}-\u{1F0F5}",
            r"\u{1F100}-\u{1F1AD}\u{1F1E6}-\u{1F1FF}\u{1F201}-\u{1F202}",
            r"\u{1F210}-\u{1F23B}\u{1F240}-\u{1F248}\u{1F260}-\u{1F265}",
            r"\u{1F300}-\u{1F6D8}\u{1F6DC}-\u{1F6EC}\u{1F6F0}-\u{1F6FC}",
            r"\u{1F700}-\u{1F7D9}\u{1F7E0}-\u{1F7EB}\u{1F7F0}\u{1F800}-\u{1F80B}",
            r"\u{1F810}-\u{1F847}\u{1F850}-\u{1F859}\u{1F860}-\u{1F887}",
            r"\u{1F890}-\u{1F8AD}\u{1F8B0}-\u{1F8BB}\u{1F8C0}-\u{1F8C1}",
            r"\u{1F8D0}-\u{1F8D8}\u{1F900}-\u{1FA57}\u{1FA60}-\u{1FA6D}",
            r"\u{1FA70}-\u{1FA7C}\u{1FA80}-\u{1FA8A}\u{1FA8E}-\u{1FAC6}\u{1FAC8}",
            r"\u{1FACD}-\u{1FADC}\u{1FADF}-\u{1FAEA}\u{1FAEF}-\u{1FAF8}",
            r"\u{1FB00}-\u{1FB92}\u{1FB94}-\u{1FBFA}\u{E0001}\u{E0020}-\u{E007F}",
        )),
        "Inherited" => Some(concat!(
            r"\u{30F}\u{312}\u{314}-\u{322}\u{326}-\u{32C}\u{32F}\u{332}-\u{341}",
            r"\u{343}-\u{344}\u{346}-\u{357}\u{359}-\u{35D}\u{35F}-\u{362}",
            r"\u{953}-\u{954}\u{1AB0}-\u{1ADD}\u{1AE0}-\u{1AEB}\u{1DC2}-\u{1DF7}",
            r"\u{1DF9}\u{1DFB}-\u{1DFF}\u{200C}-\u{200D}\u{20D0}-\u{20EF}",
            r"\u{FE00}-\u{FE0F}\u{FE20}-\u{FE2D}\u{101FD}\u{1CF00}-\u{1CF2D}",
            r"\u{1CF30}-\u{1CF46}\u{1D167}-\u{1D169}\u{1D17B}-\u{1D182}",
            r"\u{1D185}-\u{1D18B}\u{1D1AA}-\u{1D1AD}\u{E0100}-\u{E01EF}",
        )),
        _ => None,
    }
}

fn script_extensions_extra(canonical: &str) -> Option<&'static str> {
    match canonical {
        "Adlam" => Some(r"\u{61F}\u{640}\u{204F}\u{2E41}"),
        "Arabic" => Some(concat!(
            r"\u{60C}\u{61B}\u{61F}\u{640}\u{64B}-\u{655}\u{670}\u{204F}\u{2E41}",
            r"\u{FD3E}-\u{FD3F}\u{102E0}-\u{102FB}",
        )),
        "Armenian" => Some(r"\u{308}"),
        "Avestan" => Some(r"\u{B7}\u{2E30}-\u{2E31}"),
        "Bengali" => Some(concat!(
            r"\u{2BC}\u{951}-\u{952}\u{964}-\u{965}\u{1CD0}\u{1CD2}",
            r"\u{1CD5}-\u{1CD6}\u{1CD8}\u{1CE1}\u{1CEA}\u{1CED}\u{1CF2}",
            r"\u{1CF5}-\u{1CF7}\u{A8F1}",
        )),
        "Bopomofo" => Some(concat!(
            r"\u{2C7}\u{2C9}-\u{2CB}\u{2D9}\u{3001}-\u{3003}\u{3008}-\u{3011}",
            r"\u{3013}-\u{301F}\u{302A}-\u{302D}\u{3030}\u{3037}\u{30FB}",
            r"\u{FE45}-\u{FE46}\u{FF61}-\u{FF65}",
        )),
        "Buginese" => Some(r"\u{A9CF}"),
        "Buhid" => Some(r"\u{1735}-\u{1736}"),
        "Carian" => Some(r"\u{B7}\u{205A}\u{205D}\u{2E31}"),
        "Caucasian_Albanian" => Some(r"\u{304}\u{331}\u{35E}"),
        "Chakma" => Some(r"\u{9E6}-\u{9EF}\u{1040}-\u{1049}"),
        "Cherokee" => Some(r"\u{300}-\u{302}\u{304}\u{30B}-\u{30C}\u{323}-\u{324}\u{330}-\u{331}"),
        "Coptic" => Some(concat!(
            r"\u{B7}\u{300}\u{304}-\u{305}\u{307}\u{374}-\u{375}\u{2E17}",
            r"\u{102E0}-\u{102FB}",
        )),
        "Cypriot" => Some(r"\u{10100}-\u{10102}\u{10107}-\u{10133}\u{10137}-\u{1013F}"),
        "Cypro_Minoan" => Some(r"\u{10100}-\u{10101}"),
        "Cyrillic" => Some(concat!(
            r"\u{2BC}\u{300}-\u{302}\u{304}\u{306}\u{308}\u{30B}\u{311}",
            r"\u{485}-\u{486}\u{1DF8}\u{2E43}",
        )),
        "Devanagari" => Some(concat!(
            r"\u{2BC}\u{951}-\u{952}\u{964}-\u{965}\u{1CD0}-\u{1CF6}",
            r"\u{1CF8}-\u{1CF9}\u{20F0}\u{A830}-\u{A839}",
        )),
        "Dogra" => Some(r"\u{964}-\u{96F}\u{A830}-\u{A839}"),
        "Duployan" => Some(concat!(
            r"\u{B7}\u{307}-\u{308}\u{30A}\u{323}-\u{324}\u{2E3C}",
            r"\u{1BCA0}-\u{1BCA3}",
        )),
        "Elbasan" => Some(r"\u{B7}\u{305}"),
        "Ethiopic" => Some(r"\u{30E}"),
        "Garay" => Some(r"\u{60C}\u{61B}\u{61F}"),
        "Georgian" => Some(r"\u{B7}\u{589}\u{10FB}\u{205A}\u{2E31}"),
        "Glagolitic" => Some(concat!(
            r"\u{B7}\u{303}\u{305}\u{484}\u{487}\u{589}\u{10FB}\u{205A}\u{2E43}",
            r"\u{A66F}",
        )),
        "Gothic" => Some(r"\u{B7}\u{304}-\u{305}\u{308}\u{331}"),
        "Grantha" => Some(concat!(
            r"\u{951}-\u{952}\u{964}-\u{965}\u{BE6}-\u{BF3}\u{1CD0}",
            r"\u{1CD2}-\u{1CD3}\u{1CF2}-\u{1CF4}\u{1CF8}-\u{1CF9}\u{20F0}\u{1133B}",
            r"\u{11FD0}-\u{11FD1}\u{11FD3}",
        )),
        "Greek" => Some(concat!(
            r"\u{B7}\u{300}-\u{301}\u{304}\u{306}\u{308}\u{313}\u{342}\u{345}",
            r"\u{374}\u{1DC0}-\u{1DC1}\u{205D}",
        )),
        "Gujarati" => Some(r"\u{951}-\u{952}\u{964}-\u{965}\u{A830}-\u{A839}"),
        "Gunjala_Gondi" => Some(r"\u{B7}\u{964}-\u{965}"),
        "Gurmukhi" => Some(r"\u{951}-\u{952}\u{964}-\u{965}\u{A830}-\u{A839}"),
        "Gurung_Khema" => Some(r"\u{965}"),
        "Han" => Some(concat!(
            r"\u{B7}\u{2FF0}-\u{2FFF}\u{3001}-\u{3003}\u{3006}\u{3008}-\u{3011}",
            r"\u{3013}-\u{301F}\u{302A}-\u{302D}\u{3030}\u{3037}\u{303C}-\u{303F}",
            r"\u{30FB}\u{3190}-\u{319F}\u{31C0}-\u{31E5}\u{31EF}\u{3220}-\u{3247}",
            r"\u{3280}-\u{32B0}\u{32C0}-\u{32CB}\u{32FF}\u{3358}-\u{3370}",
            r"\u{337B}-\u{337F}\u{33E0}-\u{33FE}\u{A700}-\u{A707}\u{FE45}-\u{FE46}",
            r"\u{FF61}-\u{FF65}\u{1D360}-\u{1D371}\u{1F250}-\u{1F251}",
        )),
        "Hangul" => Some(concat!(
            r"\u{3001}-\u{3003}\u{3008}-\u{3011}\u{3013}-\u{301F}\u{3030}\u{3037}",
            r"\u{30FB}\u{FE45}-\u{FE46}\u{FF61}-\u{FF65}",
        )),
        "Hanifi_Rohingya" => Some(r"\u{60C}\u{61B}\u{61F}\u{640}\u{6D4}"),
        "Hanunoo" => Some(r"\u{1735}-\u{1736}"),
        "Hebrew" => Some(r"\u{307}-\u{308}"),
        "Hiragana" => Some(concat!(
            r"\u{3001}-\u{3003}\u{3008}-\u{3011}\u{3013}-\u{301F}\u{3030}-\u{3035}",
            r"\u{3037}\u{303C}-\u{303D}\u{3099}-\u{309C}\u{30A0}\u{30FB}-\u{30FC}",
            r"\u{FE45}-\u{FE46}\u{FF61}-\u{FF65}\u{FF70}\u{FF9E}-\u{FF9F}",
        )),
        "Javanese" => Some(r"\u{A9CF}"),
        "Kaithi" => Some(r"\u{966}-\u{96F}\u{2E31}\u{A830}-\u{A839}"),
        "Kannada" => Some(concat!(
            r"\u{951}-\u{952}\u{964}-\u{965}\u{1CD0}\u{1CD2}-\u{1CD3}\u{1CDA}",
            r"\u{1CF2}\u{1CF4}\u{A830}-\u{A835}",
        )),
        "Katakana" => Some(concat!(
            r"\u{305}\u{323}\u{3001}-\u{3003}\u{3008}-\u{3011}\u{3013}-\u{301F}",
            r"\u{3030}-\u{3035}\u{3037}\u{303C}-\u{303D}\u{3099}-\u{309C}\u{30A0}",
            r"\u{30FB}-\u{30FC}\u{FE45}-\u{FE46}\u{FF61}-\u{FF65}\u{FF70}",
            r"\u{FF9E}-\u{FF9F}",
        )),
        "Kayah_Li" => Some(r"\u{A92E}"),
        "Khojki" => Some(r"\u{AE6}-\u{AEF}\u{A830}-\u{A839}"),
        "Khudawadi" => Some(r"\u{964}-\u{965}\u{A830}-\u{A839}"),
        "Latin" => Some(concat!(
            r"\u{B7}\u{2BC}\u{2C7}\u{2C9}-\u{2CB}\u{2CD}\u{2D7}\u{2D9}",
            r"\u{300}-\u{30E}\u{310}-\u{311}\u{313}\u{323}-\u{325}\u{32D}-\u{32E}",
            r"\u{330}-\u{331}\u{358}\u{35E}\u{363}-\u{36F}\u{485}-\u{486}",
            r"\u{951}-\u{952}\u{10FB}\u{1DF8}\u{202F}\u{20F0}\u{2E17}",
            r"\u{A700}-\u{A707}\u{A92E}",
        )),
        "Limbu" => Some(r"\u{965}"),
        "Linear_A" => Some(r"\u{10107}-\u{10133}"),
        "Linear_B" => Some(r"\u{10100}-\u{10102}\u{10107}-\u{10133}\u{10137}-\u{1013F}"),
        "Lisu" => Some(r"\u{2BC}\u{2CD}\u{300A}-\u{300B}"),
        "Lycian" => Some(r"\u{205A}"),
        "Lydian" => Some(r"\u{B7}\u{2E31}"),
        "Mahajani" => Some(r"\u{B7}\u{964}-\u{96F}\u{A830}-\u{A839}"),
        "Malayalam" => Some(r"\u{951}-\u{952}\u{964}-\u{965}\u{1CDA}\u{1CF2}\u{A830}-\u{A832}"),
        "Mandaic" => Some(r"\u{640}"),
        "Manichaean" => Some(r"\u{640}"),
        "Masaram_Gondi" => Some(r"\u{964}-\u{965}"),
        "Meroitic_Hieroglyphs" => Some(r"\u{205D}"),
        "Modi" => Some(r"\u{A830}-\u{A839}"),
        "Mongolian" => Some(r"\u{1802}-\u{1803}\u{1805}\u{202F}\u{3001}-\u{3002}\u{3008}-\u{300B}"),
        "Multani" => Some(r"\u{A66}-\u{A6F}"),
        "Myanmar" => Some(r"\u{A92E}"),
        "Nandinagari" => Some(concat!(
            r"\u{951}\u{964}-\u{965}\u{CE6}-\u{CEF}\u{1CE9}\u{1CF2}\u{1CFA}",
            r"\u{A830}-\u{A835}",
        )),
        "Newa" => Some(concat!(
            r"\u{951}-\u{952}\u{1CD5}\u{1CD7}-\u{1CD8}\u{1CE2}\u{1CE9}\u{1CEB}",
            r"\u{1CED}",
        )),
        "Nko" => Some(r"\u{60C}\u{61B}\u{61F}\u{FD3E}-\u{FD3F}"),
        "Ol_Onal" => Some(r"\u{964}-\u{965}"),
        "Old_Hungarian" => Some(r"\u{205A}\u{205D}\u{2E31}\u{2E41}"),
        "Old_Permic" => Some(r"\u{B7}\u{300}\u{306}-\u{308}\u{313}\u{483}"),
        "Old_Turkic" => Some(r"\u{205A}\u{2E30}"),
        "Old_Uyghur" => Some(r"\u{640}\u{10AF2}"),
        "Oriya" => Some(r"\u{951}-\u{952}\u{964}-\u{965}\u{1CDA}\u{1CF2}"),
        "Osage" => Some(r"\u{301}\u{304}\u{30B}\u{358}"),
        "Phags_Pa" => Some(r"\u{1802}-\u{1803}\u{1805}\u{202F}\u{3002}"),
        "Psalter_Pahlavi" => Some(r"\u{640}"),
        "Runic" => Some(r"\u{16EB}-\u{16ED}"),
        "Samaritan" => Some(r"\u{2E31}"),
        "Sharada" => Some(concat!(
            r"\u{951}\u{1CD7}\u{1CD9}\u{1CDC}-\u{1CDD}\u{1CE0}\u{1CEA}\u{1CED}",
            r"\u{A830}-\u{A835}\u{A838}",
        )),
        "Shavian" => Some(r"\u{B7}"),
        "Sinhala" => Some(r"\u{964}-\u{965}\u{1CF2}"),
        "Sogdian" => Some(r"\u{640}"),
        "Sunuwar" => Some(r"\u{300}-\u{301}\u{303}\u{30D}\u{310}\u{32D}\u{331}"),
        "Syloti_Nagri" => Some(r"\u{964}-\u{965}\u{9E6}-\u{9EF}"),
        "Syriac" => Some(concat!(
            r"\u{303}-\u{304}\u{307}-\u{308}\u{30A}\u{323}-\u{325}\u{32D}-\u{32E}",
            r"\u{330}-\u{331}\u{60C}\u{61B}-\u{61C}\u{61F}\u{640}\u{64B}-\u{655}",
            r"\u{670}\u{1DF8}\u{1DFA}",
        )),
        "Tagalog" => Some(r"\u{1735}-\u{1736}"),
        "Tagbanwa" => Some(r"\u{1735}-\u{1736}"),
        "Tai_Le" => Some(r"\u{300}-\u{301}\u{307}-\u{308}\u{30C}\u{1040}-\u{1049}"),
        "Takri" => Some(r"\u{964}-\u{965}\u{A830}-\u{A839}"),
        "Tamil" => Some(concat!(
            r"\u{951}-\u{952}\u{964}-\u{965}\u{1CDA}\u{A8F3}\u{11301}\u{11303}",
            r"\u{1133B}-\u{1133C}",
        )),
        "Tangut" => Some(r"\u{2FF0}-\u{2FFF}\u{31EF}"),
        "Telugu" => Some(concat!(
            r"\u{951}-\u{952}\u{964}-\u{965}\u{1CD5}-\u{1CD6}\u{1CD8}\u{1CDA}",
            r"\u{1CF2}",
        )),
        "Thaana" => Some(r"\u{60C}\u{61B}-\u{61C}\u{61F}\u{660}-\u{669}\u{FDF2}\u{FDFD}"),
        "Thai" => Some(r"\u{2BC}\u{2D7}\u{303}\u{331}"),
        "Tibetan" => Some(r"\u{3008}-\u{300B}"),
        "Tifinagh" => Some(r"\u{302}\u{304}\u{306}-\u{309}\u{323}"),
        "Tirhuta" => Some(concat!(
            r"\u{951}-\u{952}\u{964}-\u{965}\u{1CD5}\u{1CE2}\u{1CF2}",
            r"\u{A830}-\u{A839}",
        )),
        "Todhri" => Some(r"\u{301}\u{304}\u{307}\u{311}\u{313}\u{35E}"),
        "Toto" => Some(r"\u{2BC}"),
        "Tulu_Tigalari" => Some(r"\u{CE6}-\u{CEF}\u{1CF2}\u{1CF4}\u{A830}-\u{A835}\u{A8F1}"),
        "Yezidi" => Some(r"\u{60C}\u{61B}\u{61F}\u{660}-\u{669}"),
        "Yi" => Some(concat!(
            r"\u{3001}-\u{3002}\u{3008}-\u{3011}\u{3014}-\u{301B}\u{30FB}",
            r"\u{FF61}-\u{FF65}",
        )),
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
                if matches!(prop, "Script_Extensions" | "scx") {
                    if let Some(exact) = script_extensions_exact(sc) {
                        match (negated, in_class) {
                            (false, false) => {
                                out.push('[');
                                out.push_str(exact);
                                out.push(']');
                            }
                            (false, true) => out.push_str(exact),
                            (true, false) => {
                                out.push_str("[^");
                                out.push_str(exact);
                                out.push(']');
                            }
                            (true, true) => {
                                return Err(EcmaError::SyntaxError(format!(
                                    "Invalid RegExp: unsupported negated Unicode property '{expr}' in character class"
                                )));
                            }
                        }
                        return Ok(());
                    }
                    if let Some(extra) = script_extensions_extra(sc) {
                        match (negated, in_class) {
                            (false, false) => {
                                out.push('[');
                                push_prop_escape(out, false, sc);
                                out.push_str(extra);
                                out.push(']');
                            }
                            (false, true) => {
                                push_prop_escape(out, false, sc);
                                out.push_str(extra);
                            }
                            (true, false) => {
                                out.push_str("[^");
                                push_prop_escape(out, false, sc);
                                out.push_str(extra);
                                out.push(']');
                            }
                            (true, true) => {
                                return Err(EcmaError::SyntaxError(format!(
                                    "Invalid RegExp: unsupported negated Unicode property '{expr}' in character class"
                                )));
                            }
                        }
                        return Ok(());
                    }
                }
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
                "Extended_Pictographic" | "ExtPict" => Some(concat!(
                    r"\u{A9}\u{AE}\u{203C}\u{2049}\u{2122}\u{2139}\u{2194}-\u{2199}",
                    r"\u{21A9}-\u{21AA}\u{231A}-\u{231B}\u{2328}\u{23CF}\u{23E9}-\u{23F3}",
                    r"\u{23F8}-\u{23FA}\u{24C2}\u{25AA}-\u{25AB}\u{25B6}\u{25C0}",
                    r"\u{25FB}-\u{25FE}\u{2600}-\u{2604}\u{260E}\u{2611}\u{2614}-\u{2615}",
                    r"\u{2618}\u{261D}\u{2620}\u{2622}-\u{2623}\u{2626}\u{262A}",
                    r"\u{262E}-\u{262F}\u{2638}-\u{263A}\u{2640}\u{2642}\u{2648}-\u{2653}",
                    r"\u{265F}-\u{2660}\u{2663}\u{2665}-\u{2666}\u{2668}\u{267B}",
                    r"\u{267E}-\u{267F}\u{2692}-\u{2697}\u{2699}\u{269B}-\u{269C}",
                    r"\u{26A0}-\u{26A1}\u{26A7}\u{26AA}-\u{26AB}\u{26B0}-\u{26B1}",
                    r"\u{26BD}-\u{26BE}\u{26C4}-\u{26C5}\u{26C8}\u{26CE}-\u{26CF}\u{26D1}",
                    r"\u{26D3}-\u{26D4}\u{26E9}-\u{26EA}\u{26F0}-\u{26F5}\u{26F7}-\u{26FA}",
                    r"\u{26FD}\u{2702}\u{2705}\u{2708}-\u{270D}\u{270F}\u{2712}\u{2714}",
                    r"\u{2716}\u{271D}\u{2721}\u{2728}\u{2733}-\u{2734}\u{2744}\u{2747}",
                    r"\u{274C}\u{274E}\u{2753}-\u{2755}\u{2757}\u{2763}-\u{2764}",
                    r"\u{2795}-\u{2797}\u{27A1}\u{27B0}\u{27BF}\u{2934}-\u{2935}",
                    r"\u{2B05}-\u{2B07}\u{2B1B}-\u{2B1C}\u{2B50}\u{2B55}\u{3030}\u{303D}",
                    r"\u{3297}\u{3299}\u{1F004}\u{1F02C}-\u{1F02F}\u{1F094}-\u{1F09F}",
                    r"\u{1F0AF}-\u{1F0B0}\u{1F0C0}\u{1F0CF}-\u{1F0D0}\u{1F0F6}-\u{1F0FF}",
                    r"\u{1F170}-\u{1F171}\u{1F17E}-\u{1F17F}\u{1F18E}\u{1F191}-\u{1F19A}",
                    r"\u{1F1AE}-\u{1F1E5}\u{1F201}-\u{1F20F}\u{1F21A}\u{1F22F}",
                    r"\u{1F232}-\u{1F23A}\u{1F23C}-\u{1F23F}\u{1F249}-\u{1F25F}",
                    r"\u{1F266}-\u{1F321}\u{1F324}-\u{1F393}\u{1F396}-\u{1F397}",
                    r"\u{1F399}-\u{1F39B}\u{1F39E}-\u{1F3F0}\u{1F3F3}-\u{1F3F5}",
                    r"\u{1F3F7}-\u{1F3FA}\u{1F400}-\u{1F4FD}\u{1F4FF}-\u{1F53D}",
                    r"\u{1F549}-\u{1F54E}\u{1F550}-\u{1F567}\u{1F56F}-\u{1F570}",
                    r"\u{1F573}-\u{1F57A}\u{1F587}\u{1F58A}-\u{1F58D}\u{1F590}",
                    r"\u{1F595}-\u{1F596}\u{1F5A4}-\u{1F5A5}\u{1F5A8}\u{1F5B1}-\u{1F5B2}",
                    r"\u{1F5BC}\u{1F5C2}-\u{1F5C4}\u{1F5D1}-\u{1F5D3}\u{1F5DC}-\u{1F5DE}",
                    r"\u{1F5E1}\u{1F5E3}\u{1F5E8}\u{1F5EF}\u{1F5F3}\u{1F5FA}-\u{1F64F}",
                    r"\u{1F680}-\u{1F6C5}\u{1F6CB}-\u{1F6D2}\u{1F6D5}-\u{1F6E5}\u{1F6E9}",
                    r"\u{1F6EB}-\u{1F6F0}\u{1F6F3}-\u{1F6FF}\u{1F7DA}-\u{1F7FF}",
                    r"\u{1F80C}-\u{1F80F}\u{1F848}-\u{1F84F}\u{1F85A}-\u{1F85F}",
                    r"\u{1F888}-\u{1F88F}\u{1F8AE}-\u{1F8AF}\u{1F8BC}-\u{1F8BF}",
                    r"\u{1F8C2}-\u{1F8CF}\u{1F8D9}-\u{1F8FF}\u{1F90C}-\u{1F93A}",
                    r"\u{1F93C}-\u{1F945}\u{1F947}-\u{1F9FF}\u{1FA58}-\u{1FA5F}",
                    r"\u{1FA6E}-\u{1FAFF}\u{1FC00}-\u{1FFFD}",
                )),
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
                "Case_Ignorable" | "CI" => Some(concat!(
                    r"\u{27}\u{2E}\u{3A}\u{5E}\u{60}\u{A8}\u{AD}\u{AF}\u{B4}\u{B7}-\u{B8}",
                    r"\u{2B0}-\u{36F}\u{374}-\u{375}\u{37A}\u{384}-\u{385}\u{387}\u{483}-\u{489}",
                    r"\u{559}\u{55F}\u{591}-\u{5BD}\u{5BF}\u{5C1}-\u{5C2}\u{5C4}-\u{5C5}\u{5C7}",
                    r"\u{5F4}\u{600}-\u{605}\u{610}-\u{61A}\u{61C}\u{640}\u{64B}-\u{65F}\u{670}",
                    r"\u{6D6}-\u{6DD}\u{6DF}-\u{6E8}\u{6EA}-\u{6ED}\u{70F}\u{711}\u{730}-\u{74A}",
                    r"\u{7A6}-\u{7B0}\u{7EB}-\u{7F5}\u{7FA}\u{7FD}\u{816}-\u{82D}\u{859}-\u{85B}",
                    r"\u{888}\u{890}-\u{891}\u{897}-\u{89F}\u{8C9}-\u{902}\u{93A}\u{93C}",
                    r"\u{941}-\u{948}\u{94D}\u{951}-\u{957}\u{962}-\u{963}\u{971}\u{981}\u{9BC}",
                    r"\u{9C1}-\u{9C4}\u{9CD}\u{9E2}-\u{9E3}\u{9FE}\u{A01}-\u{A02}\u{A3C}",
                    r"\u{A41}-\u{A42}\u{A47}-\u{A48}\u{A4B}-\u{A4D}\u{A51}\u{A70}-\u{A71}\u{A75}",
                    r"\u{A81}-\u{A82}\u{ABC}\u{AC1}-\u{AC5}\u{AC7}-\u{AC8}\u{ACD}\u{AE2}-\u{AE3}",
                    r"\u{AFA}-\u{AFF}\u{B01}\u{B3C}\u{B3F}\u{B41}-\u{B44}\u{B4D}\u{B55}-\u{B56}",
                    r"\u{B62}-\u{B63}\u{B82}\u{BC0}\u{BCD}\u{C00}\u{C04}\u{C3C}\u{C3E}-\u{C40}",
                    r"\u{C46}-\u{C48}\u{C4A}-\u{C4D}\u{C55}-\u{C56}\u{C62}-\u{C63}\u{C81}\u{CBC}",
                    r"\u{CBF}\u{CC6}\u{CCC}-\u{CCD}\u{CE2}-\u{CE3}\u{D00}-\u{D01}\u{D3B}-\u{D3C}",
                    r"\u{D41}-\u{D44}\u{D4D}\u{D62}-\u{D63}\u{D81}\u{DCA}\u{DD2}-\u{DD4}\u{DD6}",
                    r"\u{E31}\u{E34}-\u{E3A}\u{E46}-\u{E4E}\u{EB1}\u{EB4}-\u{EBC}\u{EC6}",
                    r"\u{EC8}-\u{ECE}\u{F18}-\u{F19}\u{F35}\u{F37}\u{F39}\u{F71}-\u{F7E}",
                    r"\u{F80}-\u{F84}\u{F86}-\u{F87}\u{F8D}-\u{F97}\u{F99}-\u{FBC}\u{FC6}",
                    r"\u{102D}-\u{1030}\u{1032}-\u{1037}\u{1039}-\u{103A}\u{103D}-\u{103E}",
                    r"\u{1058}-\u{1059}\u{105E}-\u{1060}\u{1071}-\u{1074}\u{1082}\u{1085}-\u{1086}",
                    r"\u{108D}\u{109D}\u{10FC}\u{135D}-\u{135F}\u{1712}-\u{1714}\u{1732}-\u{1733}",
                    r"\u{1752}-\u{1753}\u{1772}-\u{1773}\u{17B4}-\u{17B5}\u{17B7}-\u{17BD}\u{17C6}",
                    r"\u{17C9}-\u{17D3}\u{17D7}\u{17DD}\u{180B}-\u{180F}\u{1843}\u{1885}-\u{1886}",
                    r"\u{18A9}\u{1920}-\u{1922}\u{1927}-\u{1928}\u{1932}\u{1939}-\u{193B}",
                    r"\u{1A17}-\u{1A18}\u{1A1B}\u{1A56}\u{1A58}-\u{1A5E}\u{1A60}\u{1A62}",
                    r"\u{1A65}-\u{1A6C}\u{1A73}-\u{1A7C}\u{1A7F}\u{1AA7}\u{1AB0}-\u{1ADD}",
                    r"\u{1AE0}-\u{1AEB}\u{1B00}-\u{1B03}\u{1B34}\u{1B36}-\u{1B3A}\u{1B3C}\u{1B42}",
                    r"\u{1B6B}-\u{1B73}\u{1B80}-\u{1B81}\u{1BA2}-\u{1BA5}\u{1BA8}-\u{1BA9}",
                    r"\u{1BAB}-\u{1BAD}\u{1BE6}\u{1BE8}-\u{1BE9}\u{1BED}\u{1BEF}-\u{1BF1}",
                    r"\u{1C2C}-\u{1C33}\u{1C36}-\u{1C37}\u{1C78}-\u{1C7D}\u{1CD0}-\u{1CD2}",
                    r"\u{1CD4}-\u{1CE0}\u{1CE2}-\u{1CE8}\u{1CED}\u{1CF4}\u{1CF8}-\u{1CF9}",
                    r"\u{1D2C}-\u{1D6A}\u{1D78}\u{1D9B}-\u{1DFF}\u{1FBD}\u{1FBF}-\u{1FC1}",
                    r"\u{1FCD}-\u{1FCF}\u{1FDD}-\u{1FDF}\u{1FED}-\u{1FEF}\u{1FFD}-\u{1FFE}",
                    r"\u{200B}-\u{200F}\u{2018}-\u{2019}\u{2024}\u{2027}\u{202A}-\u{202E}",
                    r"\u{2060}-\u{2064}\u{2066}-\u{206F}\u{2071}\u{207F}\u{2090}-\u{209C}",
                    r"\u{20D0}-\u{20F0}\u{2C7C}-\u{2C7D}\u{2CEF}-\u{2CF1}\u{2D6F}\u{2D7F}",
                    r"\u{2DE0}-\u{2DFF}\u{2E2F}\u{3005}\u{302A}-\u{302D}\u{3031}-\u{3035}\u{303B}",
                    r"\u{3099}-\u{309E}\u{30FC}-\u{30FE}\u{A015}\u{A4F8}-\u{A4FD}\u{A60C}",
                    r"\u{A66F}-\u{A672}\u{A674}-\u{A67D}\u{A67F}\u{A69C}-\u{A69F}\u{A6F0}-\u{A6F1}",
                    r"\u{A700}-\u{A721}\u{A770}\u{A788}-\u{A78A}\u{A7F1}-\u{A7F4}\u{A7F8}-\u{A7F9}",
                    r"\u{A802}\u{A806}\u{A80B}\u{A825}-\u{A826}\u{A82C}\u{A8C4}-\u{A8C5}",
                    r"\u{A8E0}-\u{A8F1}\u{A8FF}\u{A926}-\u{A92D}\u{A947}-\u{A951}\u{A980}-\u{A982}",
                    r"\u{A9B3}\u{A9B6}-\u{A9B9}\u{A9BC}-\u{A9BD}\u{A9CF}\u{A9E5}-\u{A9E6}",
                    r"\u{AA29}-\u{AA2E}\u{AA31}-\u{AA32}\u{AA35}-\u{AA36}\u{AA43}\u{AA4C}\u{AA70}",
                    r"\u{AA7C}\u{AAB0}\u{AAB2}-\u{AAB4}\u{AAB7}-\u{AAB8}\u{AABE}-\u{AABF}\u{AAC1}",
                    r"\u{AADD}\u{AAEC}-\u{AAED}\u{AAF3}-\u{AAF4}\u{AAF6}\u{AB5B}-\u{AB5F}",
                    r"\u{AB69}-\u{AB6B}\u{ABE5}\u{ABE8}\u{ABED}\u{FB1E}\u{FBB2}-\u{FBC2}",
                    r"\u{FE00}-\u{FE0F}\u{FE13}\u{FE20}-\u{FE2F}\u{FE52}\u{FE55}\u{FEFF}\u{FF07}",
                    r"\u{FF0E}\u{FF1A}\u{FF3E}\u{FF40}\u{FF70}\u{FF9E}-\u{FF9F}\u{FFE3}",
                    r"\u{FFF9}-\u{FFFB}\u{101FD}\u{102E0}\u{10376}-\u{1037A}\u{10780}-\u{10785}",
                    r"\u{10787}-\u{107B0}\u{107B2}-\u{107BA}\u{10A01}-\u{10A03}\u{10A05}-\u{10A06}",
                    r"\u{10A0C}-\u{10A0F}\u{10A38}-\u{10A3A}\u{10A3F}\u{10AE5}-\u{10AE6}",
                    r"\u{10D24}-\u{10D27}\u{10D4E}\u{10D69}-\u{10D6D}\u{10D6F}\u{10EAB}-\u{10EAC}",
                    r"\u{10EC5}\u{10EFA}-\u{10EFF}\u{10F46}-\u{10F50}\u{10F82}-\u{10F85}\u{11001}",
                    r"\u{11038}-\u{11046}\u{11070}\u{11073}-\u{11074}\u{1107F}-\u{11081}",
                    r"\u{110B3}-\u{110B6}\u{110B9}-\u{110BA}\u{110BD}\u{110C2}\u{110CD}",
                    r"\u{11100}-\u{11102}\u{11127}-\u{1112B}\u{1112D}-\u{11134}\u{11173}",
                    r"\u{11180}-\u{11181}\u{111B6}-\u{111BE}\u{111C9}-\u{111CC}\u{111CF}",
                    r"\u{1122F}-\u{11231}\u{11234}\u{11236}-\u{11237}\u{1123E}\u{11241}\u{112DF}",
                    r"\u{112E3}-\u{112EA}\u{11300}-\u{11301}\u{1133B}-\u{1133C}\u{11340}",
                    r"\u{11366}-\u{1136C}\u{11370}-\u{11374}\u{113BB}-\u{113C0}\u{113CE}\u{113D0}",
                    r"\u{113D2}\u{113E1}-\u{113E2}\u{11438}-\u{1143F}\u{11442}-\u{11444}\u{11446}",
                    r"\u{1145E}\u{114B3}-\u{114B8}\u{114BA}\u{114BF}-\u{114C0}\u{114C2}-\u{114C3}",
                    r"\u{115B2}-\u{115B5}\u{115BC}-\u{115BD}\u{115BF}-\u{115C0}\u{115DC}-\u{115DD}",
                    r"\u{11633}-\u{1163A}\u{1163D}\u{1163F}-\u{11640}\u{116AB}\u{116AD}",
                    r"\u{116B0}-\u{116B5}\u{116B7}\u{1171D}\u{1171F}\u{11722}-\u{11725}",
                    r"\u{11727}-\u{1172B}\u{1182F}-\u{11837}\u{11839}-\u{1183A}\u{1193B}-\u{1193C}",
                    r"\u{1193E}\u{11943}\u{119D4}-\u{119D7}\u{119DA}-\u{119DB}\u{119E0}",
                    r"\u{11A01}-\u{11A0A}\u{11A33}-\u{11A38}\u{11A3B}-\u{11A3E}\u{11A47}",
                    r"\u{11A51}-\u{11A56}\u{11A59}-\u{11A5B}\u{11A8A}-\u{11A96}\u{11A98}-\u{11A99}",
                    r"\u{11B60}\u{11B62}-\u{11B64}\u{11B66}\u{11C30}-\u{11C36}\u{11C38}-\u{11C3D}",
                    r"\u{11C3F}\u{11C92}-\u{11CA7}\u{11CAA}-\u{11CB0}\u{11CB2}-\u{11CB3}",
                    r"\u{11CB5}-\u{11CB6}\u{11D31}-\u{11D36}\u{11D3A}\u{11D3C}-\u{11D3D}",
                    r"\u{11D3F}-\u{11D45}\u{11D47}\u{11D90}-\u{11D91}\u{11D95}\u{11D97}\u{11DD9}",
                    r"\u{11EF3}-\u{11EF4}\u{11F00}-\u{11F01}\u{11F36}-\u{11F3A}\u{11F40}\u{11F42}",
                    r"\u{11F5A}\u{13430}-\u{13440}\u{13447}-\u{13455}\u{1611E}-\u{16129}",
                    r"\u{1612D}-\u{1612F}\u{16AF0}-\u{16AF4}\u{16B30}-\u{16B36}\u{16B40}-\u{16B43}",
                    r"\u{16D40}-\u{16D42}\u{16D6B}-\u{16D6C}\u{16F4F}\u{16F8F}-\u{16F9F}",
                    r"\u{16FE0}-\u{16FE1}\u{16FE3}-\u{16FE4}\u{16FF2}-\u{16FF3}\u{1AFF0}-\u{1AFF3}",
                    r"\u{1AFF5}-\u{1AFFB}\u{1AFFD}-\u{1AFFE}\u{1BC9D}-\u{1BC9E}\u{1BCA0}-\u{1BCA3}",
                    r"\u{1CF00}-\u{1CF2D}\u{1CF30}-\u{1CF46}\u{1D167}-\u{1D169}\u{1D173}-\u{1D182}",
                    r"\u{1D185}-\u{1D18B}\u{1D1AA}-\u{1D1AD}\u{1D242}-\u{1D244}\u{1DA00}-\u{1DA36}",
                    r"\u{1DA3B}-\u{1DA6C}\u{1DA75}\u{1DA84}\u{1DA9B}-\u{1DA9F}\u{1DAA1}-\u{1DAAF}",
                    r"\u{1E000}-\u{1E006}\u{1E008}-\u{1E018}\u{1E01B}-\u{1E021}\u{1E023}-\u{1E024}",
                    r"\u{1E026}-\u{1E02A}\u{1E030}-\u{1E06D}\u{1E08F}\u{1E130}-\u{1E13D}\u{1E2AE}",
                    r"\u{1E2EC}-\u{1E2EF}\u{1E4EB}-\u{1E4EF}\u{1E5EE}-\u{1E5EF}\u{1E6E3}\u{1E6E6}",
                    r"\u{1E6EE}-\u{1E6EF}\u{1E6F5}\u{1E6FF}\u{1E8D0}-\u{1E8D6}\u{1E944}-\u{1E94B}",
                    r"\u{1F3FB}-\u{1F3FF}\u{E0001}\u{E0020}-\u{E007F}\u{E0100}-\u{E01EF}",
                )),
                "Changes_When_Casefolded" | "CWCF" => Some(concat!(
                    r"\u{41}-\u{5A}\u{B5}\u{C0}-\u{D6}\u{D8}-\u{DF}\u{100}\u{102}\u{104}\u{106}",
                    r"\u{108}\u{10A}\u{10C}\u{10E}\u{110}\u{112}\u{114}\u{116}\u{118}\u{11A}",
                    r"\u{11C}\u{11E}\u{120}\u{122}\u{124}\u{126}\u{128}\u{12A}\u{12C}\u{12E}",
                    r"\u{130}\u{132}\u{134}\u{136}\u{139}\u{13B}\u{13D}\u{13F}\u{141}\u{143}",
                    r"\u{145}\u{147}\u{149}-\u{14A}\u{14C}\u{14E}\u{150}\u{152}\u{154}\u{156}",
                    r"\u{158}\u{15A}\u{15C}\u{15E}\u{160}\u{162}\u{164}\u{166}\u{168}\u{16A}",
                    r"\u{16C}\u{16E}\u{170}\u{172}\u{174}\u{176}\u{178}-\u{179}\u{17B}\u{17D}",
                    r"\u{17F}\u{181}-\u{182}\u{184}\u{186}-\u{187}\u{189}-\u{18B}\u{18E}-\u{191}",
                    r"\u{193}-\u{194}\u{196}-\u{198}\u{19C}-\u{19D}\u{19F}-\u{1A0}\u{1A2}\u{1A4}",
                    r"\u{1A6}-\u{1A7}\u{1A9}\u{1AC}\u{1AE}-\u{1AF}\u{1B1}-\u{1B3}\u{1B5}",
                    r"\u{1B7}-\u{1B8}\u{1BC}\u{1C4}-\u{1C5}\u{1C7}-\u{1C8}\u{1CA}-\u{1CB}\u{1CD}",
                    r"\u{1CF}\u{1D1}\u{1D3}\u{1D5}\u{1D7}\u{1D9}\u{1DB}\u{1DE}\u{1E0}\u{1E2}",
                    r"\u{1E4}\u{1E6}\u{1E8}\u{1EA}\u{1EC}\u{1EE}\u{1F1}-\u{1F2}\u{1F4}",
                    r"\u{1F6}-\u{1F8}\u{1FA}\u{1FC}\u{1FE}\u{200}\u{202}\u{204}\u{206}\u{208}",
                    r"\u{20A}\u{20C}\u{20E}\u{210}\u{212}\u{214}\u{216}\u{218}\u{21A}\u{21C}",
                    r"\u{21E}\u{220}\u{222}\u{224}\u{226}\u{228}\u{22A}\u{22C}\u{22E}\u{230}",
                    r"\u{232}\u{23A}-\u{23B}\u{23D}-\u{23E}\u{241}\u{243}-\u{246}\u{248}\u{24A}",
                    r"\u{24C}\u{24E}\u{345}\u{370}\u{372}\u{376}\u{37F}\u{386}\u{388}-\u{38A}",
                    r"\u{38C}\u{38E}-\u{38F}\u{391}-\u{3A1}\u{3A3}-\u{3AB}\u{3C2}\u{3CF}-\u{3D1}",
                    r"\u{3D5}-\u{3D6}\u{3D8}\u{3DA}\u{3DC}\u{3DE}\u{3E0}\u{3E2}\u{3E4}\u{3E6}",
                    r"\u{3E8}\u{3EA}\u{3EC}\u{3EE}\u{3F0}-\u{3F1}\u{3F4}-\u{3F5}\u{3F7}",
                    r"\u{3F9}-\u{3FA}\u{3FD}-\u{42F}\u{460}\u{462}\u{464}\u{466}\u{468}\u{46A}",
                    r"\u{46C}\u{46E}\u{470}\u{472}\u{474}\u{476}\u{478}\u{47A}\u{47C}\u{47E}",
                    r"\u{480}\u{48A}\u{48C}\u{48E}\u{490}\u{492}\u{494}\u{496}\u{498}\u{49A}",
                    r"\u{49C}\u{49E}\u{4A0}\u{4A2}\u{4A4}\u{4A6}\u{4A8}\u{4AA}\u{4AC}\u{4AE}",
                    r"\u{4B0}\u{4B2}\u{4B4}\u{4B6}\u{4B8}\u{4BA}\u{4BC}\u{4BE}\u{4C0}-\u{4C1}",
                    r"\u{4C3}\u{4C5}\u{4C7}\u{4C9}\u{4CB}\u{4CD}\u{4D0}\u{4D2}\u{4D4}\u{4D6}",
                    r"\u{4D8}\u{4DA}\u{4DC}\u{4DE}\u{4E0}\u{4E2}\u{4E4}\u{4E6}\u{4E8}\u{4EA}",
                    r"\u{4EC}\u{4EE}\u{4F0}\u{4F2}\u{4F4}\u{4F6}\u{4F8}\u{4FA}\u{4FC}\u{4FE}",
                    r"\u{500}\u{502}\u{504}\u{506}\u{508}\u{50A}\u{50C}\u{50E}\u{510}\u{512}",
                    r"\u{514}\u{516}\u{518}\u{51A}\u{51C}\u{51E}\u{520}\u{522}\u{524}\u{526}",
                    r"\u{528}\u{52A}\u{52C}\u{52E}\u{531}-\u{556}\u{587}\u{10A0}-\u{10C5}\u{10C7}",
                    r"\u{10CD}\u{13F8}-\u{13FD}\u{1C80}-\u{1C89}\u{1C90}-\u{1CBA}\u{1CBD}-\u{1CBF}",
                    r"\u{1E00}\u{1E02}\u{1E04}\u{1E06}\u{1E08}\u{1E0A}\u{1E0C}\u{1E0E}\u{1E10}",
                    r"\u{1E12}\u{1E14}\u{1E16}\u{1E18}\u{1E1A}\u{1E1C}\u{1E1E}\u{1E20}\u{1E22}",
                    r"\u{1E24}\u{1E26}\u{1E28}\u{1E2A}\u{1E2C}\u{1E2E}\u{1E30}\u{1E32}\u{1E34}",
                    r"\u{1E36}\u{1E38}\u{1E3A}\u{1E3C}\u{1E3E}\u{1E40}\u{1E42}\u{1E44}\u{1E46}",
                    r"\u{1E48}\u{1E4A}\u{1E4C}\u{1E4E}\u{1E50}\u{1E52}\u{1E54}\u{1E56}\u{1E58}",
                    r"\u{1E5A}\u{1E5C}\u{1E5E}\u{1E60}\u{1E62}\u{1E64}\u{1E66}\u{1E68}\u{1E6A}",
                    r"\u{1E6C}\u{1E6E}\u{1E70}\u{1E72}\u{1E74}\u{1E76}\u{1E78}\u{1E7A}\u{1E7C}",
                    r"\u{1E7E}\u{1E80}\u{1E82}\u{1E84}\u{1E86}\u{1E88}\u{1E8A}\u{1E8C}\u{1E8E}",
                    r"\u{1E90}\u{1E92}\u{1E94}\u{1E9A}-\u{1E9B}\u{1E9E}\u{1EA0}\u{1EA2}\u{1EA4}",
                    r"\u{1EA6}\u{1EA8}\u{1EAA}\u{1EAC}\u{1EAE}\u{1EB0}\u{1EB2}\u{1EB4}\u{1EB6}",
                    r"\u{1EB8}\u{1EBA}\u{1EBC}\u{1EBE}\u{1EC0}\u{1EC2}\u{1EC4}\u{1EC6}\u{1EC8}",
                    r"\u{1ECA}\u{1ECC}\u{1ECE}\u{1ED0}\u{1ED2}\u{1ED4}\u{1ED6}\u{1ED8}\u{1EDA}",
                    r"\u{1EDC}\u{1EDE}\u{1EE0}\u{1EE2}\u{1EE4}\u{1EE6}\u{1EE8}\u{1EEA}\u{1EEC}",
                    r"\u{1EEE}\u{1EF0}\u{1EF2}\u{1EF4}\u{1EF6}\u{1EF8}\u{1EFA}\u{1EFC}\u{1EFE}",
                    r"\u{1F08}-\u{1F0F}\u{1F18}-\u{1F1D}\u{1F28}-\u{1F2F}\u{1F38}-\u{1F3F}",
                    r"\u{1F48}-\u{1F4D}\u{1F59}\u{1F5B}\u{1F5D}\u{1F5F}\u{1F68}-\u{1F6F}",
                    r"\u{1F80}-\u{1FAF}\u{1FB2}-\u{1FB4}\u{1FB7}-\u{1FBC}\u{1FC2}-\u{1FC4}",
                    r"\u{1FC7}-\u{1FCC}\u{1FD8}-\u{1FDB}\u{1FE8}-\u{1FEC}\u{1FF2}-\u{1FF4}",
                    r"\u{1FF7}-\u{1FFC}\u{2126}\u{212A}-\u{212B}\u{2132}\u{2160}-\u{216F}\u{2183}",
                    r"\u{24B6}-\u{24CF}\u{2C00}-\u{2C2F}\u{2C60}\u{2C62}-\u{2C64}\u{2C67}\u{2C69}",
                    r"\u{2C6B}\u{2C6D}-\u{2C70}\u{2C72}\u{2C75}\u{2C7E}-\u{2C80}\u{2C82}\u{2C84}",
                    r"\u{2C86}\u{2C88}\u{2C8A}\u{2C8C}\u{2C8E}\u{2C90}\u{2C92}\u{2C94}\u{2C96}",
                    r"\u{2C98}\u{2C9A}\u{2C9C}\u{2C9E}\u{2CA0}\u{2CA2}\u{2CA4}\u{2CA6}\u{2CA8}",
                    r"\u{2CAA}\u{2CAC}\u{2CAE}\u{2CB0}\u{2CB2}\u{2CB4}\u{2CB6}\u{2CB8}\u{2CBA}",
                    r"\u{2CBC}\u{2CBE}\u{2CC0}\u{2CC2}\u{2CC4}\u{2CC6}\u{2CC8}\u{2CCA}\u{2CCC}",
                    r"\u{2CCE}\u{2CD0}\u{2CD2}\u{2CD4}\u{2CD6}\u{2CD8}\u{2CDA}\u{2CDC}\u{2CDE}",
                    r"\u{2CE0}\u{2CE2}\u{2CEB}\u{2CED}\u{2CF2}\u{A640}\u{A642}\u{A644}\u{A646}",
                    r"\u{A648}\u{A64A}\u{A64C}\u{A64E}\u{A650}\u{A652}\u{A654}\u{A656}\u{A658}",
                    r"\u{A65A}\u{A65C}\u{A65E}\u{A660}\u{A662}\u{A664}\u{A666}\u{A668}\u{A66A}",
                    r"\u{A66C}\u{A680}\u{A682}\u{A684}\u{A686}\u{A688}\u{A68A}\u{A68C}\u{A68E}",
                    r"\u{A690}\u{A692}\u{A694}\u{A696}\u{A698}\u{A69A}\u{A722}\u{A724}\u{A726}",
                    r"\u{A728}\u{A72A}\u{A72C}\u{A72E}\u{A732}\u{A734}\u{A736}\u{A738}\u{A73A}",
                    r"\u{A73C}\u{A73E}\u{A740}\u{A742}\u{A744}\u{A746}\u{A748}\u{A74A}\u{A74C}",
                    r"\u{A74E}\u{A750}\u{A752}\u{A754}\u{A756}\u{A758}\u{A75A}\u{A75C}\u{A75E}",
                    r"\u{A760}\u{A762}\u{A764}\u{A766}\u{A768}\u{A76A}\u{A76C}\u{A76E}\u{A779}",
                    r"\u{A77B}\u{A77D}-\u{A77E}\u{A780}\u{A782}\u{A784}\u{A786}\u{A78B}\u{A78D}",
                    r"\u{A790}\u{A792}\u{A796}\u{A798}\u{A79A}\u{A79C}\u{A79E}\u{A7A0}\u{A7A2}",
                    r"\u{A7A4}\u{A7A6}\u{A7A8}\u{A7AA}-\u{A7AE}\u{A7B0}-\u{A7B4}\u{A7B6}\u{A7B8}",
                    r"\u{A7BA}\u{A7BC}\u{A7BE}\u{A7C0}\u{A7C2}\u{A7C4}-\u{A7C7}\u{A7C9}",
                    r"\u{A7CB}-\u{A7CC}\u{A7CE}\u{A7D0}\u{A7D2}\u{A7D4}\u{A7D6}\u{A7D8}\u{A7DA}",
                    r"\u{A7DC}\u{A7F5}\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}\u{FB13}-\u{FB17}",
                    r"\u{FF21}-\u{FF3A}\u{10400}-\u{10427}\u{104B0}-\u{104D3}\u{10570}-\u{1057A}",
                    r"\u{1057C}-\u{1058A}\u{1058C}-\u{10592}\u{10594}-\u{10595}\u{10C80}-\u{10CB2}",
                    r"\u{10D50}-\u{10D65}\u{118A0}-\u{118BF}\u{16E40}-\u{16E5F}\u{16EA0}-\u{16EB8}",
                    r"\u{1E900}-\u{1E921}",
                )),
                "Changes_When_Lowercased" | "CWL" => Some(concat!(
                    r"\u{41}-\u{5A}\u{C0}-\u{D6}\u{D8}-\u{DE}\u{100}\u{102}\u{104}\u{106}",
                    r"\u{108}\u{10A}\u{10C}\u{10E}\u{110}\u{112}\u{114}\u{116}\u{118}\u{11A}",
                    r"\u{11C}\u{11E}\u{120}\u{122}\u{124}\u{126}\u{128}\u{12A}\u{12C}\u{12E}",
                    r"\u{130}\u{132}\u{134}\u{136}\u{139}\u{13B}\u{13D}\u{13F}\u{141}\u{143}",
                    r"\u{145}\u{147}\u{14A}\u{14C}\u{14E}\u{150}\u{152}\u{154}\u{156}\u{158}",
                    r"\u{15A}\u{15C}\u{15E}\u{160}\u{162}\u{164}\u{166}\u{168}\u{16A}\u{16C}",
                    r"\u{16E}\u{170}\u{172}\u{174}\u{176}\u{178}-\u{179}\u{17B}\u{17D}\u{181}-\u{182}",
                    r"\u{184}\u{186}-\u{187}\u{189}-\u{18B}\u{18E}-\u{191}\u{193}-\u{194}",
                    r"\u{196}-\u{198}\u{19C}-\u{19D}\u{19F}-\u{1A0}\u{1A2}\u{1A4}\u{1A6}-\u{1A7}",
                    r"\u{1A9}\u{1AC}\u{1AE}-\u{1AF}\u{1B1}-\u{1B3}\u{1B5}\u{1B7}-\u{1B8}\u{1BC}",
                    r"\u{1C4}-\u{1C5}\u{1C7}-\u{1C8}\u{1CA}-\u{1CB}\u{1CD}\u{1CF}\u{1D1}\u{1D3}",
                    r"\u{1D5}\u{1D7}\u{1D9}\u{1DB}\u{1DE}\u{1E0}\u{1E2}\u{1E4}\u{1E6}\u{1E8}",
                    r"\u{1EA}\u{1EC}\u{1EE}\u{1F1}-\u{1F2}\u{1F4}\u{1F6}-\u{1F8}\u{1FA}\u{1FC}",
                    r"\u{1FE}\u{200}\u{202}\u{204}\u{206}\u{208}\u{20A}\u{20C}\u{20E}\u{210}",
                    r"\u{212}\u{214}\u{216}\u{218}\u{21A}\u{21C}\u{21E}\u{220}\u{222}\u{224}",
                    r"\u{226}\u{228}\u{22A}\u{22C}\u{22E}\u{230}\u{232}\u{23A}-\u{23B}",
                    r"\u{23D}-\u{23E}\u{241}\u{243}-\u{246}\u{248}\u{24A}\u{24C}\u{24E}\u{370}",
                    r"\u{372}\u{376}\u{37F}\u{386}\u{388}-\u{38A}\u{38C}\u{38E}-\u{38F}",
                    r"\u{391}-\u{3A1}\u{3A3}-\u{3AB}\u{3CF}\u{3D8}\u{3DA}\u{3DC}\u{3DE}\u{3E0}",
                    r"\u{3E2}\u{3E4}\u{3E6}\u{3E8}\u{3EA}\u{3EC}\u{3EE}\u{3F4}\u{3F7}",
                    r"\u{3F9}-\u{3FA}\u{3FD}-\u{42F}\u{460}\u{462}\u{464}\u{466}\u{468}\u{46A}",
                    r"\u{46C}\u{46E}\u{470}\u{472}\u{474}\u{476}\u{478}\u{47A}\u{47C}\u{47E}",
                    r"\u{480}\u{48A}\u{48C}\u{48E}\u{490}\u{492}\u{494}\u{496}\u{498}\u{49A}",
                    r"\u{49C}\u{49E}\u{4A0}\u{4A2}\u{4A4}\u{4A6}\u{4A8}\u{4AA}\u{4AC}\u{4AE}",
                    r"\u{4B0}\u{4B2}\u{4B4}\u{4B6}\u{4B8}\u{4BA}\u{4BC}\u{4BE}\u{4C0}-\u{4C1}",
                    r"\u{4C3}\u{4C5}\u{4C7}\u{4C9}\u{4CB}\u{4CD}\u{4D0}\u{4D2}\u{4D4}\u{4D6}",
                    r"\u{4D8}\u{4DA}\u{4DC}\u{4DE}\u{4E0}\u{4E2}\u{4E4}\u{4E6}\u{4E8}\u{4EA}",
                    r"\u{4EC}\u{4EE}\u{4F0}\u{4F2}\u{4F4}\u{4F6}\u{4F8}\u{4FA}\u{4FC}\u{4FE}",
                    r"\u{500}\u{502}\u{504}\u{506}\u{508}\u{50A}\u{50C}\u{50E}\u{510}\u{512}",
                    r"\u{514}\u{516}\u{518}\u{51A}\u{51C}\u{51E}\u{520}\u{522}\u{524}\u{526}",
                    r"\u{528}\u{52A}\u{52C}\u{52E}\u{531}-\u{556}\u{10A0}-\u{10C5}\u{10C7}\u{10CD}",
                    r"\u{13A0}-\u{13F5}\u{1C89}\u{1C90}-\u{1CBA}\u{1CBD}-\u{1CBF}\u{1E00}\u{1E02}",
                    r"\u{1E04}\u{1E06}\u{1E08}\u{1E0A}\u{1E0C}\u{1E0E}\u{1E10}\u{1E12}\u{1E14}",
                    r"\u{1E16}\u{1E18}\u{1E1A}\u{1E1C}\u{1E1E}\u{1E20}\u{1E22}\u{1E24}\u{1E26}",
                    r"\u{1E28}\u{1E2A}\u{1E2C}\u{1E2E}\u{1E30}\u{1E32}\u{1E34}\u{1E36}\u{1E38}",
                    r"\u{1E3A}\u{1E3C}\u{1E3E}\u{1E40}\u{1E42}\u{1E44}\u{1E46}\u{1E48}\u{1E4A}",
                    r"\u{1E4C}\u{1E4E}\u{1E50}\u{1E52}\u{1E54}\u{1E56}\u{1E58}\u{1E5A}\u{1E5C}",
                    r"\u{1E5E}\u{1E60}\u{1E62}\u{1E64}\u{1E66}\u{1E68}\u{1E6A}\u{1E6C}\u{1E6E}",
                    r"\u{1E70}\u{1E72}\u{1E74}\u{1E76}\u{1E78}\u{1E7A}\u{1E7C}\u{1E7E}\u{1E80}",
                    r"\u{1E82}\u{1E84}\u{1E86}\u{1E88}\u{1E8A}\u{1E8C}\u{1E8E}\u{1E90}\u{1E92}",
                    r"\u{1E94}\u{1E9E}\u{1EA0}\u{1EA2}\u{1EA4}\u{1EA6}\u{1EA8}\u{1EAA}\u{1EAC}",
                    r"\u{1EAE}\u{1EB0}\u{1EB2}\u{1EB4}\u{1EB6}\u{1EB8}\u{1EBA}\u{1EBC}\u{1EBE}",
                    r"\u{1EC0}\u{1EC2}\u{1EC4}\u{1EC6}\u{1EC8}\u{1ECA}\u{1ECC}\u{1ECE}\u{1ED0}",
                    r"\u{1ED2}\u{1ED4}\u{1ED6}\u{1ED8}\u{1EDA}\u{1EDC}\u{1EDE}\u{1EE0}\u{1EE2}",
                    r"\u{1EE4}\u{1EE6}\u{1EE8}\u{1EEA}\u{1EEC}\u{1EEE}\u{1EF0}\u{1EF2}\u{1EF4}",
                    r"\u{1EF6}\u{1EF8}\u{1EFA}\u{1EFC}\u{1EFE}\u{1F08}-\u{1F0F}\u{1F18}-\u{1F1D}",
                    r"\u{1F28}-\u{1F2F}\u{1F38}-\u{1F3F}\u{1F48}-\u{1F4D}\u{1F59}\u{1F5B}\u{1F5D}",
                    r"\u{1F5F}\u{1F68}-\u{1F6F}\u{1F88}-\u{1F8F}\u{1F98}-\u{1F9F}\u{1FA8}-\u{1FAF}",
                    r"\u{1FB8}-\u{1FBC}\u{1FC8}-\u{1FCC}\u{1FD8}-\u{1FDB}\u{1FE8}-\u{1FEC}",
                    r"\u{1FF8}-\u{1FFC}\u{2126}\u{212A}-\u{212B}\u{2132}\u{2160}-\u{216F}\u{2183}",
                    r"\u{24B6}-\u{24CF}\u{2C00}-\u{2C2F}\u{2C60}\u{2C62}-\u{2C64}\u{2C67}\u{2C69}",
                    r"\u{2C6B}\u{2C6D}-\u{2C70}\u{2C72}\u{2C75}\u{2C7E}-\u{2C80}\u{2C82}\u{2C84}",
                    r"\u{2C86}\u{2C88}\u{2C8A}\u{2C8C}\u{2C8E}\u{2C90}\u{2C92}\u{2C94}\u{2C96}",
                    r"\u{2C98}\u{2C9A}\u{2C9C}\u{2C9E}\u{2CA0}\u{2CA2}\u{2CA4}\u{2CA6}\u{2CA8}",
                    r"\u{2CAA}\u{2CAC}\u{2CAE}\u{2CB0}\u{2CB2}\u{2CB4}\u{2CB6}\u{2CB8}\u{2CBA}",
                    r"\u{2CBC}\u{2CBE}\u{2CC0}\u{2CC2}\u{2CC4}\u{2CC6}\u{2CC8}\u{2CCA}\u{2CCC}",
                    r"\u{2CCE}\u{2CD0}\u{2CD2}\u{2CD4}\u{2CD6}\u{2CD8}\u{2CDA}\u{2CDC}\u{2CDE}",
                    r"\u{2CE0}\u{2CE2}\u{2CEB}\u{2CED}\u{2CF2}\u{A640}\u{A642}\u{A644}\u{A646}",
                    r"\u{A648}\u{A64A}\u{A64C}\u{A64E}\u{A650}\u{A652}\u{A654}\u{A656}\u{A658}",
                    r"\u{A65A}\u{A65C}\u{A65E}\u{A660}\u{A662}\u{A664}\u{A666}\u{A668}\u{A66A}",
                    r"\u{A66C}\u{A680}\u{A682}\u{A684}\u{A686}\u{A688}\u{A68A}\u{A68C}\u{A68E}",
                    r"\u{A690}\u{A692}\u{A694}\u{A696}\u{A698}\u{A69A}\u{A722}\u{A724}\u{A726}",
                    r"\u{A728}\u{A72A}\u{A72C}\u{A72E}\u{A732}\u{A734}\u{A736}\u{A738}\u{A73A}",
                    r"\u{A73C}\u{A73E}\u{A740}\u{A742}\u{A744}\u{A746}\u{A748}\u{A74A}\u{A74C}",
                    r"\u{A74E}\u{A750}\u{A752}\u{A754}\u{A756}\u{A758}\u{A75A}\u{A75C}\u{A75E}",
                    r"\u{A760}\u{A762}\u{A764}\u{A766}\u{A768}\u{A76A}\u{A76C}\u{A76E}\u{A779}",
                    r"\u{A77B}\u{A77D}-\u{A77E}\u{A780}\u{A782}\u{A784}\u{A786}\u{A78B}\u{A78D}",
                    r"\u{A790}\u{A792}\u{A796}\u{A798}\u{A79A}\u{A79C}\u{A79E}\u{A7A0}\u{A7A2}",
                    r"\u{A7A4}\u{A7A6}\u{A7A8}\u{A7AA}-\u{A7AE}\u{A7B0}-\u{A7B4}\u{A7B6}\u{A7B8}",
                    r"\u{A7BA}\u{A7BC}\u{A7BE}\u{A7C0}\u{A7C2}\u{A7C4}-\u{A7C7}\u{A7C9}",
                    r"\u{A7CB}-\u{A7CC}\u{A7CE}\u{A7D0}\u{A7D2}\u{A7D4}\u{A7D6}\u{A7D8}\u{A7DA}",
                    r"\u{A7DC}\u{A7F5}\u{FF21}-\u{FF3A}\u{10400}-\u{10427}\u{104B0}-\u{104D3}",
                    r"\u{10570}-\u{1057A}\u{1057C}-\u{1058A}\u{1058C}-\u{10592}\u{10594}-\u{10595}",
                    r"\u{10C80}-\u{10CB2}\u{10D50}-\u{10D65}\u{118A0}-\u{118BF}\u{16E40}-\u{16E5F}",
                    r"\u{16EA0}-\u{16EB8}\u{1E900}-\u{1E921}",
                )),
                "Changes_When_NFKC_Casefolded" | "CWKCF" => Some(concat!(
                    r"\u{41}-\u{5A}\u{A0}\u{A8}\u{AA}\u{AD}\u{AF}\u{B2}-\u{B5}\u{B8}-\u{BA}",
                    r"\u{BC}-\u{BE}\u{C0}-\u{D6}\u{D8}-\u{DF}\u{100}\u{102}\u{104}\u{106}\u{108}",
                    r"\u{10A}\u{10C}\u{10E}\u{110}\u{112}\u{114}\u{116}\u{118}\u{11A}\u{11C}",
                    r"\u{11E}\u{120}\u{122}\u{124}\u{126}\u{128}\u{12A}\u{12C}\u{12E}\u{130}",
                    r"\u{132}-\u{134}\u{136}\u{139}\u{13B}\u{13D}\u{13F}-\u{141}\u{143}\u{145}",
                    r"\u{147}\u{149}-\u{14A}\u{14C}\u{14E}\u{150}\u{152}\u{154}\u{156}\u{158}",
                    r"\u{15A}\u{15C}\u{15E}\u{160}\u{162}\u{164}\u{166}\u{168}\u{16A}\u{16C}",
                    r"\u{16E}\u{170}\u{172}\u{174}\u{176}\u{178}-\u{179}\u{17B}\u{17D}\u{17F}",
                    r"\u{181}-\u{182}\u{184}\u{186}-\u{187}\u{189}-\u{18B}\u{18E}-\u{191}",
                    r"\u{193}-\u{194}\u{196}-\u{198}\u{19C}-\u{19D}\u{19F}-\u{1A0}\u{1A2}\u{1A4}",
                    r"\u{1A6}-\u{1A7}\u{1A9}\u{1AC}\u{1AE}-\u{1AF}\u{1B1}-\u{1B3}\u{1B5}",
                    r"\u{1B7}-\u{1B8}\u{1BC}\u{1C4}-\u{1CD}\u{1CF}\u{1D1}\u{1D3}\u{1D5}\u{1D7}",
                    r"\u{1D9}\u{1DB}\u{1DE}\u{1E0}\u{1E2}\u{1E4}\u{1E6}\u{1E8}\u{1EA}\u{1EC}",
                    r"\u{1EE}\u{1F1}-\u{1F4}\u{1F6}-\u{1F8}\u{1FA}\u{1FC}\u{1FE}\u{200}\u{202}",
                    r"\u{204}\u{206}\u{208}\u{20A}\u{20C}\u{20E}\u{210}\u{212}\u{214}\u{216}",
                    r"\u{218}\u{21A}\u{21C}\u{21E}\u{220}\u{222}\u{224}\u{226}\u{228}\u{22A}",
                    r"\u{22C}\u{22E}\u{230}\u{232}\u{23A}-\u{23B}\u{23D}-\u{23E}\u{241}",
                    r"\u{243}-\u{246}\u{248}\u{24A}\u{24C}\u{24E}\u{2B0}-\u{2B8}\u{2D8}-\u{2DD}",
                    r"\u{2E0}-\u{2E4}\u{340}-\u{341}\u{343}-\u{345}\u{34F}\u{370}\u{372}\u{374}",
                    r"\u{376}\u{37A}\u{37E}-\u{37F}\u{384}-\u{38A}\u{38C}\u{38E}-\u{38F}",
                    r"\u{391}-\u{3A1}\u{3A3}-\u{3AB}\u{3C2}\u{3CF}-\u{3D6}\u{3D8}\u{3DA}\u{3DC}",
                    r"\u{3DE}\u{3E0}\u{3E2}\u{3E4}\u{3E6}\u{3E8}\u{3EA}\u{3EC}\u{3EE}",
                    r"\u{3F0}-\u{3F2}\u{3F4}-\u{3F5}\u{3F7}\u{3F9}-\u{3FA}\u{3FD}-\u{42F}\u{460}",
                    r"\u{462}\u{464}\u{466}\u{468}\u{46A}\u{46C}\u{46E}\u{470}\u{472}\u{474}",
                    r"\u{476}\u{478}\u{47A}\u{47C}\u{47E}\u{480}\u{48A}\u{48C}\u{48E}\u{490}",
                    r"\u{492}\u{494}\u{496}\u{498}\u{49A}\u{49C}\u{49E}\u{4A0}\u{4A2}\u{4A4}",
                    r"\u{4A6}\u{4A8}\u{4AA}\u{4AC}\u{4AE}\u{4B0}\u{4B2}\u{4B4}\u{4B6}\u{4B8}",
                    r"\u{4BA}\u{4BC}\u{4BE}\u{4C0}-\u{4C1}\u{4C3}\u{4C5}\u{4C7}\u{4C9}\u{4CB}",
                    r"\u{4CD}\u{4D0}\u{4D2}\u{4D4}\u{4D6}\u{4D8}\u{4DA}\u{4DC}\u{4DE}\u{4E0}",
                    r"\u{4E2}\u{4E4}\u{4E6}\u{4E8}\u{4EA}\u{4EC}\u{4EE}\u{4F0}\u{4F2}\u{4F4}",
                    r"\u{4F6}\u{4F8}\u{4FA}\u{4FC}\u{4FE}\u{500}\u{502}\u{504}\u{506}\u{508}",
                    r"\u{50A}\u{50C}\u{50E}\u{510}\u{512}\u{514}\u{516}\u{518}\u{51A}\u{51C}",
                    r"\u{51E}\u{520}\u{522}\u{524}\u{526}\u{528}\u{52A}\u{52C}\u{52E}",
                    r"\u{531}-\u{556}\u{587}\u{61C}\u{675}-\u{678}\u{958}-\u{95F}\u{9DC}-\u{9DD}",
                    r"\u{9DF}\u{A33}\u{A36}\u{A59}-\u{A5B}\u{A5E}\u{B5C}-\u{B5D}\u{E33}\u{EB3}",
                    r"\u{EDC}-\u{EDD}\u{F0C}\u{F43}\u{F4D}\u{F52}\u{F57}\u{F5C}\u{F69}\u{F73}",
                    r"\u{F75}-\u{F79}\u{F81}\u{F93}\u{F9D}\u{FA2}\u{FA7}\u{FAC}\u{FB9}",
                    r"\u{10A0}-\u{10C5}\u{10C7}\u{10CD}\u{10FC}\u{115F}-\u{1160}\u{13F8}-\u{13FD}",
                    r"\u{17B4}-\u{17B5}\u{180B}-\u{180F}\u{1C80}-\u{1C89}\u{1C90}-\u{1CBA}",
                    r"\u{1CBD}-\u{1CBF}\u{1D2C}-\u{1D2E}\u{1D30}-\u{1D3A}\u{1D3C}-\u{1D4D}",
                    r"\u{1D4F}-\u{1D6A}\u{1D78}\u{1D9B}-\u{1DBF}\u{1E00}\u{1E02}\u{1E04}\u{1E06}",
                    r"\u{1E08}\u{1E0A}\u{1E0C}\u{1E0E}\u{1E10}\u{1E12}\u{1E14}\u{1E16}\u{1E18}",
                    r"\u{1E1A}\u{1E1C}\u{1E1E}\u{1E20}\u{1E22}\u{1E24}\u{1E26}\u{1E28}\u{1E2A}",
                    r"\u{1E2C}\u{1E2E}\u{1E30}\u{1E32}\u{1E34}\u{1E36}\u{1E38}\u{1E3A}\u{1E3C}",
                    r"\u{1E3E}\u{1E40}\u{1E42}\u{1E44}\u{1E46}\u{1E48}\u{1E4A}\u{1E4C}\u{1E4E}",
                    r"\u{1E50}\u{1E52}\u{1E54}\u{1E56}\u{1E58}\u{1E5A}\u{1E5C}\u{1E5E}\u{1E60}",
                    r"\u{1E62}\u{1E64}\u{1E66}\u{1E68}\u{1E6A}\u{1E6C}\u{1E6E}\u{1E70}\u{1E72}",
                    r"\u{1E74}\u{1E76}\u{1E78}\u{1E7A}\u{1E7C}\u{1E7E}\u{1E80}\u{1E82}\u{1E84}",
                    r"\u{1E86}\u{1E88}\u{1E8A}\u{1E8C}\u{1E8E}\u{1E90}\u{1E92}\u{1E94}",
                    r"\u{1E9A}-\u{1E9B}\u{1E9E}\u{1EA0}\u{1EA2}\u{1EA4}\u{1EA6}\u{1EA8}\u{1EAA}",
                    r"\u{1EAC}\u{1EAE}\u{1EB0}\u{1EB2}\u{1EB4}\u{1EB6}\u{1EB8}\u{1EBA}\u{1EBC}",
                    r"\u{1EBE}\u{1EC0}\u{1EC2}\u{1EC4}\u{1EC6}\u{1EC8}\u{1ECA}\u{1ECC}\u{1ECE}",
                    r"\u{1ED0}\u{1ED2}\u{1ED4}\u{1ED6}\u{1ED8}\u{1EDA}\u{1EDC}\u{1EDE}\u{1EE0}",
                    r"\u{1EE2}\u{1EE4}\u{1EE6}\u{1EE8}\u{1EEA}\u{1EEC}\u{1EEE}\u{1EF0}\u{1EF2}",
                    r"\u{1EF4}\u{1EF6}\u{1EF8}\u{1EFA}\u{1EFC}\u{1EFE}\u{1F08}-\u{1F0F}",
                    r"\u{1F18}-\u{1F1D}\u{1F28}-\u{1F2F}\u{1F38}-\u{1F3F}\u{1F48}-\u{1F4D}\u{1F59}",
                    r"\u{1F5B}\u{1F5D}\u{1F5F}\u{1F68}-\u{1F6F}\u{1F71}\u{1F73}\u{1F75}\u{1F77}",
                    r"\u{1F79}\u{1F7B}\u{1F7D}\u{1F80}-\u{1FAF}\u{1FB2}-\u{1FB4}\u{1FB7}-\u{1FC4}",
                    r"\u{1FC7}-\u{1FCF}\u{1FD3}\u{1FD8}-\u{1FDB}\u{1FDD}-\u{1FDF}\u{1FE3}",
                    r"\u{1FE8}-\u{1FEF}\u{1FF2}-\u{1FF4}\u{1FF7}-\u{1FFE}\u{2000}-\u{200F}\u{2011}",
                    r"\u{2017}\u{2024}-\u{2026}\u{202A}-\u{202F}\u{2033}-\u{2034}\u{2036}-\u{2037}",
                    r"\u{203C}\u{203E}\u{2047}-\u{2049}\u{2057}\u{205F}-\u{2071}\u{2074}-\u{208E}",
                    r"\u{2090}-\u{209C}\u{20A8}\u{2100}-\u{2103}\u{2105}-\u{2107}\u{2109}-\u{2113}",
                    r"\u{2115}-\u{2116}\u{2119}-\u{211D}\u{2120}-\u{2122}\u{2124}\u{2126}\u{2128}",
                    r"\u{212A}-\u{212D}\u{212F}-\u{2139}\u{213B}-\u{2140}\u{2145}-\u{2149}",
                    r"\u{2150}-\u{217F}\u{2183}\u{2189}\u{222C}-\u{222D}\u{222F}-\u{2230}",
                    r"\u{2329}-\u{232A}\u{2460}-\u{24EA}\u{2A0C}\u{2A74}-\u{2A76}\u{2ADC}",
                    r"\u{2C00}-\u{2C2F}\u{2C60}\u{2C62}-\u{2C64}\u{2C67}\u{2C69}\u{2C6B}",
                    r"\u{2C6D}-\u{2C70}\u{2C72}\u{2C75}\u{2C7C}-\u{2C80}\u{2C82}\u{2C84}\u{2C86}",
                    r"\u{2C88}\u{2C8A}\u{2C8C}\u{2C8E}\u{2C90}\u{2C92}\u{2C94}\u{2C96}\u{2C98}",
                    r"\u{2C9A}\u{2C9C}\u{2C9E}\u{2CA0}\u{2CA2}\u{2CA4}\u{2CA6}\u{2CA8}\u{2CAA}",
                    r"\u{2CAC}\u{2CAE}\u{2CB0}\u{2CB2}\u{2CB4}\u{2CB6}\u{2CB8}\u{2CBA}\u{2CBC}",
                    r"\u{2CBE}\u{2CC0}\u{2CC2}\u{2CC4}\u{2CC6}\u{2CC8}\u{2CCA}\u{2CCC}\u{2CCE}",
                    r"\u{2CD0}\u{2CD2}\u{2CD4}\u{2CD6}\u{2CD8}\u{2CDA}\u{2CDC}\u{2CDE}\u{2CE0}",
                    r"\u{2CE2}\u{2CEB}\u{2CED}\u{2CF2}\u{2D6F}\u{2E9F}\u{2EF3}\u{2F00}-\u{2FD5}",
                    r"\u{3000}\u{3036}\u{3038}-\u{303A}\u{309B}-\u{309C}\u{309F}\u{30FF}",
                    r"\u{3131}-\u{318E}\u{3192}-\u{319F}\u{3200}-\u{321E}\u{3220}-\u{3247}",
                    r"\u{3250}-\u{327E}\u{3280}-\u{33FF}\u{A640}\u{A642}\u{A644}\u{A646}\u{A648}",
                    r"\u{A64A}\u{A64C}\u{A64E}\u{A650}\u{A652}\u{A654}\u{A656}\u{A658}\u{A65A}",
                    r"\u{A65C}\u{A65E}\u{A660}\u{A662}\u{A664}\u{A666}\u{A668}\u{A66A}\u{A66C}",
                    r"\u{A680}\u{A682}\u{A684}\u{A686}\u{A688}\u{A68A}\u{A68C}\u{A68E}\u{A690}",
                    r"\u{A692}\u{A694}\u{A696}\u{A698}\u{A69A}\u{A69C}-\u{A69D}\u{A722}\u{A724}",
                    r"\u{A726}\u{A728}\u{A72A}\u{A72C}\u{A72E}\u{A732}\u{A734}\u{A736}\u{A738}",
                    r"\u{A73A}\u{A73C}\u{A73E}\u{A740}\u{A742}\u{A744}\u{A746}\u{A748}\u{A74A}",
                    r"\u{A74C}\u{A74E}\u{A750}\u{A752}\u{A754}\u{A756}\u{A758}\u{A75A}\u{A75C}",
                    r"\u{A75E}\u{A760}\u{A762}\u{A764}\u{A766}\u{A768}\u{A76A}\u{A76C}\u{A76E}",
                    r"\u{A770}\u{A779}\u{A77B}\u{A77D}-\u{A77E}\u{A780}\u{A782}\u{A784}\u{A786}",
                    r"\u{A78B}\u{A78D}\u{A790}\u{A792}\u{A796}\u{A798}\u{A79A}\u{A79C}\u{A79E}",
                    r"\u{A7A0}\u{A7A2}\u{A7A4}\u{A7A6}\u{A7A8}\u{A7AA}-\u{A7AE}\u{A7B0}-\u{A7B4}",
                    r"\u{A7B6}\u{A7B8}\u{A7BA}\u{A7BC}\u{A7BE}\u{A7C0}\u{A7C2}\u{A7C4}-\u{A7C7}",
                    r"\u{A7C9}\u{A7CB}-\u{A7CC}\u{A7CE}\u{A7D0}\u{A7D2}\u{A7D4}\u{A7D6}\u{A7D8}",
                    r"\u{A7DA}\u{A7DC}\u{A7F1}-\u{A7F5}\u{A7F8}-\u{A7F9}\u{AB5C}-\u{AB5F}\u{AB69}",
                    r"\u{AB70}-\u{ABBF}\u{F900}-\u{FA0D}\u{FA10}\u{FA12}\u{FA15}-\u{FA1E}\u{FA20}",
                    r"\u{FA22}\u{FA25}-\u{FA26}\u{FA2A}-\u{FA6D}\u{FA70}-\u{FAD9}\u{FB00}-\u{FB06}",
                    r"\u{FB13}-\u{FB17}\u{FB1D}\u{FB1F}-\u{FB36}\u{FB38}-\u{FB3C}\u{FB3E}",
                    r"\u{FB40}-\u{FB41}\u{FB43}-\u{FB44}\u{FB46}-\u{FBB1}\u{FBD3}-\u{FD3D}",
                    r"\u{FD50}-\u{FD8F}\u{FD92}-\u{FDC7}\u{FDF0}-\u{FDFC}\u{FE00}-\u{FE19}",
                    r"\u{FE30}-\u{FE44}\u{FE47}-\u{FE52}\u{FE54}-\u{FE66}\u{FE68}-\u{FE6B}",
                    r"\u{FE70}-\u{FE72}\u{FE74}\u{FE76}-\u{FEFC}\u{FEFF}\u{FF01}-\u{FFBE}",
                    r"\u{FFC2}-\u{FFC7}\u{FFCA}-\u{FFCF}\u{FFD2}-\u{FFD7}\u{FFDA}-\u{FFDC}",
                    r"\u{FFE0}-\u{FFE6}\u{FFE8}-\u{FFEE}\u{FFF0}-\u{FFF8}\u{10400}-\u{10427}",
                    r"\u{104B0}-\u{104D3}\u{10570}-\u{1057A}\u{1057C}-\u{1058A}\u{1058C}-\u{10592}",
                    r"\u{10594}-\u{10595}\u{10781}-\u{10785}\u{10787}-\u{107B0}\u{107B2}-\u{107BA}",
                    r"\u{10C80}-\u{10CB2}\u{10D50}-\u{10D65}\u{118A0}-\u{118BF}\u{16E40}-\u{16E5F}",
                    r"\u{16EA0}-\u{16EB8}\u{1BCA0}-\u{1BCA3}\u{1CCD6}-\u{1CCF9}\u{1D15E}-\u{1D164}",
                    r"\u{1D173}-\u{1D17A}\u{1D1BB}-\u{1D1C0}\u{1D400}-\u{1D454}\u{1D456}-\u{1D49C}",
                    r"\u{1D49E}-\u{1D49F}\u{1D4A2}\u{1D4A5}-\u{1D4A6}\u{1D4A9}-\u{1D4AC}",
                    r"\u{1D4AE}-\u{1D4B9}\u{1D4BB}\u{1D4BD}-\u{1D4C3}\u{1D4C5}-\u{1D505}",
                    r"\u{1D507}-\u{1D50A}\u{1D50D}-\u{1D514}\u{1D516}-\u{1D51C}\u{1D51E}-\u{1D539}",
                    r"\u{1D53B}-\u{1D53E}\u{1D540}-\u{1D544}\u{1D546}\u{1D54A}-\u{1D550}",
                    r"\u{1D552}-\u{1D6A5}\u{1D6A8}-\u{1D7CB}\u{1D7CE}-\u{1D7FF}\u{1E030}-\u{1E06D}",
                    r"\u{1E900}-\u{1E921}\u{1EE00}-\u{1EE03}\u{1EE05}-\u{1EE1F}\u{1EE21}-\u{1EE22}",
                    r"\u{1EE24}\u{1EE27}\u{1EE29}-\u{1EE32}\u{1EE34}-\u{1EE37}\u{1EE39}\u{1EE3B}",
                    r"\u{1EE42}\u{1EE47}\u{1EE49}\u{1EE4B}\u{1EE4D}-\u{1EE4F}\u{1EE51}-\u{1EE52}",
                    r"\u{1EE54}\u{1EE57}\u{1EE59}\u{1EE5B}\u{1EE5D}\u{1EE5F}\u{1EE61}-\u{1EE62}",
                    r"\u{1EE64}\u{1EE67}-\u{1EE6A}\u{1EE6C}-\u{1EE72}\u{1EE74}-\u{1EE77}",
                    r"\u{1EE79}-\u{1EE7C}\u{1EE7E}\u{1EE80}-\u{1EE89}\u{1EE8B}-\u{1EE9B}",
                    r"\u{1EEA1}-\u{1EEA3}\u{1EEA5}-\u{1EEA9}\u{1EEAB}-\u{1EEBB}\u{1F100}-\u{1F10A}",
                    r"\u{1F110}-\u{1F12E}\u{1F130}-\u{1F14F}\u{1F16A}-\u{1F16C}\u{1F190}",
                    r"\u{1F200}-\u{1F202}\u{1F210}-\u{1F23B}\u{1F240}-\u{1F248}\u{1F250}-\u{1F251}",
                    r"\u{1FBF0}-\u{1FBF9}\u{2F800}-\u{2FA1D}\u{E0000}-\u{E0FFF}",
                )),
                "Changes_When_Titlecased" | "CWT" => Some(concat!(
                    r"\u{61}-\u{7A}\u{B5}\u{DF}-\u{F6}\u{F8}-\u{FF}\u{101}\u{103}\u{105}\u{107}",
                    r"\u{109}\u{10B}\u{10D}\u{10F}\u{111}\u{113}\u{115}\u{117}\u{119}\u{11B}",
                    r"\u{11D}\u{11F}\u{121}\u{123}\u{125}\u{127}\u{129}\u{12B}\u{12D}\u{12F}",
                    r"\u{131}\u{133}\u{135}\u{137}\u{13A}\u{13C}\u{13E}\u{140}\u{142}\u{144}",
                    r"\u{146}\u{148}-\u{149}\u{14B}\u{14D}\u{14F}\u{151}\u{153}\u{155}\u{157}",
                    r"\u{159}\u{15B}\u{15D}\u{15F}\u{161}\u{163}\u{165}\u{167}\u{169}\u{16B}",
                    r"\u{16D}\u{16F}\u{171}\u{173}\u{175}\u{177}\u{17A}\u{17C}\u{17E}-\u{180}",
                    r"\u{183}\u{185}\u{188}\u{18C}\u{192}\u{195}\u{199}-\u{19B}\u{19E}\u{1A1}",
                    r"\u{1A3}\u{1A5}\u{1A8}\u{1AD}\u{1B0}\u{1B4}\u{1B6}\u{1B9}\u{1BD}\u{1BF}",
                    r"\u{1C4}\u{1C6}-\u{1C7}\u{1C9}-\u{1CA}\u{1CC}\u{1CE}\u{1D0}\u{1D2}\u{1D4}",
                    r"\u{1D6}\u{1D8}\u{1DA}\u{1DC}-\u{1DD}\u{1DF}\u{1E1}\u{1E3}\u{1E5}\u{1E7}",
                    r"\u{1E9}\u{1EB}\u{1ED}\u{1EF}-\u{1F1}\u{1F3}\u{1F5}\u{1F9}\u{1FB}\u{1FD}",
                    r"\u{1FF}\u{201}\u{203}\u{205}\u{207}\u{209}\u{20B}\u{20D}\u{20F}\u{211}",
                    r"\u{213}\u{215}\u{217}\u{219}\u{21B}\u{21D}\u{21F}\u{223}\u{225}\u{227}",
                    r"\u{229}\u{22B}\u{22D}\u{22F}\u{231}\u{233}\u{23C}\u{23F}-\u{240}\u{242}",
                    r"\u{247}\u{249}\u{24B}\u{24D}\u{24F}-\u{254}\u{256}-\u{257}\u{259}",
                    r"\u{25B}-\u{25C}\u{260}-\u{261}\u{263}-\u{266}\u{268}-\u{26C}\u{26F}",
                    r"\u{271}-\u{272}\u{275}\u{27D}\u{280}\u{282}-\u{283}\u{287}-\u{28C}\u{292}",
                    r"\u{29D}-\u{29E}\u{345}\u{371}\u{373}\u{377}\u{37B}-\u{37D}\u{390}",
                    r"\u{3AC}-\u{3CE}\u{3D0}-\u{3D1}\u{3D5}-\u{3D7}\u{3D9}\u{3DB}\u{3DD}\u{3DF}",
                    r"\u{3E1}\u{3E3}\u{3E5}\u{3E7}\u{3E9}\u{3EB}\u{3ED}\u{3EF}-\u{3F3}\u{3F5}",
                    r"\u{3F8}\u{3FB}\u{430}-\u{45F}\u{461}\u{463}\u{465}\u{467}\u{469}\u{46B}",
                    r"\u{46D}\u{46F}\u{471}\u{473}\u{475}\u{477}\u{479}\u{47B}\u{47D}\u{47F}",
                    r"\u{481}\u{48B}\u{48D}\u{48F}\u{491}\u{493}\u{495}\u{497}\u{499}\u{49B}",
                    r"\u{49D}\u{49F}\u{4A1}\u{4A3}\u{4A5}\u{4A7}\u{4A9}\u{4AB}\u{4AD}\u{4AF}",
                    r"\u{4B1}\u{4B3}\u{4B5}\u{4B7}\u{4B9}\u{4BB}\u{4BD}\u{4BF}\u{4C2}\u{4C4}",
                    r"\u{4C6}\u{4C8}\u{4CA}\u{4CC}\u{4CE}-\u{4CF}\u{4D1}\u{4D3}\u{4D5}\u{4D7}",
                    r"\u{4D9}\u{4DB}\u{4DD}\u{4DF}\u{4E1}\u{4E3}\u{4E5}\u{4E7}\u{4E9}\u{4EB}",
                    r"\u{4ED}\u{4EF}\u{4F1}\u{4F3}\u{4F5}\u{4F7}\u{4F9}\u{4FB}\u{4FD}\u{4FF}",
                    r"\u{501}\u{503}\u{505}\u{507}\u{509}\u{50B}\u{50D}\u{50F}\u{511}\u{513}",
                    r"\u{515}\u{517}\u{519}\u{51B}\u{51D}\u{51F}\u{521}\u{523}\u{525}\u{527}",
                    r"\u{529}\u{52B}\u{52D}\u{52F}\u{561}-\u{587}\u{13F8}-\u{13FD}",
                    r"\u{1C80}-\u{1C88}\u{1C8A}\u{1D79}\u{1D7D}\u{1D8E}\u{1E01}\u{1E03}\u{1E05}",
                    r"\u{1E07}\u{1E09}\u{1E0B}\u{1E0D}\u{1E0F}\u{1E11}\u{1E13}\u{1E15}\u{1E17}",
                    r"\u{1E19}\u{1E1B}\u{1E1D}\u{1E1F}\u{1E21}\u{1E23}\u{1E25}\u{1E27}\u{1E29}",
                    r"\u{1E2B}\u{1E2D}\u{1E2F}\u{1E31}\u{1E33}\u{1E35}\u{1E37}\u{1E39}\u{1E3B}",
                    r"\u{1E3D}\u{1E3F}\u{1E41}\u{1E43}\u{1E45}\u{1E47}\u{1E49}\u{1E4B}\u{1E4D}",
                    r"\u{1E4F}\u{1E51}\u{1E53}\u{1E55}\u{1E57}\u{1E59}\u{1E5B}\u{1E5D}\u{1E5F}",
                    r"\u{1E61}\u{1E63}\u{1E65}\u{1E67}\u{1E69}\u{1E6B}\u{1E6D}\u{1E6F}\u{1E71}",
                    r"\u{1E73}\u{1E75}\u{1E77}\u{1E79}\u{1E7B}\u{1E7D}\u{1E7F}\u{1E81}\u{1E83}",
                    r"\u{1E85}\u{1E87}\u{1E89}\u{1E8B}\u{1E8D}\u{1E8F}\u{1E91}\u{1E93}",
                    r"\u{1E95}-\u{1E9B}\u{1EA1}\u{1EA3}\u{1EA5}\u{1EA7}\u{1EA9}\u{1EAB}\u{1EAD}",
                    r"\u{1EAF}\u{1EB1}\u{1EB3}\u{1EB5}\u{1EB7}\u{1EB9}\u{1EBB}\u{1EBD}\u{1EBF}",
                    r"\u{1EC1}\u{1EC3}\u{1EC5}\u{1EC7}\u{1EC9}\u{1ECB}\u{1ECD}\u{1ECF}\u{1ED1}",
                    r"\u{1ED3}\u{1ED5}\u{1ED7}\u{1ED9}\u{1EDB}\u{1EDD}\u{1EDF}\u{1EE1}\u{1EE3}",
                    r"\u{1EE5}\u{1EE7}\u{1EE9}\u{1EEB}\u{1EED}\u{1EEF}\u{1EF1}\u{1EF3}\u{1EF5}",
                    r"\u{1EF7}\u{1EF9}\u{1EFB}\u{1EFD}\u{1EFF}-\u{1F07}\u{1F10}-\u{1F15}",
                    r"\u{1F20}-\u{1F27}\u{1F30}-\u{1F37}\u{1F40}-\u{1F45}\u{1F50}-\u{1F57}",
                    r"\u{1F60}-\u{1F67}\u{1F70}-\u{1F7D}\u{1F80}-\u{1F87}\u{1F90}-\u{1F97}",
                    r"\u{1FA0}-\u{1FA7}\u{1FB0}-\u{1FB4}\u{1FB6}-\u{1FB7}\u{1FBE}\u{1FC2}-\u{1FC4}",
                    r"\u{1FC6}-\u{1FC7}\u{1FD0}-\u{1FD3}\u{1FD6}-\u{1FD7}\u{1FE0}-\u{1FE7}",
                    r"\u{1FF2}-\u{1FF4}\u{1FF6}-\u{1FF7}\u{214E}\u{2170}-\u{217F}\u{2184}",
                    r"\u{24D0}-\u{24E9}\u{2C30}-\u{2C5F}\u{2C61}\u{2C65}-\u{2C66}\u{2C68}\u{2C6A}",
                    r"\u{2C6C}\u{2C73}\u{2C76}\u{2C81}\u{2C83}\u{2C85}\u{2C87}\u{2C89}\u{2C8B}",
                    r"\u{2C8D}\u{2C8F}\u{2C91}\u{2C93}\u{2C95}\u{2C97}\u{2C99}\u{2C9B}\u{2C9D}",
                    r"\u{2C9F}\u{2CA1}\u{2CA3}\u{2CA5}\u{2CA7}\u{2CA9}\u{2CAB}\u{2CAD}\u{2CAF}",
                    r"\u{2CB1}\u{2CB3}\u{2CB5}\u{2CB7}\u{2CB9}\u{2CBB}\u{2CBD}\u{2CBF}\u{2CC1}",
                    r"\u{2CC3}\u{2CC5}\u{2CC7}\u{2CC9}\u{2CCB}\u{2CCD}\u{2CCF}\u{2CD1}\u{2CD3}",
                    r"\u{2CD5}\u{2CD7}\u{2CD9}\u{2CDB}\u{2CDD}\u{2CDF}\u{2CE1}\u{2CE3}\u{2CEC}",
                    r"\u{2CEE}\u{2CF3}\u{2D00}-\u{2D25}\u{2D27}\u{2D2D}\u{A641}\u{A643}\u{A645}",
                    r"\u{A647}\u{A649}\u{A64B}\u{A64D}\u{A64F}\u{A651}\u{A653}\u{A655}\u{A657}",
                    r"\u{A659}\u{A65B}\u{A65D}\u{A65F}\u{A661}\u{A663}\u{A665}\u{A667}\u{A669}",
                    r"\u{A66B}\u{A66D}\u{A681}\u{A683}\u{A685}\u{A687}\u{A689}\u{A68B}\u{A68D}",
                    r"\u{A68F}\u{A691}\u{A693}\u{A695}\u{A697}\u{A699}\u{A69B}\u{A723}\u{A725}",
                    r"\u{A727}\u{A729}\u{A72B}\u{A72D}\u{A72F}\u{A733}\u{A735}\u{A737}\u{A739}",
                    r"\u{A73B}\u{A73D}\u{A73F}\u{A741}\u{A743}\u{A745}\u{A747}\u{A749}\u{A74B}",
                    r"\u{A74D}\u{A74F}\u{A751}\u{A753}\u{A755}\u{A757}\u{A759}\u{A75B}\u{A75D}",
                    r"\u{A75F}\u{A761}\u{A763}\u{A765}\u{A767}\u{A769}\u{A76B}\u{A76D}\u{A76F}",
                    r"\u{A77A}\u{A77C}\u{A77F}\u{A781}\u{A783}\u{A785}\u{A787}\u{A78C}\u{A791}",
                    r"\u{A793}-\u{A794}\u{A797}\u{A799}\u{A79B}\u{A79D}\u{A79F}\u{A7A1}\u{A7A3}",
                    r"\u{A7A5}\u{A7A7}\u{A7A9}\u{A7B5}\u{A7B7}\u{A7B9}\u{A7BB}\u{A7BD}\u{A7BF}",
                    r"\u{A7C1}\u{A7C3}\u{A7C8}\u{A7CA}\u{A7CD}\u{A7CF}\u{A7D1}\u{A7D3}\u{A7D5}",
                    r"\u{A7D7}\u{A7D9}\u{A7DB}\u{A7F6}\u{AB53}\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}",
                    r"\u{FB13}-\u{FB17}\u{FF41}-\u{FF5A}\u{10428}-\u{1044F}\u{104D8}-\u{104FB}",
                    r"\u{10597}-\u{105A1}\u{105A3}-\u{105B1}\u{105B3}-\u{105B9}\u{105BB}-\u{105BC}",
                    r"\u{10CC0}-\u{10CF2}\u{10D70}-\u{10D85}\u{118C0}-\u{118DF}\u{16E60}-\u{16E7F}",
                    r"\u{16EBB}-\u{16ED3}\u{1E922}-\u{1E943}",
                )),
                "Changes_When_Uppercased" | "CWU" => Some(concat!(
                    r"\u{61}-\u{7A}\u{B5}\u{DF}-\u{F6}\u{F8}-\u{FF}\u{101}\u{103}\u{105}\u{107}",
                    r"\u{109}\u{10B}\u{10D}\u{10F}\u{111}\u{113}\u{115}\u{117}\u{119}\u{11B}",
                    r"\u{11D}\u{11F}\u{121}\u{123}\u{125}\u{127}\u{129}\u{12B}\u{12D}\u{12F}",
                    r"\u{131}\u{133}\u{135}\u{137}\u{13A}\u{13C}\u{13E}\u{140}\u{142}\u{144}",
                    r"\u{146}\u{148}-\u{149}\u{14B}\u{14D}\u{14F}\u{151}\u{153}\u{155}\u{157}",
                    r"\u{159}\u{15B}\u{15D}\u{15F}\u{161}\u{163}\u{165}\u{167}\u{169}\u{16B}",
                    r"\u{16D}\u{16F}\u{171}\u{173}\u{175}\u{177}\u{17A}\u{17C}\u{17E}-\u{180}",
                    r"\u{183}\u{185}\u{188}\u{18C}\u{192}\u{195}\u{199}-\u{19B}\u{19E}\u{1A1}",
                    r"\u{1A3}\u{1A5}\u{1A8}\u{1AD}\u{1B0}\u{1B4}\u{1B6}\u{1B9}\u{1BD}\u{1BF}",
                    r"\u{1C5}-\u{1C6}\u{1C8}-\u{1C9}\u{1CB}-\u{1CC}\u{1CE}\u{1D0}\u{1D2}\u{1D4}",
                    r"\u{1D6}\u{1D8}\u{1DA}\u{1DC}-\u{1DD}\u{1DF}\u{1E1}\u{1E3}\u{1E5}\u{1E7}",
                    r"\u{1E9}\u{1EB}\u{1ED}\u{1EF}-\u{1F0}\u{1F2}-\u{1F3}\u{1F5}\u{1F9}\u{1FB}",
                    r"\u{1FD}\u{1FF}\u{201}\u{203}\u{205}\u{207}\u{209}\u{20B}\u{20D}\u{20F}",
                    r"\u{211}\u{213}\u{215}\u{217}\u{219}\u{21B}\u{21D}\u{21F}\u{223}\u{225}",
                    r"\u{227}\u{229}\u{22B}\u{22D}\u{22F}\u{231}\u{233}\u{23C}\u{23F}-\u{240}",
                    r"\u{242}\u{247}\u{249}\u{24B}\u{24D}\u{24F}-\u{254}\u{256}-\u{257}\u{259}",
                    r"\u{25B}-\u{25C}\u{260}-\u{261}\u{263}-\u{266}\u{268}-\u{26C}\u{26F}",
                    r"\u{271}-\u{272}\u{275}\u{27D}\u{280}\u{282}-\u{283}\u{287}-\u{28C}\u{292}",
                    r"\u{29D}-\u{29E}\u{345}\u{371}\u{373}\u{377}\u{37B}-\u{37D}\u{390}",
                    r"\u{3AC}-\u{3CE}\u{3D0}-\u{3D1}\u{3D5}-\u{3D7}\u{3D9}\u{3DB}\u{3DD}\u{3DF}",
                    r"\u{3E1}\u{3E3}\u{3E5}\u{3E7}\u{3E9}\u{3EB}\u{3ED}\u{3EF}-\u{3F3}\u{3F5}",
                    r"\u{3F8}\u{3FB}\u{430}-\u{45F}\u{461}\u{463}\u{465}\u{467}\u{469}\u{46B}",
                    r"\u{46D}\u{46F}\u{471}\u{473}\u{475}\u{477}\u{479}\u{47B}\u{47D}\u{47F}",
                    r"\u{481}\u{48B}\u{48D}\u{48F}\u{491}\u{493}\u{495}\u{497}\u{499}\u{49B}",
                    r"\u{49D}\u{49F}\u{4A1}\u{4A3}\u{4A5}\u{4A7}\u{4A9}\u{4AB}\u{4AD}\u{4AF}",
                    r"\u{4B1}\u{4B3}\u{4B5}\u{4B7}\u{4B9}\u{4BB}\u{4BD}\u{4BF}\u{4C2}\u{4C4}",
                    r"\u{4C6}\u{4C8}\u{4CA}\u{4CC}\u{4CE}-\u{4CF}\u{4D1}\u{4D3}\u{4D5}\u{4D7}",
                    r"\u{4D9}\u{4DB}\u{4DD}\u{4DF}\u{4E1}\u{4E3}\u{4E5}\u{4E7}\u{4E9}\u{4EB}",
                    r"\u{4ED}\u{4EF}\u{4F1}\u{4F3}\u{4F5}\u{4F7}\u{4F9}\u{4FB}\u{4FD}\u{4FF}",
                    r"\u{501}\u{503}\u{505}\u{507}\u{509}\u{50B}\u{50D}\u{50F}\u{511}\u{513}",
                    r"\u{515}\u{517}\u{519}\u{51B}\u{51D}\u{51F}\u{521}\u{523}\u{525}\u{527}",
                    r"\u{529}\u{52B}\u{52D}\u{52F}\u{561}-\u{587}\u{10D0}-\u{10FA}",
                    r"\u{10FD}-\u{10FF}\u{13F8}-\u{13FD}\u{1C80}-\u{1C88}\u{1C8A}\u{1D79}\u{1D7D}",
                    r"\u{1D8E}\u{1E01}\u{1E03}\u{1E05}\u{1E07}\u{1E09}\u{1E0B}\u{1E0D}\u{1E0F}",
                    r"\u{1E11}\u{1E13}\u{1E15}\u{1E17}\u{1E19}\u{1E1B}\u{1E1D}\u{1E1F}\u{1E21}",
                    r"\u{1E23}\u{1E25}\u{1E27}\u{1E29}\u{1E2B}\u{1E2D}\u{1E2F}\u{1E31}\u{1E33}",
                    r"\u{1E35}\u{1E37}\u{1E39}\u{1E3B}\u{1E3D}\u{1E3F}\u{1E41}\u{1E43}\u{1E45}",
                    r"\u{1E47}\u{1E49}\u{1E4B}\u{1E4D}\u{1E4F}\u{1E51}\u{1E53}\u{1E55}\u{1E57}",
                    r"\u{1E59}\u{1E5B}\u{1E5D}\u{1E5F}\u{1E61}\u{1E63}\u{1E65}\u{1E67}\u{1E69}",
                    r"\u{1E6B}\u{1E6D}\u{1E6F}\u{1E71}\u{1E73}\u{1E75}\u{1E77}\u{1E79}\u{1E7B}",
                    r"\u{1E7D}\u{1E7F}\u{1E81}\u{1E83}\u{1E85}\u{1E87}\u{1E89}\u{1E8B}\u{1E8D}",
                    r"\u{1E8F}\u{1E91}\u{1E93}\u{1E95}-\u{1E9B}\u{1EA1}\u{1EA3}\u{1EA5}\u{1EA7}",
                    r"\u{1EA9}\u{1EAB}\u{1EAD}\u{1EAF}\u{1EB1}\u{1EB3}\u{1EB5}\u{1EB7}\u{1EB9}",
                    r"\u{1EBB}\u{1EBD}\u{1EBF}\u{1EC1}\u{1EC3}\u{1EC5}\u{1EC7}\u{1EC9}\u{1ECB}",
                    r"\u{1ECD}\u{1ECF}\u{1ED1}\u{1ED3}\u{1ED5}\u{1ED7}\u{1ED9}\u{1EDB}\u{1EDD}",
                    r"\u{1EDF}\u{1EE1}\u{1EE3}\u{1EE5}\u{1EE7}\u{1EE9}\u{1EEB}\u{1EED}\u{1EEF}",
                    r"\u{1EF1}\u{1EF3}\u{1EF5}\u{1EF7}\u{1EF9}\u{1EFB}\u{1EFD}\u{1EFF}-\u{1F07}",
                    r"\u{1F10}-\u{1F15}\u{1F20}-\u{1F27}\u{1F30}-\u{1F37}\u{1F40}-\u{1F45}",
                    r"\u{1F50}-\u{1F57}\u{1F60}-\u{1F67}\u{1F70}-\u{1F7D}\u{1F80}-\u{1FB4}",
                    r"\u{1FB6}-\u{1FB7}\u{1FBC}\u{1FBE}\u{1FC2}-\u{1FC4}\u{1FC6}-\u{1FC7}\u{1FCC}",
                    r"\u{1FD0}-\u{1FD3}\u{1FD6}-\u{1FD7}\u{1FE0}-\u{1FE7}\u{1FF2}-\u{1FF4}",
                    r"\u{1FF6}-\u{1FF7}\u{1FFC}\u{214E}\u{2170}-\u{217F}\u{2184}\u{24D0}-\u{24E9}",
                    r"\u{2C30}-\u{2C5F}\u{2C61}\u{2C65}-\u{2C66}\u{2C68}\u{2C6A}\u{2C6C}\u{2C73}",
                    r"\u{2C76}\u{2C81}\u{2C83}\u{2C85}\u{2C87}\u{2C89}\u{2C8B}\u{2C8D}\u{2C8F}",
                    r"\u{2C91}\u{2C93}\u{2C95}\u{2C97}\u{2C99}\u{2C9B}\u{2C9D}\u{2C9F}\u{2CA1}",
                    r"\u{2CA3}\u{2CA5}\u{2CA7}\u{2CA9}\u{2CAB}\u{2CAD}\u{2CAF}\u{2CB1}\u{2CB3}",
                    r"\u{2CB5}\u{2CB7}\u{2CB9}\u{2CBB}\u{2CBD}\u{2CBF}\u{2CC1}\u{2CC3}\u{2CC5}",
                    r"\u{2CC7}\u{2CC9}\u{2CCB}\u{2CCD}\u{2CCF}\u{2CD1}\u{2CD3}\u{2CD5}\u{2CD7}",
                    r"\u{2CD9}\u{2CDB}\u{2CDD}\u{2CDF}\u{2CE1}\u{2CE3}\u{2CEC}\u{2CEE}\u{2CF3}",
                    r"\u{2D00}-\u{2D25}\u{2D27}\u{2D2D}\u{A641}\u{A643}\u{A645}\u{A647}\u{A649}",
                    r"\u{A64B}\u{A64D}\u{A64F}\u{A651}\u{A653}\u{A655}\u{A657}\u{A659}\u{A65B}",
                    r"\u{A65D}\u{A65F}\u{A661}\u{A663}\u{A665}\u{A667}\u{A669}\u{A66B}\u{A66D}",
                    r"\u{A681}\u{A683}\u{A685}\u{A687}\u{A689}\u{A68B}\u{A68D}\u{A68F}\u{A691}",
                    r"\u{A693}\u{A695}\u{A697}\u{A699}\u{A69B}\u{A723}\u{A725}\u{A727}\u{A729}",
                    r"\u{A72B}\u{A72D}\u{A72F}\u{A733}\u{A735}\u{A737}\u{A739}\u{A73B}\u{A73D}",
                    r"\u{A73F}\u{A741}\u{A743}\u{A745}\u{A747}\u{A749}\u{A74B}\u{A74D}\u{A74F}",
                    r"\u{A751}\u{A753}\u{A755}\u{A757}\u{A759}\u{A75B}\u{A75D}\u{A75F}\u{A761}",
                    r"\u{A763}\u{A765}\u{A767}\u{A769}\u{A76B}\u{A76D}\u{A76F}\u{A77A}\u{A77C}",
                    r"\u{A77F}\u{A781}\u{A783}\u{A785}\u{A787}\u{A78C}\u{A791}\u{A793}-\u{A794}",
                    r"\u{A797}\u{A799}\u{A79B}\u{A79D}\u{A79F}\u{A7A1}\u{A7A3}\u{A7A5}\u{A7A7}",
                    r"\u{A7A9}\u{A7B5}\u{A7B7}\u{A7B9}\u{A7BB}\u{A7BD}\u{A7BF}\u{A7C1}\u{A7C3}",
                    r"\u{A7C8}\u{A7CA}\u{A7CD}\u{A7CF}\u{A7D1}\u{A7D3}\u{A7D5}\u{A7D7}\u{A7D9}",
                    r"\u{A7DB}\u{A7F6}\u{AB53}\u{AB70}-\u{ABBF}\u{FB00}-\u{FB06}\u{FB13}-\u{FB17}",
                    r"\u{FF41}-\u{FF5A}\u{10428}-\u{1044F}\u{104D8}-\u{104FB}\u{10597}-\u{105A1}",
                    r"\u{105A3}-\u{105B1}\u{105B3}-\u{105B9}\u{105BB}-\u{105BC}\u{10CC0}-\u{10CF2}",
                    r"\u{10D70}-\u{10D85}\u{118C0}-\u{118DF}\u{16E60}-\u{16E7F}\u{16EBB}-\u{16ED3}",
                    r"\u{1E922}-\u{1E943}",
                )),
                "Grapheme_Base" | "Gr_Base" => Some(concat!(
                    r"\u{20}-\u{7E}\u{A0}-\u{AC}\u{AE}-\u{2FF}\u{370}-\u{377}\u{37A}-\u{37F}",
                    r"\u{384}-\u{38A}\u{38C}\u{38E}-\u{3A1}\u{3A3}-\u{482}\u{48A}-\u{52F}",
                    r"\u{531}-\u{556}\u{559}-\u{58A}\u{58D}-\u{58F}\u{5BE}\u{5C0}\u{5C3}\u{5C6}",
                    r"\u{5D0}-\u{5EA}\u{5EF}-\u{5F4}\u{606}-\u{60F}\u{61B}\u{61D}-\u{64A}",
                    r"\u{660}-\u{66F}\u{671}-\u{6D5}\u{6DE}\u{6E5}-\u{6E6}\u{6E9}\u{6EE}-\u{70D}",
                    r"\u{710}\u{712}-\u{72F}\u{74D}-\u{7A5}\u{7B1}\u{7C0}-\u{7EA}\u{7F4}-\u{7FA}",
                    r"\u{7FE}-\u{815}\u{81A}\u{824}\u{828}\u{830}-\u{83E}\u{840}-\u{858}\u{85E}",
                    r"\u{860}-\u{86A}\u{870}-\u{88F}\u{8A0}-\u{8C9}\u{903}-\u{939}\u{93B}",
                    r"\u{93D}-\u{940}\u{949}-\u{94C}\u{94E}-\u{950}\u{958}-\u{961}\u{964}-\u{980}",
                    r"\u{982}-\u{983}\u{985}-\u{98C}\u{98F}-\u{990}\u{993}-\u{9A8}\u{9AA}-\u{9B0}",
                    r"\u{9B2}\u{9B6}-\u{9B9}\u{9BD}\u{9BF}-\u{9C0}\u{9C7}-\u{9C8}\u{9CB}-\u{9CC}",
                    r"\u{9CE}\u{9DC}-\u{9DD}\u{9DF}-\u{9E1}\u{9E6}-\u{9FD}\u{A03}\u{A05}-\u{A0A}",
                    r"\u{A0F}-\u{A10}\u{A13}-\u{A28}\u{A2A}-\u{A30}\u{A32}-\u{A33}\u{A35}-\u{A36}",
                    r"\u{A38}-\u{A39}\u{A3E}-\u{A40}\u{A59}-\u{A5C}\u{A5E}\u{A66}-\u{A6F}",
                    r"\u{A72}-\u{A74}\u{A76}\u{A83}\u{A85}-\u{A8D}\u{A8F}-\u{A91}\u{A93}-\u{AA8}",
                    r"\u{AAA}-\u{AB0}\u{AB2}-\u{AB3}\u{AB5}-\u{AB9}\u{ABD}-\u{AC0}\u{AC9}",
                    r"\u{ACB}-\u{ACC}\u{AD0}\u{AE0}-\u{AE1}\u{AE6}-\u{AF1}\u{AF9}\u{B02}-\u{B03}",
                    r"\u{B05}-\u{B0C}\u{B0F}-\u{B10}\u{B13}-\u{B28}\u{B2A}-\u{B30}\u{B32}-\u{B33}",
                    r"\u{B35}-\u{B39}\u{B3D}\u{B40}\u{B47}-\u{B48}\u{B4B}-\u{B4C}\u{B5C}-\u{B5D}",
                    r"\u{B5F}-\u{B61}\u{B66}-\u{B77}\u{B83}\u{B85}-\u{B8A}\u{B8E}-\u{B90}",
                    r"\u{B92}-\u{B95}\u{B99}-\u{B9A}\u{B9C}\u{B9E}-\u{B9F}\u{BA3}-\u{BA4}",
                    r"\u{BA8}-\u{BAA}\u{BAE}-\u{BB9}\u{BBF}\u{BC1}-\u{BC2}\u{BC6}-\u{BC8}",
                    r"\u{BCA}-\u{BCC}\u{BD0}\u{BE6}-\u{BFA}\u{C01}-\u{C03}\u{C05}-\u{C0C}",
                    r"\u{C0E}-\u{C10}\u{C12}-\u{C28}\u{C2A}-\u{C39}\u{C3D}\u{C41}-\u{C44}",
                    r"\u{C58}-\u{C5A}\u{C5C}-\u{C5D}\u{C60}-\u{C61}\u{C66}-\u{C6F}\u{C77}-\u{C80}",
                    r"\u{C82}-\u{C8C}\u{C8E}-\u{C90}\u{C92}-\u{CA8}\u{CAA}-\u{CB3}\u{CB5}-\u{CB9}",
                    r"\u{CBD}-\u{CBE}\u{CC1}\u{CC3}-\u{CC4}\u{CDC}-\u{CDE}\u{CE0}-\u{CE1}",
                    r"\u{CE6}-\u{CEF}\u{CF1}-\u{CF3}\u{D02}-\u{D0C}\u{D0E}-\u{D10}\u{D12}-\u{D3A}",
                    r"\u{D3D}\u{D3F}-\u{D40}\u{D46}-\u{D48}\u{D4A}-\u{D4C}\u{D4E}-\u{D4F}",
                    r"\u{D54}-\u{D56}\u{D58}-\u{D61}\u{D66}-\u{D7F}\u{D82}-\u{D83}\u{D85}-\u{D96}",
                    r"\u{D9A}-\u{DB1}\u{DB3}-\u{DBB}\u{DBD}\u{DC0}-\u{DC6}\u{DD0}-\u{DD1}",
                    r"\u{DD8}-\u{DDE}\u{DE6}-\u{DEF}\u{DF2}-\u{DF4}\u{E01}-\u{E30}\u{E32}-\u{E33}",
                    r"\u{E3F}-\u{E46}\u{E4F}-\u{E5B}\u{E81}-\u{E82}\u{E84}\u{E86}-\u{E8A}",
                    r"\u{E8C}-\u{EA3}\u{EA5}\u{EA7}-\u{EB0}\u{EB2}-\u{EB3}\u{EBD}\u{EC0}-\u{EC4}",
                    r"\u{EC6}\u{ED0}-\u{ED9}\u{EDC}-\u{EDF}\u{F00}-\u{F17}\u{F1A}-\u{F34}\u{F36}",
                    r"\u{F38}\u{F3A}-\u{F47}\u{F49}-\u{F6C}\u{F7F}\u{F85}\u{F88}-\u{F8C}",
                    r"\u{FBE}-\u{FC5}\u{FC7}-\u{FCC}\u{FCE}-\u{FDA}\u{1000}-\u{102C}\u{1031}",
                    r"\u{1038}\u{103B}-\u{103C}\u{103F}-\u{1057}\u{105A}-\u{105D}\u{1061}-\u{1070}",
                    r"\u{1075}-\u{1081}\u{1083}-\u{1084}\u{1087}-\u{108C}\u{108E}-\u{109C}",
                    r"\u{109E}-\u{10C5}\u{10C7}\u{10CD}\u{10D0}-\u{1248}\u{124A}-\u{124D}",
                    r"\u{1250}-\u{1256}\u{1258}\u{125A}-\u{125D}\u{1260}-\u{1288}\u{128A}-\u{128D}",
                    r"\u{1290}-\u{12B0}\u{12B2}-\u{12B5}\u{12B8}-\u{12BE}\u{12C0}\u{12C2}-\u{12C5}",
                    r"\u{12C8}-\u{12D6}\u{12D8}-\u{1310}\u{1312}-\u{1315}\u{1318}-\u{135A}",
                    r"\u{1360}-\u{137C}\u{1380}-\u{1399}\u{13A0}-\u{13F5}\u{13F8}-\u{13FD}",
                    r"\u{1400}-\u{169C}\u{16A0}-\u{16F8}\u{1700}-\u{1711}\u{171F}-\u{1731}",
                    r"\u{1735}-\u{1736}\u{1740}-\u{1751}\u{1760}-\u{176C}\u{176E}-\u{1770}",
                    r"\u{1780}-\u{17B3}\u{17B6}\u{17BE}-\u{17C5}\u{17C7}-\u{17C8}\u{17D4}-\u{17DC}",
                    r"\u{17E0}-\u{17E9}\u{17F0}-\u{17F9}\u{1800}-\u{180A}\u{1810}-\u{1819}",
                    r"\u{1820}-\u{1878}\u{1880}-\u{1884}\u{1887}-\u{18A8}\u{18AA}\u{18B0}-\u{18F5}",
                    r"\u{1900}-\u{191E}\u{1923}-\u{1926}\u{1929}-\u{192B}\u{1930}-\u{1931}",
                    r"\u{1933}-\u{1938}\u{1940}\u{1944}-\u{196D}\u{1970}-\u{1974}\u{1980}-\u{19AB}",
                    r"\u{19B0}-\u{19C9}\u{19D0}-\u{19DA}\u{19DE}-\u{1A16}\u{1A19}-\u{1A1A}",
                    r"\u{1A1E}-\u{1A55}\u{1A57}\u{1A61}\u{1A63}-\u{1A64}\u{1A6D}-\u{1A72}",
                    r"\u{1A80}-\u{1A89}\u{1A90}-\u{1A99}\u{1AA0}-\u{1AAD}\u{1B04}-\u{1B33}",
                    r"\u{1B3E}-\u{1B41}\u{1B45}-\u{1B4C}\u{1B4E}-\u{1B6A}\u{1B74}-\u{1B7F}",
                    r"\u{1B82}-\u{1BA1}\u{1BA6}-\u{1BA7}\u{1BAE}-\u{1BE5}\u{1BE7}\u{1BEA}-\u{1BEC}",
                    r"\u{1BEE}\u{1BFC}-\u{1C2B}\u{1C34}-\u{1C35}\u{1C3B}-\u{1C49}\u{1C4D}-\u{1C8A}",
                    r"\u{1C90}-\u{1CBA}\u{1CBD}-\u{1CC7}\u{1CD3}\u{1CE1}\u{1CE9}-\u{1CEC}",
                    r"\u{1CEE}-\u{1CF3}\u{1CF5}-\u{1CF7}\u{1CFA}\u{1D00}-\u{1DBF}\u{1E00}-\u{1F15}",
                    r"\u{1F18}-\u{1F1D}\u{1F20}-\u{1F45}\u{1F48}-\u{1F4D}\u{1F50}-\u{1F57}\u{1F59}",
                    r"\u{1F5B}\u{1F5D}\u{1F5F}-\u{1F7D}\u{1F80}-\u{1FB4}\u{1FB6}-\u{1FC4}",
                    r"\u{1FC6}-\u{1FD3}\u{1FD6}-\u{1FDB}\u{1FDD}-\u{1FEF}\u{1FF2}-\u{1FF4}",
                    r"\u{1FF6}-\u{1FFE}\u{2000}-\u{200A}\u{2010}-\u{2027}\u{202F}-\u{205F}",
                    r"\u{2070}-\u{2071}\u{2074}-\u{208E}\u{2090}-\u{209C}\u{20A0}-\u{20C1}",
                    r"\u{2100}-\u{218B}\u{2190}-\u{2429}\u{2440}-\u{244A}\u{2460}-\u{2B73}",
                    r"\u{2B76}-\u{2CEE}\u{2CF2}-\u{2CF3}\u{2CF9}-\u{2D25}\u{2D27}\u{2D2D}",
                    r"\u{2D30}-\u{2D67}\u{2D6F}-\u{2D70}\u{2D80}-\u{2D96}\u{2DA0}-\u{2DA6}",
                    r"\u{2DA8}-\u{2DAE}\u{2DB0}-\u{2DB6}\u{2DB8}-\u{2DBE}\u{2DC0}-\u{2DC6}",
                    r"\u{2DC8}-\u{2DCE}\u{2DD0}-\u{2DD6}\u{2DD8}-\u{2DDE}\u{2E00}-\u{2E5D}",
                    r"\u{2E80}-\u{2E99}\u{2E9B}-\u{2EF3}\u{2F00}-\u{2FD5}\u{2FF0}-\u{3029}",
                    r"\u{3030}-\u{303F}\u{3041}-\u{3096}\u{309B}-\u{30FF}\u{3105}-\u{312F}",
                    r"\u{3131}-\u{318E}\u{3190}-\u{31E5}\u{31EF}-\u{321E}\u{3220}-\u{A48C}",
                    r"\u{A490}-\u{A4C6}\u{A4D0}-\u{A62B}\u{A640}-\u{A66E}\u{A673}\u{A67E}-\u{A69D}",
                    r"\u{A6A0}-\u{A6EF}\u{A6F2}-\u{A6F7}\u{A700}-\u{A7DC}\u{A7F1}-\u{A801}",
                    r"\u{A803}-\u{A805}\u{A807}-\u{A80A}\u{A80C}-\u{A824}\u{A827}-\u{A82B}",
                    r"\u{A830}-\u{A839}\u{A840}-\u{A877}\u{A880}-\u{A8C3}\u{A8CE}-\u{A8D9}",
                    r"\u{A8F2}-\u{A8FE}\u{A900}-\u{A925}\u{A92E}-\u{A946}\u{A952}\u{A95F}-\u{A97C}",
                    r"\u{A983}-\u{A9B2}\u{A9B4}-\u{A9B5}\u{A9BA}-\u{A9BB}\u{A9BE}-\u{A9BF}",
                    r"\u{A9C1}-\u{A9CD}\u{A9CF}-\u{A9D9}\u{A9DE}-\u{A9E4}\u{A9E6}-\u{A9FE}",
                    r"\u{AA00}-\u{AA28}\u{AA2F}-\u{AA30}\u{AA33}-\u{AA34}\u{AA40}-\u{AA42}",
                    r"\u{AA44}-\u{AA4B}\u{AA4D}\u{AA50}-\u{AA59}\u{AA5C}-\u{AA7B}\u{AA7D}-\u{AAAF}",
                    r"\u{AAB1}\u{AAB5}-\u{AAB6}\u{AAB9}-\u{AABD}\u{AAC0}\u{AAC2}\u{AADB}-\u{AAEB}",
                    r"\u{AAEE}-\u{AAF5}\u{AB01}-\u{AB06}\u{AB09}-\u{AB0E}\u{AB11}-\u{AB16}",
                    r"\u{AB20}-\u{AB26}\u{AB28}-\u{AB2E}\u{AB30}-\u{AB6B}\u{AB70}-\u{ABE4}",
                    r"\u{ABE6}-\u{ABE7}\u{ABE9}-\u{ABEC}\u{ABF0}-\u{ABF9}\u{AC00}-\u{D7A3}",
                    r"\u{D7B0}-\u{D7C6}\u{D7CB}-\u{D7FB}\u{F900}-\u{FA6D}\u{FA70}-\u{FAD9}",
                    r"\u{FB00}-\u{FB06}\u{FB13}-\u{FB17}\u{FB1D}\u{FB1F}-\u{FB36}\u{FB38}-\u{FB3C}",
                    r"\u{FB3E}\u{FB40}-\u{FB41}\u{FB43}-\u{FB44}\u{FB46}-\u{FDCF}\u{FDF0}-\u{FDFF}",
                    r"\u{FE10}-\u{FE19}\u{FE30}-\u{FE52}\u{FE54}-\u{FE66}\u{FE68}-\u{FE6B}",
                    r"\u{FE70}-\u{FE74}\u{FE76}-\u{FEFC}\u{FF01}-\u{FF9D}\u{FFA0}-\u{FFBE}",
                    r"\u{FFC2}-\u{FFC7}\u{FFCA}-\u{FFCF}\u{FFD2}-\u{FFD7}\u{FFDA}-\u{FFDC}",
                    r"\u{FFE0}-\u{FFE6}\u{FFE8}-\u{FFEE}\u{FFFC}-\u{FFFD}\u{10000}-\u{1000B}",
                    r"\u{1000D}-\u{10026}\u{10028}-\u{1003A}\u{1003C}-\u{1003D}\u{1003F}-\u{1004D}",
                    r"\u{10050}-\u{1005D}\u{10080}-\u{100FA}\u{10100}-\u{10102}\u{10107}-\u{10133}",
                    r"\u{10137}-\u{1018E}\u{10190}-\u{1019C}\u{101A0}\u{101D0}-\u{101FC}",
                    r"\u{10280}-\u{1029C}\u{102A0}-\u{102D0}\u{102E1}-\u{102FB}\u{10300}-\u{10323}",
                    r"\u{1032D}-\u{1034A}\u{10350}-\u{10375}\u{10380}-\u{1039D}\u{1039F}-\u{103C3}",
                    r"\u{103C8}-\u{103D5}\u{10400}-\u{1049D}\u{104A0}-\u{104A9}\u{104B0}-\u{104D3}",
                    r"\u{104D8}-\u{104FB}\u{10500}-\u{10527}\u{10530}-\u{10563}\u{1056F}-\u{1057A}",
                    r"\u{1057C}-\u{1058A}\u{1058C}-\u{10592}\u{10594}-\u{10595}\u{10597}-\u{105A1}",
                    r"\u{105A3}-\u{105B1}\u{105B3}-\u{105B9}\u{105BB}-\u{105BC}\u{105C0}-\u{105F3}",
                    r"\u{10600}-\u{10736}\u{10740}-\u{10755}\u{10760}-\u{10767}\u{10780}-\u{10785}",
                    r"\u{10787}-\u{107B0}\u{107B2}-\u{107BA}\u{10800}-\u{10805}\u{10808}",
                    r"\u{1080A}-\u{10835}\u{10837}-\u{10838}\u{1083C}\u{1083F}-\u{10855}",
                    r"\u{10857}-\u{1089E}\u{108A7}-\u{108AF}\u{108E0}-\u{108F2}\u{108F4}-\u{108F5}",
                    r"\u{108FB}-\u{1091B}\u{1091F}-\u{10939}\u{1093F}-\u{10959}\u{10980}-\u{109B7}",
                    r"\u{109BC}-\u{109CF}\u{109D2}-\u{10A00}\u{10A10}-\u{10A13}\u{10A15}-\u{10A17}",
                    r"\u{10A19}-\u{10A35}\u{10A40}-\u{10A48}\u{10A50}-\u{10A58}\u{10A60}-\u{10A9F}",
                    r"\u{10AC0}-\u{10AE4}\u{10AEB}-\u{10AF6}\u{10B00}-\u{10B35}\u{10B39}-\u{10B55}",
                    r"\u{10B58}-\u{10B72}\u{10B78}-\u{10B91}\u{10B99}-\u{10B9C}\u{10BA9}-\u{10BAF}",
                    r"\u{10C00}-\u{10C48}\u{10C80}-\u{10CB2}\u{10CC0}-\u{10CF2}\u{10CFA}-\u{10D23}",
                    r"\u{10D30}-\u{10D39}\u{10D40}-\u{10D65}\u{10D6E}-\u{10D85}\u{10D8E}-\u{10D8F}",
                    r"\u{10E60}-\u{10E7E}\u{10E80}-\u{10EA9}\u{10EAD}\u{10EB0}-\u{10EB1}",
                    r"\u{10EC2}-\u{10EC7}\u{10ED0}-\u{10ED8}\u{10F00}-\u{10F27}\u{10F30}-\u{10F45}",
                    r"\u{10F51}-\u{10F59}\u{10F70}-\u{10F81}\u{10F86}-\u{10F89}\u{10FB0}-\u{10FCB}",
                    r"\u{10FE0}-\u{10FF6}\u{11000}\u{11002}-\u{11037}\u{11047}-\u{1104D}",
                    r"\u{11052}-\u{1106F}\u{11071}-\u{11072}\u{11075}\u{11082}-\u{110B2}",
                    r"\u{110B7}-\u{110B8}\u{110BB}-\u{110BC}\u{110BE}-\u{110C1}\u{110D0}-\u{110E8}",
                    r"\u{110F0}-\u{110F9}\u{11103}-\u{11126}\u{1112C}\u{11136}-\u{11147}",
                    r"\u{11150}-\u{11172}\u{11174}-\u{11176}\u{11182}-\u{111B5}\u{111BF}",
                    r"\u{111C1}-\u{111C8}\u{111CD}-\u{111CE}\u{111D0}-\u{111DF}\u{111E1}-\u{111F4}",
                    r"\u{11200}-\u{11211}\u{11213}-\u{1122E}\u{11232}-\u{11233}\u{11238}-\u{1123D}",
                    r"\u{1123F}-\u{11240}\u{11280}-\u{11286}\u{11288}\u{1128A}-\u{1128D}",
                    r"\u{1128F}-\u{1129D}\u{1129F}-\u{112A9}\u{112B0}-\u{112DE}\u{112E0}-\u{112E2}",
                    r"\u{112F0}-\u{112F9}\u{11302}-\u{11303}\u{11305}-\u{1130C}\u{1130F}-\u{11310}",
                    r"\u{11313}-\u{11328}\u{1132A}-\u{11330}\u{11332}-\u{11333}\u{11335}-\u{11339}",
                    r"\u{1133D}\u{1133F}\u{11341}-\u{11344}\u{11347}-\u{11348}\u{1134B}-\u{1134C}",
                    r"\u{11350}\u{1135D}-\u{11363}\u{11380}-\u{11389}\u{1138B}\u{1138E}",
                    r"\u{11390}-\u{113B5}\u{113B7}\u{113B9}-\u{113BA}\u{113CA}\u{113CC}-\u{113CD}",
                    r"\u{113D1}\u{113D3}-\u{113D5}\u{113D7}-\u{113D8}\u{11400}-\u{11437}",
                    r"\u{11440}-\u{11441}\u{11445}\u{11447}-\u{1145B}\u{1145D}\u{1145F}-\u{11461}",
                    r"\u{11480}-\u{114AF}\u{114B1}-\u{114B2}\u{114B9}\u{114BB}-\u{114BC}\u{114BE}",
                    r"\u{114C1}\u{114C4}-\u{114C7}\u{114D0}-\u{114D9}\u{11580}-\u{115AE}",
                    r"\u{115B0}-\u{115B1}\u{115B8}-\u{115BB}\u{115BE}\u{115C1}-\u{115DB}",
                    r"\u{11600}-\u{11632}\u{1163B}-\u{1163C}\u{1163E}\u{11641}-\u{11644}",
                    r"\u{11650}-\u{11659}\u{11660}-\u{1166C}\u{11680}-\u{116AA}\u{116AC}",
                    r"\u{116AE}-\u{116AF}\u{116B8}-\u{116B9}\u{116C0}-\u{116C9}\u{116D0}-\u{116E3}",
                    r"\u{11700}-\u{1171A}\u{1171E}\u{11720}-\u{11721}\u{11726}\u{11730}-\u{11746}",
                    r"\u{11800}-\u{1182E}\u{11838}\u{1183B}\u{118A0}-\u{118F2}\u{118FF}-\u{11906}",
                    r"\u{11909}\u{1190C}-\u{11913}\u{11915}-\u{11916}\u{11918}-\u{1192F}",
                    r"\u{11931}-\u{11935}\u{11937}-\u{11938}\u{1193F}-\u{11942}\u{11944}-\u{11946}",
                    r"\u{11950}-\u{11959}\u{119A0}-\u{119A7}\u{119AA}-\u{119D3}\u{119DC}-\u{119DF}",
                    r"\u{119E1}-\u{119E4}\u{11A00}\u{11A0B}-\u{11A32}\u{11A39}-\u{11A3A}",
                    r"\u{11A3F}-\u{11A46}\u{11A50}\u{11A57}-\u{11A58}\u{11A5C}-\u{11A89}\u{11A97}",
                    r"\u{11A9A}-\u{11AA2}\u{11AB0}-\u{11AF8}\u{11B00}-\u{11B09}\u{11B61}\u{11B65}",
                    r"\u{11B67}\u{11BC0}-\u{11BE1}\u{11BF0}-\u{11BF9}\u{11C00}-\u{11C08}",
                    r"\u{11C0A}-\u{11C2F}\u{11C3E}\u{11C40}-\u{11C45}\u{11C50}-\u{11C6C}",
                    r"\u{11C70}-\u{11C8F}\u{11CA9}\u{11CB1}\u{11CB4}\u{11D00}-\u{11D06}",
                    r"\u{11D08}-\u{11D09}\u{11D0B}-\u{11D30}\u{11D46}\u{11D50}-\u{11D59}",
                    r"\u{11D60}-\u{11D65}\u{11D67}-\u{11D68}\u{11D6A}-\u{11D8E}\u{11D93}-\u{11D94}",
                    r"\u{11D96}\u{11D98}\u{11DA0}-\u{11DA9}\u{11DB0}-\u{11DDB}\u{11DE0}-\u{11DE9}",
                    r"\u{11EE0}-\u{11EF2}\u{11EF5}-\u{11EF8}\u{11F02}-\u{11F10}\u{11F12}-\u{11F35}",
                    r"\u{11F3E}-\u{11F3F}\u{11F43}-\u{11F59}\u{11FB0}\u{11FC0}-\u{11FF1}",
                    r"\u{11FFF}-\u{12399}\u{12400}-\u{1246E}\u{12470}-\u{12474}\u{12480}-\u{12543}",
                    r"\u{12F90}-\u{12FF2}\u{13000}-\u{1342F}\u{13441}-\u{13446}\u{13460}-\u{143FA}",
                    r"\u{14400}-\u{14646}\u{16100}-\u{1611D}\u{1612A}-\u{1612C}\u{16130}-\u{16139}",
                    r"\u{16800}-\u{16A38}\u{16A40}-\u{16A5E}\u{16A60}-\u{16A69}\u{16A6E}-\u{16ABE}",
                    r"\u{16AC0}-\u{16AC9}\u{16AD0}-\u{16AED}\u{16AF5}\u{16B00}-\u{16B2F}",
                    r"\u{16B37}-\u{16B45}\u{16B50}-\u{16B59}\u{16B5B}-\u{16B61}\u{16B63}-\u{16B77}",
                    r"\u{16B7D}-\u{16B8F}\u{16D40}-\u{16D79}\u{16E40}-\u{16E9A}\u{16EA0}-\u{16EB8}",
                    r"\u{16EBB}-\u{16ED3}\u{16F00}-\u{16F4A}\u{16F50}-\u{16F87}\u{16F93}-\u{16F9F}",
                    r"\u{16FE0}-\u{16FE3}\u{16FF2}-\u{16FF6}\u{17000}-\u{18CD5}\u{18CFF}-\u{18D1E}",
                    r"\u{18D80}-\u{18DF2}\u{1AFF0}-\u{1AFF3}\u{1AFF5}-\u{1AFFB}\u{1AFFD}-\u{1AFFE}",
                    r"\u{1B000}-\u{1B122}\u{1B132}\u{1B150}-\u{1B152}\u{1B155}\u{1B164}-\u{1B167}",
                    r"\u{1B170}-\u{1B2FB}\u{1BC00}-\u{1BC6A}\u{1BC70}-\u{1BC7C}\u{1BC80}-\u{1BC88}",
                    r"\u{1BC90}-\u{1BC99}\u{1BC9C}\u{1BC9F}\u{1CC00}-\u{1CCFC}\u{1CD00}-\u{1CEB3}",
                    r"\u{1CEBA}-\u{1CED0}\u{1CEE0}-\u{1CEF0}\u{1CF50}-\u{1CFC3}\u{1D000}-\u{1D0F5}",
                    r"\u{1D100}-\u{1D126}\u{1D129}-\u{1D164}\u{1D16A}-\u{1D16C}\u{1D183}-\u{1D184}",
                    r"\u{1D18C}-\u{1D1A9}\u{1D1AE}-\u{1D1EA}\u{1D200}-\u{1D241}\u{1D245}",
                    r"\u{1D2C0}-\u{1D2D3}\u{1D2E0}-\u{1D2F3}\u{1D300}-\u{1D356}\u{1D360}-\u{1D378}",
                    r"\u{1D400}-\u{1D454}\u{1D456}-\u{1D49C}\u{1D49E}-\u{1D49F}\u{1D4A2}",
                    r"\u{1D4A5}-\u{1D4A6}\u{1D4A9}-\u{1D4AC}\u{1D4AE}-\u{1D4B9}\u{1D4BB}",
                    r"\u{1D4BD}-\u{1D4C3}\u{1D4C5}-\u{1D505}\u{1D507}-\u{1D50A}\u{1D50D}-\u{1D514}",
                    r"\u{1D516}-\u{1D51C}\u{1D51E}-\u{1D539}\u{1D53B}-\u{1D53E}\u{1D540}-\u{1D544}",
                    r"\u{1D546}\u{1D54A}-\u{1D550}\u{1D552}-\u{1D6A5}\u{1D6A8}-\u{1D7CB}",
                    r"\u{1D7CE}-\u{1D9FF}\u{1DA37}-\u{1DA3A}\u{1DA6D}-\u{1DA74}\u{1DA76}-\u{1DA83}",
                    r"\u{1DA85}-\u{1DA8B}\u{1DF00}-\u{1DF1E}\u{1DF25}-\u{1DF2A}\u{1E030}-\u{1E06D}",
                    r"\u{1E100}-\u{1E12C}\u{1E137}-\u{1E13D}\u{1E140}-\u{1E149}\u{1E14E}-\u{1E14F}",
                    r"\u{1E290}-\u{1E2AD}\u{1E2C0}-\u{1E2EB}\u{1E2F0}-\u{1E2F9}\u{1E2FF}",
                    r"\u{1E4D0}-\u{1E4EB}\u{1E4F0}-\u{1E4F9}\u{1E5D0}-\u{1E5ED}\u{1E5F0}-\u{1E5FA}",
                    r"\u{1E5FF}\u{1E6C0}-\u{1E6DE}\u{1E6E0}-\u{1E6E2}\u{1E6E4}-\u{1E6E5}",
                    r"\u{1E6E7}-\u{1E6ED}\u{1E6F0}-\u{1E6F4}\u{1E6FE}-\u{1E6FF}\u{1E7E0}-\u{1E7E6}",
                    r"\u{1E7E8}-\u{1E7EB}\u{1E7ED}-\u{1E7EE}\u{1E7F0}-\u{1E7FE}\u{1E800}-\u{1E8C4}",
                    r"\u{1E8C7}-\u{1E8CF}\u{1E900}-\u{1E943}\u{1E94B}\u{1E950}-\u{1E959}",
                    r"\u{1E95E}-\u{1E95F}\u{1EC71}-\u{1ECB4}\u{1ED01}-\u{1ED3D}\u{1EE00}-\u{1EE03}",
                    r"\u{1EE05}-\u{1EE1F}\u{1EE21}-\u{1EE22}\u{1EE24}\u{1EE27}\u{1EE29}-\u{1EE32}",
                    r"\u{1EE34}-\u{1EE37}\u{1EE39}\u{1EE3B}\u{1EE42}\u{1EE47}\u{1EE49}\u{1EE4B}",
                    r"\u{1EE4D}-\u{1EE4F}\u{1EE51}-\u{1EE52}\u{1EE54}\u{1EE57}\u{1EE59}\u{1EE5B}",
                    r"\u{1EE5D}\u{1EE5F}\u{1EE61}-\u{1EE62}\u{1EE64}\u{1EE67}-\u{1EE6A}",
                    r"\u{1EE6C}-\u{1EE72}\u{1EE74}-\u{1EE77}\u{1EE79}-\u{1EE7C}\u{1EE7E}",
                    r"\u{1EE80}-\u{1EE89}\u{1EE8B}-\u{1EE9B}\u{1EEA1}-\u{1EEA3}\u{1EEA5}-\u{1EEA9}",
                    r"\u{1EEAB}-\u{1EEBB}\u{1EEF0}-\u{1EEF1}\u{1F000}-\u{1F02B}\u{1F030}-\u{1F093}",
                    r"\u{1F0A0}-\u{1F0AE}\u{1F0B1}-\u{1F0BF}\u{1F0C1}-\u{1F0CF}\u{1F0D1}-\u{1F0F5}",
                    r"\u{1F100}-\u{1F1AD}\u{1F1E6}-\u{1F202}\u{1F210}-\u{1F23B}\u{1F240}-\u{1F248}",
                    r"\u{1F250}-\u{1F251}\u{1F260}-\u{1F265}\u{1F300}-\u{1F6D8}\u{1F6DC}-\u{1F6EC}",
                    r"\u{1F6F0}-\u{1F6FC}\u{1F700}-\u{1F7D9}\u{1F7E0}-\u{1F7EB}\u{1F7F0}",
                    r"\u{1F800}-\u{1F80B}\u{1F810}-\u{1F847}\u{1F850}-\u{1F859}\u{1F860}-\u{1F887}",
                    r"\u{1F890}-\u{1F8AD}\u{1F8B0}-\u{1F8BB}\u{1F8C0}-\u{1F8C1}\u{1F8D0}-\u{1F8D8}",
                    r"\u{1F900}-\u{1FA57}\u{1FA60}-\u{1FA6D}\u{1FA70}-\u{1FA7C}\u{1FA80}-\u{1FA8A}",
                    r"\u{1FA8E}-\u{1FAC6}\u{1FAC8}\u{1FACD}-\u{1FADC}\u{1FADF}-\u{1FAEA}",
                    r"\u{1FAEF}-\u{1FAF8}\u{1FB00}-\u{1FB92}\u{1FB94}-\u{1FBFA}\u{20000}-\u{2A6DF}",
                    r"\u{2A700}-\u{2B81D}\u{2B820}-\u{2CEAD}\u{2CEB0}-\u{2EBE0}\u{2EBF0}-\u{2EE5D}",
                    r"\u{2F800}-\u{2FA1D}\u{30000}-\u{3134A}\u{31350}-\u{33479}",
                )),
                "Grapheme_Extend" | "Gr_Ext" => Some(concat!(
                    r"\u{300}-\u{36F}\u{483}-\u{489}\u{591}-\u{5BD}\u{5BF}\u{5C1}-\u{5C2}",
                    r"\u{5C4}-\u{5C5}\u{5C7}\u{610}-\u{61A}\u{64B}-\u{65F}\u{670}\u{6D6}-\u{6DC}",
                    r"\u{6DF}-\u{6E4}\u{6E7}-\u{6E8}\u{6EA}-\u{6ED}\u{711}\u{730}-\u{74A}",
                    r"\u{7A6}-\u{7B0}\u{7EB}-\u{7F3}\u{7FD}\u{816}-\u{819}\u{81B}-\u{823}",
                    r"\u{825}-\u{827}\u{829}-\u{82D}\u{859}-\u{85B}\u{897}-\u{89F}\u{8CA}-\u{8E1}",
                    r"\u{8E3}-\u{902}\u{93A}\u{93C}\u{941}-\u{948}\u{94D}\u{951}-\u{957}",
                    r"\u{962}-\u{963}\u{981}\u{9BC}\u{9BE}\u{9C1}-\u{9C4}\u{9CD}\u{9D7}",
                    r"\u{9E2}-\u{9E3}\u{9FE}\u{A01}-\u{A02}\u{A3C}\u{A41}-\u{A42}\u{A47}-\u{A48}",
                    r"\u{A4B}-\u{A4D}\u{A51}\u{A70}-\u{A71}\u{A75}\u{A81}-\u{A82}\u{ABC}",
                    r"\u{AC1}-\u{AC5}\u{AC7}-\u{AC8}\u{ACD}\u{AE2}-\u{AE3}\u{AFA}-\u{AFF}\u{B01}",
                    r"\u{B3C}\u{B3E}-\u{B3F}\u{B41}-\u{B44}\u{B4D}\u{B55}-\u{B57}\u{B62}-\u{B63}",
                    r"\u{B82}\u{BBE}\u{BC0}\u{BCD}\u{BD7}\u{C00}\u{C04}\u{C3C}\u{C3E}-\u{C40}",
                    r"\u{C46}-\u{C48}\u{C4A}-\u{C4D}\u{C55}-\u{C56}\u{C62}-\u{C63}\u{C81}\u{CBC}",
                    r"\u{CBF}-\u{CC0}\u{CC2}\u{CC6}-\u{CC8}\u{CCA}-\u{CCD}\u{CD5}-\u{CD6}",
                    r"\u{CE2}-\u{CE3}\u{D00}-\u{D01}\u{D3B}-\u{D3C}\u{D3E}\u{D41}-\u{D44}\u{D4D}",
                    r"\u{D57}\u{D62}-\u{D63}\u{D81}\u{DCA}\u{DCF}\u{DD2}-\u{DD4}\u{DD6}\u{DDF}",
                    r"\u{E31}\u{E34}-\u{E3A}\u{E47}-\u{E4E}\u{EB1}\u{EB4}-\u{EBC}\u{EC8}-\u{ECE}",
                    r"\u{F18}-\u{F19}\u{F35}\u{F37}\u{F39}\u{F71}-\u{F7E}\u{F80}-\u{F84}",
                    r"\u{F86}-\u{F87}\u{F8D}-\u{F97}\u{F99}-\u{FBC}\u{FC6}\u{102D}-\u{1030}",
                    r"\u{1032}-\u{1037}\u{1039}-\u{103A}\u{103D}-\u{103E}\u{1058}-\u{1059}",
                    r"\u{105E}-\u{1060}\u{1071}-\u{1074}\u{1082}\u{1085}-\u{1086}\u{108D}\u{109D}",
                    r"\u{135D}-\u{135F}\u{1712}-\u{1715}\u{1732}-\u{1734}\u{1752}-\u{1753}",
                    r"\u{1772}-\u{1773}\u{17B4}-\u{17B5}\u{17B7}-\u{17BD}\u{17C6}\u{17C9}-\u{17D3}",
                    r"\u{17DD}\u{180B}-\u{180D}\u{180F}\u{1885}-\u{1886}\u{18A9}\u{1920}-\u{1922}",
                    r"\u{1927}-\u{1928}\u{1932}\u{1939}-\u{193B}\u{1A17}-\u{1A18}\u{1A1B}\u{1A56}",
                    r"\u{1A58}-\u{1A5E}\u{1A60}\u{1A62}\u{1A65}-\u{1A6C}\u{1A73}-\u{1A7C}\u{1A7F}",
                    r"\u{1AB0}-\u{1ADD}\u{1AE0}-\u{1AEB}\u{1B00}-\u{1B03}\u{1B34}-\u{1B3D}",
                    r"\u{1B42}-\u{1B44}\u{1B6B}-\u{1B73}\u{1B80}-\u{1B81}\u{1BA2}-\u{1BA5}",
                    r"\u{1BA8}-\u{1BAD}\u{1BE6}\u{1BE8}-\u{1BE9}\u{1BED}\u{1BEF}-\u{1BF3}",
                    r"\u{1C2C}-\u{1C33}\u{1C36}-\u{1C37}\u{1CD0}-\u{1CD2}\u{1CD4}-\u{1CE0}",
                    r"\u{1CE2}-\u{1CE8}\u{1CED}\u{1CF4}\u{1CF8}-\u{1CF9}\u{1DC0}-\u{1DFF}\u{200C}",
                    r"\u{20D0}-\u{20F0}\u{2CEF}-\u{2CF1}\u{2D7F}\u{2DE0}-\u{2DFF}\u{302A}-\u{302F}",
                    r"\u{3099}-\u{309A}\u{A66F}-\u{A672}\u{A674}-\u{A67D}\u{A69E}-\u{A69F}",
                    r"\u{A6F0}-\u{A6F1}\u{A802}\u{A806}\u{A80B}\u{A825}-\u{A826}\u{A82C}",
                    r"\u{A8C4}-\u{A8C5}\u{A8E0}-\u{A8F1}\u{A8FF}\u{A926}-\u{A92D}\u{A947}-\u{A951}",
                    r"\u{A953}\u{A980}-\u{A982}\u{A9B3}\u{A9B6}-\u{A9B9}\u{A9BC}-\u{A9BD}\u{A9C0}",
                    r"\u{A9E5}\u{AA29}-\u{AA2E}\u{AA31}-\u{AA32}\u{AA35}-\u{AA36}\u{AA43}\u{AA4C}",
                    r"\u{AA7C}\u{AAB0}\u{AAB2}-\u{AAB4}\u{AAB7}-\u{AAB8}\u{AABE}-\u{AABF}\u{AAC1}",
                    r"\u{AAEC}-\u{AAED}\u{AAF6}\u{ABE5}\u{ABE8}\u{ABED}\u{FB1E}\u{FE00}-\u{FE0F}",
                    r"\u{FE20}-\u{FE2F}\u{FF9E}-\u{FF9F}\u{101FD}\u{102E0}\u{10376}-\u{1037A}",
                    r"\u{10A01}-\u{10A03}\u{10A05}-\u{10A06}\u{10A0C}-\u{10A0F}\u{10A38}-\u{10A3A}",
                    r"\u{10A3F}\u{10AE5}-\u{10AE6}\u{10D24}-\u{10D27}\u{10D69}-\u{10D6D}",
                    r"\u{10EAB}-\u{10EAC}\u{10EFA}-\u{10EFF}\u{10F46}-\u{10F50}\u{10F82}-\u{10F85}",
                    r"\u{11001}\u{11038}-\u{11046}\u{11070}\u{11073}-\u{11074}\u{1107F}-\u{11081}",
                    r"\u{110B3}-\u{110B6}\u{110B9}-\u{110BA}\u{110C2}\u{11100}-\u{11102}",
                    r"\u{11127}-\u{1112B}\u{1112D}-\u{11134}\u{11173}\u{11180}-\u{11181}",
                    r"\u{111B6}-\u{111BE}\u{111C0}\u{111C9}-\u{111CC}\u{111CF}\u{1122F}-\u{11231}",
                    r"\u{11234}-\u{11237}\u{1123E}\u{11241}\u{112DF}\u{112E3}-\u{112EA}",
                    r"\u{11300}-\u{11301}\u{1133B}-\u{1133C}\u{1133E}\u{11340}\u{1134D}\u{11357}",
                    r"\u{11366}-\u{1136C}\u{11370}-\u{11374}\u{113B8}\u{113BB}-\u{113C0}\u{113C2}",
                    r"\u{113C5}\u{113C7}-\u{113C9}\u{113CE}-\u{113D0}\u{113D2}\u{113E1}-\u{113E2}",
                    r"\u{11438}-\u{1143F}\u{11442}-\u{11444}\u{11446}\u{1145E}\u{114B0}",
                    r"\u{114B3}-\u{114B8}\u{114BA}\u{114BD}\u{114BF}-\u{114C0}\u{114C2}-\u{114C3}",
                    r"\u{115AF}\u{115B2}-\u{115B5}\u{115BC}-\u{115BD}\u{115BF}-\u{115C0}",
                    r"\u{115DC}-\u{115DD}\u{11633}-\u{1163A}\u{1163D}\u{1163F}-\u{11640}\u{116AB}",
                    r"\u{116AD}\u{116B0}-\u{116B7}\u{1171D}\u{1171F}\u{11722}-\u{11725}",
                    r"\u{11727}-\u{1172B}\u{1182F}-\u{11837}\u{11839}-\u{1183A}\u{11930}",
                    r"\u{1193B}-\u{1193E}\u{11943}\u{119D4}-\u{119D7}\u{119DA}-\u{119DB}\u{119E0}",
                    r"\u{11A01}-\u{11A0A}\u{11A33}-\u{11A38}\u{11A3B}-\u{11A3E}\u{11A47}",
                    r"\u{11A51}-\u{11A56}\u{11A59}-\u{11A5B}\u{11A8A}-\u{11A96}\u{11A98}-\u{11A99}",
                    r"\u{11B60}\u{11B62}-\u{11B64}\u{11B66}\u{11C30}-\u{11C36}\u{11C38}-\u{11C3D}",
                    r"\u{11C3F}\u{11C92}-\u{11CA7}\u{11CAA}-\u{11CB0}\u{11CB2}-\u{11CB3}",
                    r"\u{11CB5}-\u{11CB6}\u{11D31}-\u{11D36}\u{11D3A}\u{11D3C}-\u{11D3D}",
                    r"\u{11D3F}-\u{11D45}\u{11D47}\u{11D90}-\u{11D91}\u{11D95}\u{11D97}",
                    r"\u{11EF3}-\u{11EF4}\u{11F00}-\u{11F01}\u{11F36}-\u{11F3A}\u{11F40}-\u{11F42}",
                    r"\u{11F5A}\u{13440}\u{13447}-\u{13455}\u{1611E}-\u{16129}\u{1612D}-\u{1612F}",
                    r"\u{16AF0}-\u{16AF4}\u{16B30}-\u{16B36}\u{16F4F}\u{16F8F}-\u{16F92}\u{16FE4}",
                    r"\u{16FF0}-\u{16FF1}\u{1BC9D}-\u{1BC9E}\u{1CF00}-\u{1CF2D}\u{1CF30}-\u{1CF46}",
                    r"\u{1D165}-\u{1D169}\u{1D16D}-\u{1D172}\u{1D17B}-\u{1D182}\u{1D185}-\u{1D18B}",
                    r"\u{1D1AA}-\u{1D1AD}\u{1D242}-\u{1D244}\u{1DA00}-\u{1DA36}\u{1DA3B}-\u{1DA6C}",
                    r"\u{1DA75}\u{1DA84}\u{1DA9B}-\u{1DA9F}\u{1DAA1}-\u{1DAAF}\u{1E000}-\u{1E006}",
                    r"\u{1E008}-\u{1E018}\u{1E01B}-\u{1E021}\u{1E023}-\u{1E024}\u{1E026}-\u{1E02A}",
                    r"\u{1E08F}\u{1E130}-\u{1E136}\u{1E2AE}\u{1E2EC}-\u{1E2EF}\u{1E4EC}-\u{1E4EF}",
                    r"\u{1E5EE}-\u{1E5EF}\u{1E6E3}\u{1E6E6}\u{1E6EE}-\u{1E6EF}\u{1E6F5}",
                    r"\u{1E8D0}-\u{1E8D6}\u{1E944}-\u{1E94A}\u{E0020}-\u{E007F}\u{E0100}-\u{E01EF}",
                )),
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
    let mut prev_was_range = false;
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
                prev_was_range = false;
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
                prev_was_range = false;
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
                    prev_was_range = false;
                    *i += 2;
                } else {
                    if !has_operand || expect_operand || mode.is_some() || prev_was_range {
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
                    prev_was_range = true;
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
                prev_was_range = false;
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
                prev_was_range = false;
            }
        }
    }
    Err(EcmaError::SyntaxError(
        "Invalid RegExp: unterminated character class".into(),
    ))
}

/// Validates ES2025 inline modifier groups `(?ims-ims:...)` outside character classes.
fn validate_inline_modifiers(pattern: &str) -> EcmaResult<()> {
    if !pattern.contains("(?") {
        return Ok(());
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut in_class = false;
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                i = if i + 1 < chars.len() { i + 2 } else { i + 1 };
            }
            '[' if !in_class => {
                in_class = true;
                i += 1;
            }
            ']' if in_class => {
                in_class = false;
                i += 1;
            }
            '(' if !in_class && i + 2 < chars.len() && chars[i + 1] == '?' => match chars[i + 2] {
                ':' | '=' | '!' => {
                    i += 3;
                }
                '<' => {
                    i += 3;
                    if i < chars.len() && (chars[i] == '=' || chars[i] == '!') {
                        i += 1;
                    } else {
                        while i < chars.len() && chars[i] != '>' {
                            i += 1;
                        }
                        if i < chars.len() {
                            i += 1;
                        }
                    }
                }
                _ => {
                    let start = i + 2;
                    let mut j = start;
                    while j < chars.len() && chars[j] != ':' && chars[j] != ')' {
                        j += 1;
                    }
                    if j < chars.len() && chars[j] == ':' {
                        let mut seen_flags = 0u8;
                        let mut has_dash = false;
                        for &ch in &chars[start..j] {
                            if ch == '-' {
                                if has_dash {
                                    return Err(EcmaError::SyntaxError(
                                        "Invalid RegExp: duplicate '-' in modifier group".into(),
                                    ));
                                }
                                has_dash = true;
                                continue;
                            }
                            let bit = match ch {
                                'i' => 1u8,
                                'm' => 2u8,
                                's' => 4u8,
                                _ => {
                                    return Err(EcmaError::SyntaxError(format!(
                                        "Invalid RegExp: invalid modifier flag '{ch}'"
                                    )));
                                }
                            };
                            if (seen_flags & bit) != 0 {
                                return Err(EcmaError::SyntaxError(format!(
                                    "Invalid RegExp: duplicate modifier flag '{ch}'"
                                )));
                            }
                            seen_flags |= bit;
                        }
                        if has_dash && seen_flags == 0 {
                            return Err(EcmaError::SyntaxError(
                                "Invalid RegExp: empty modifier group".into(),
                            ));
                        }
                        i = j + 1;
                    } else {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid group specifier".into(),
                        ));
                    }
                }
            },
            _ => i += 1,
        }
    }
    Ok(())
}

fn is_regexp_id_start(ch: char) -> bool {
    ch.is_alphabetic()
        || matches!(
            ch,
            '_' | '$' | '\u{1885}' | '\u{1886}' | '\u{2118}' | '\u{212E}' | '\u{309B}' | '\u{309C}'
        )
}

fn is_regexp_id_part(ch: char) -> bool {
    is_regexp_id_start(ch)
        || ch.is_alphanumeric()
        || matches!(
            ch,
            '\u{00B7}' | '\u{0387}' | '\u{1369}'
                ..='\u{1371}' | '\u{19DA}' | '\u{200C}' | '\u{200D}'
        )
}

fn validate_group_name(name: &str) -> EcmaResult<()> {
    let chars: Vec<char> = name.chars().collect();
    let mut k = 0;
    let mut first = true;
    while k < chars.len() {
        let ch = if chars[k] == '\\' {
            if chars.get(k + 1) != Some(&'u') {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid RegExp: invalid capture group name '{name}'"
                )));
            }
            if chars.get(k + 2) == Some(&'{') {
                let mut end = k + 3;
                let mut val = 0u32;
                while end < chars.len() && chars[end] != '}' {
                    let Some(d) = chars[end].to_digit(16) else {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid capture group name '{name}'"
                        )));
                    };
                    val = val.saturating_mul(16).saturating_add(d);
                    if val > 0x10_FFFF {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid capture group name '{name}'"
                        )));
                    }
                    end += 1;
                }
                if end == k + 3 || end >= chars.len() {
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: invalid capture group name '{name}'"
                    )));
                }
                let Some(decoded) = char::from_u32(val) else {
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: invalid capture group name '{name}'"
                    )));
                };
                k = end + 1;
                decoded
            } else {
                if k + 5 >= chars.len() {
                    return Err(EcmaError::SyntaxError(format!(
                        "Invalid RegExp: invalid capture group name '{name}'"
                    )));
                }
                let mut val = 0u32;
                for &hex in &chars[k + 2..k + 6] {
                    let Some(d) = hex.to_digit(16) else {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid capture group name '{name}'"
                        )));
                    };
                    val = (val << 4) | d;
                }
                if (0xD800..=0xDBFF).contains(&val)
                    && chars.get(k + 6) == Some(&'\\')
                    && chars.get(k + 7) == Some(&'u')
                    && chars.get(k + 8) != Some(&'{')
                    && k + 11 < chars.len()
                {
                    let mut low = 0u32;
                    for &hex in &chars[k + 8..k + 12] {
                        let Some(d) = hex.to_digit(16) else {
                            return Err(EcmaError::SyntaxError(format!(
                                "Invalid RegExp: invalid capture group name '{name}'"
                            )));
                        };
                        low = (low << 4) | d;
                    }
                    if !(0xDC00..=0xDFFF).contains(&low) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid capture group name '{name}'"
                        )));
                    }
                    let cp = 0x10000 + (((val - 0xD800) << 10) | (low - 0xDC00));
                    let Some(ch) = char::from_u32(cp) else {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid capture group name '{name}'"
                        )));
                    };
                    k += 12;
                    ch
                } else {
                    let Some(ch) = char::from_u32(val) else {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid capture group name '{name}'"
                        )));
                    };
                    k += 6;
                    ch
                }
            }
        } else {
            let c = chars[k];
            k += 1;
            c
        };
        let valid = if first {
            is_regexp_id_start(ch)
        } else {
            is_regexp_id_part(ch)
        };
        if !valid {
            return Err(EcmaError::SyntaxError(format!(
                "Invalid RegExp: invalid capture group name '{name}'"
            )));
        }
        first = false;
    }
    Ok(())
}

/// Validates named capturing group specifiers, duplicate names within the same alternative,
/// and `\k<...>` named backreferences (always in `u`/`v` mode, or when any named group exists).
fn validate_duplicate_named_groups(pattern: &str, has_u_or_v: bool) -> EcmaResult<()> {
    if !pattern.contains("(?<") && !pattern.contains("\\k") {
        return Ok(());
    }
    struct Scope {
        current_alt: std::collections::HashSet<String>,
        group_union: std::collections::HashSet<String>,
    }
    let mut stack = vec![Scope {
        current_alt: std::collections::HashSet::new(),
        group_union: std::collections::HashSet::new(),
    }];
    let mut all_group_names = std::collections::HashSet::new();
    let mut k_refs: Vec<Result<String, &'static str>> = Vec::new();
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut in_class = false;
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                if !in_class && chars.get(i + 1) == Some(&'k') {
                    if chars.get(i + 2) == Some(&'<') {
                        let name_start = i + 3;
                        let mut j = name_start;
                        while j < chars.len() && chars[j] != '>' {
                            j += 1;
                        }
                        if j >= chars.len() {
                            k_refs.push(Err("Invalid RegExp: invalid named backreference syntax"));
                            i += 2;
                        } else if j == name_start {
                            k_refs.push(Err("Invalid RegExp: empty named backreference"));
                            i = j + 1;
                        } else {
                            let name: String = chars[name_start..j].iter().collect();
                            k_refs.push(Ok(name));
                            i = j + 1;
                        }
                    } else {
                        k_refs.push(Err("Invalid RegExp: invalid named backreference syntax"));
                        i += 2;
                    }
                } else {
                    i = if i + 1 < chars.len() { i + 2 } else { i + 1 };
                }
            }
            '[' if !in_class => {
                in_class = true;
                i += 1;
            }
            ']' if in_class => {
                in_class = false;
                i += 1;
            }
            '|' if !in_class => {
                if let Some(top) = stack.last_mut() {
                    top.group_union.extend(top.current_alt.drain());
                }
                i += 1;
            }
            '(' if !in_class => {
                if chars.get(i + 1) == Some(&'?')
                    && chars.get(i + 2) == Some(&'<')
                    && !matches!(chars.get(i + 3), Some('=' | '!'))
                {
                    let name_start = i + 3;
                    let mut j = name_start;
                    while j < chars.len() && chars[j] != '>' {
                        j += 1;
                    }
                    if j >= chars.len() {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: unterminated capture group name".into(),
                        ));
                    }
                    if j == name_start {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: empty capture group name".into(),
                        ));
                    }
                    let name: String = chars[name_start..j].iter().collect();
                    validate_group_name(&name)?;
                    let decoded = decode_reg_exp_group_name(&name);
                    if stack.iter().any(|s| s.current_alt.contains(&decoded)) {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: duplicate capture group name '{name}'"
                        )));
                    }
                    all_group_names.insert(decoded.clone());
                    if let Some(top) = stack.last_mut() {
                        top.current_alt.insert(decoded);
                    }
                    i = j + 1;
                } else {
                    i += 1;
                }
                stack.push(Scope {
                    current_alt: std::collections::HashSet::new(),
                    group_union: std::collections::HashSet::new(),
                });
            }
            ')' if !in_class => {
                if stack.len() > 1
                    && let Some(mut closed) = stack.pop()
                {
                    closed.group_union.extend(closed.current_alt.drain());
                    if let Some(parent) = stack.last_mut() {
                        for name in closed.group_union {
                            if parent.current_alt.contains(&name) {
                                return Err(EcmaError::SyntaxError(format!(
                                    "Invalid RegExp: duplicate capture group name '{name}'"
                                )));
                            }
                            parent.current_alt.insert(name);
                        }
                    }
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    if has_u_or_v || !all_group_names.is_empty() {
        for k_ref in k_refs {
            let name = k_ref.map_err(|msg| EcmaError::SyntaxError(msg.into()))?;
            validate_group_name(&name)?;
            let decoded = decode_reg_exp_group_name(&name);
            if !all_group_names.contains(&decoded) {
                return Err(EcmaError::SyntaxError(format!(
                    "Invalid RegExp: unknown named capture group '{name}'"
                )));
            }
        }
    }
    Ok(())
}

fn validate_consecutive_quantifiers(pattern: &str) -> EcmaResult<()> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut in_class = false;
    let mut at_atom_start = true;
    let mut group_is_lookbehind: Vec<bool> = Vec::new();
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                i += if i + 1 < chars.len() { 2 } else { 1 };
                if !in_class {
                    at_atom_start = false;
                }
            }
            '[' if !in_class => {
                in_class = true;
                i += 1;
            }
            ']' if in_class => {
                in_class = false;
                at_atom_start = false;
                i += 1;
            }
            '|' if !in_class => {
                at_atom_start = true;
                i += 1;
            }
            '(' if !in_class => {
                let mut is_lookbehind = false;
                if chars.get(i + 1) == Some(&'?') {
                    match chars.get(i + 2) {
                        Some(':' | '=' | '!') => {
                            i += 3;
                        }
                        Some('<') => {
                            if matches!(chars.get(i + 3), Some('=' | '!')) {
                                is_lookbehind = true;
                                i += 4;
                            } else {
                                let mut j = i + 3;
                                while j < chars.len() && chars[j] != '>' {
                                    j += 1;
                                }
                                i = if j < chars.len() { j + 1 } else { j };
                            }
                        }
                        _ => {
                            let mut j = i + 2;
                            while j < chars.len() && chars[j] != ':' && chars[j] != ')' {
                                j += 1;
                            }
                            i = if chars.get(j) == Some(&':') {
                                j + 1
                            } else {
                                i + 1
                            };
                        }
                    }
                } else {
                    i += 1;
                }
                group_is_lookbehind.push(is_lookbehind);
                at_atom_start = true;
            }
            ')' if !in_class => {
                if let Some(is_lookbehind) = group_is_lookbehind.pop()
                    && is_lookbehind
                    && is_quantifier_start(&chars, i + 1)
                {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: nothing to repeat".into(),
                    ));
                }
                at_atom_start = false;
                i += 1;
            }
            '*' | '+' | '?' if !in_class => {
                if at_atom_start {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: nothing to repeat".into(),
                    ));
                }
                i += 1;
                if chars.get(i) == Some(&'?') {
                    i += 1;
                }
                if is_quantifier_start(&chars, i) {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: nothing to repeat".into(),
                    ));
                }
                at_atom_start = false;
            }
            '{' if !in_class => {
                if let Some(end) = quantifier_brace_end(&chars, i) {
                    if at_atom_start {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: nothing to repeat".into(),
                        ));
                    }
                    i = end + 1;
                    if chars.get(i) == Some(&'?') {
                        i += 1;
                    }
                    if is_quantifier_start(&chars, i) {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: nothing to repeat".into(),
                        ));
                    }
                } else {
                    i += 1;
                }
                at_atom_start = false;
            }
            _ => {
                if !in_class {
                    at_atom_start = false;
                }
                i += 1;
            }
        }
    }
    Ok(())
}

fn is_quantifier_start(chars: &[char], pos: usize) -> bool {
    let Some(&ch) = chars.get(pos) else {
        return false;
    };
    if matches!(ch, '*' | '+' | '?') {
        return true;
    }
    if ch != '{' {
        return false;
    }
    let mut j = pos + 1;
    let start_digits = j;
    while j < chars.len() && chars[j].is_ascii_digit() {
        j += 1;
    }
    if j == start_digits {
        return false;
    }
    if j < chars.len() && chars[j] == ',' {
        j += 1;
        while j < chars.len() && chars[j].is_ascii_digit() {
            j += 1;
        }
    }
    j < chars.len() && chars[j] == '}'
}

/// Validates Unicode (`u`/`v`) early errors:
/// - No octal/decimal escapes (`\1`..`\9`, `\00`..`\09`) inside character classes
/// - No `\00`..`\09` octal escapes outside character classes
/// - No invalid ASCII identity escapes (Annex B B.1.4 disabled in `u`/`v` mode)
/// - No quantified assertions (`(?=...)`, `(?!...)`, `\A`, `\z`, `\Z`)
fn validate_unicode_restrictions(pattern: &str, unicode_sets: bool) -> EcmaResult<()> {
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    let mut class_depth = 0usize;
    let mut group_is_assertion: Vec<bool> = Vec::new();
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                if i + 1 < chars.len() {
                    let next = chars[i + 1];
                    let in_class = class_depth > 0;
                    if next.is_ascii() {
                        let is_syntax_char = matches!(
                            next,
                            '^' | '$'
                                | '\\'
                                | '.'
                                | '*'
                                | '+'
                                | '?'
                                | '('
                                | ')'
                                | '['
                                | ']'
                                | '{'
                                | '}'
                                | '|'
                                | '/'
                        );
                        let valid_escape = if in_class {
                            is_syntax_char
                                || next == '-'
                                || (unicode_sets
                                    && matches!(
                                        next,
                                        'q' | '&'
                                            | '!'
                                            | '#'
                                            | '%'
                                            | ','
                                            | ':'
                                            | ';'
                                            | '<'
                                            | '='
                                            | '>'
                                            | '@'
                                            | '`'
                                            | '~'
                                    ))
                                || matches!(
                                    next,
                                    'b' | 'f'
                                        | 'n'
                                        | 'r'
                                        | 't'
                                        | 'v'
                                        | 'd'
                                        | 'D'
                                        | 's'
                                        | 'S'
                                        | 'w'
                                        | 'W'
                                        | 'c'
                                        | 'x'
                                        | 'u'
                                        | 'p'
                                        | 'P'
                                        | '0'
                                )
                        } else {
                            is_syntax_char
                                || matches!(
                                    next,
                                    'b' | 'B'
                                        | 'A'
                                        | 'z'
                                        | 'Z'
                                        | 'f'
                                        | 'n'
                                        | 'r'
                                        | 't'
                                        | 'v'
                                        | 'd'
                                        | 'D'
                                        | 's'
                                        | 'S'
                                        | 'w'
                                        | 'W'
                                        | 'c'
                                        | 'x'
                                        | 'u'
                                        | 'p'
                                        | 'P'
                                        | 'k'
                                        | '0'..='9'
                                )
                        };
                        if !valid_escape {
                            return Err(EcmaError::SyntaxError(format!(
                                "Invalid RegExp: invalid escape sequence '\\{next}'"
                            )));
                        }
                    } else {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: invalid escape sequence '\\{next}'"
                        )));
                    }
                    if next == 'c' && !chars.get(i + 2).is_some_and(char::is_ascii_alphabetic) {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid control escape".into(),
                        ));
                    }
                    if next == 'x' && !has_ascii_hex_digits(&chars, i + 2, 2) {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid hexadecimal escape".into(),
                        ));
                    }
                    if next == '0' && chars.get(i + 2).is_some_and(char::is_ascii_digit) {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid octal escape in Unicode mode".into(),
                        ));
                    }
                    if !in_class
                        && matches!(next, 'A' | 'z' | 'Z')
                        && is_quantifier_start(&chars, i + 2)
                    {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: nothing to repeat".into(),
                        ));
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            '[' if class_depth == 0 || unicode_sets => {
                class_depth += 1;
                i += 1;
            }
            ']' if class_depth > 0 => {
                class_depth -= 1;
                i += 1;
            }
            '(' if class_depth == 0 => {
                let is_assertion =
                    i + 2 < chars.len() && chars[i + 1] == '?' && matches!(chars[i + 2], '=' | '!');
                group_is_assertion.push(is_assertion);
                i += 1;
            }
            ')' if class_depth == 0 => {
                if let Some(is_assertion) = group_is_assertion.pop()
                    && is_assertion
                    && is_quantifier_start(&chars, i + 1)
                {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: nothing to repeat".into(),
                    ));
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    Ok(())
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

fn v_normalize_ranges(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        if let Some(last) = out.last_mut()
            && last.1.saturating_add(1) >= lo
        {
            if hi > last.1 {
                last.1 = hi;
            }
            continue;
        }
        out.push((lo, hi));
    }
    out
}

fn v_ranges_intersect(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn v_ranges_diff(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut j = 0usize;
    for &(alo, ahi) in a {
        let mut cur = alo;
        while j < b.len() && b[j].1 < cur {
            j += 1;
        }
        let mut k = j;
        while k < b.len() && b[k].0 <= ahi {
            if b[k].0 > cur {
                out.push((cur, b[k].0 - 1));
            }
            if b[k].1 >= ahi {
                cur = ahi.saturating_add(1);
                break;
            }
            cur = b[k].1 + 1;
            k += 1;
        }
        if cur <= ahi {
            out.push((cur, ahi));
        }
    }
    out
}

fn v_ranges_complement(a: &[(u32, u32)]) -> Vec<(u32, u32)> {
    const ALL_SCALARS: [(u32, u32); 2] = [(0x0000, 0xD7FF), (0xE000, 0x10FFFF)];
    v_ranges_diff(&ALL_SCALARS, a)
}

fn v_simple_case_fold_char(ch: char) -> char {
    match ch {
        '\u{017F}' => 's',
        '\u{212A}' => 'k',
        '\u{2126}' => '\u{03C9}',
        '\u{212B}' => '\u{00E5}',
        '\u{00B5}' => '\u{03BC}',
        '\u{03C2}' => '\u{03C3}',
        '\u{03D0}' => '\u{03B2}',
        '\u{03D1}' => '\u{03B8}',
        '\u{03D5}' => '\u{03C6}',
        '\u{03D6}' => '\u{03C0}',
        '\u{03F0}' => '\u{03BA}',
        '\u{03F1}' => '\u{03C1}',
        '\u{03F5}' => '\u{03B5}',
        '\u{1E9B}' => '\u{1E61}',
        _ if ch.is_ascii_uppercase() => ch.to_ascii_lowercase(),
        _ => {
            let mut it = ch.to_lowercase();
            match (it.next(), it.next()) {
                (Some(c), None) => c,
                _ => ch,
            }
        }
    }
}

fn v_simple_case_fold_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        out.push(v_simple_case_fold_char(ch));
    }
    out
}

fn v_expand_case_fold_ranges(ranges: &[(u32, u32)]) -> Vec<(u32, u32)> {
    const ALL_SCALARS: [(u32, u32); 2] = [(0x0000, 0xD7FF), (0xE000, 0x10FFFF)];
    if ranges.is_empty() || ranges == ALL_SCALARS {
        return ranges.to_vec();
    }
    const MULTI_GROUPS: &[&[u32]] = &[
        &[0x0053, 0x0073, 0x017F], // S, s, ſ
        &[0x004B, 0x006B, 0x212A], // K, k, K
        &[0x03A9, 0x03C9, 0x2126], // Ω, ω, Ω
        &[0x00C5, 0x00E5, 0x212B], // Å, å, Å
        &[0x039C, 0x03BC, 0x00B5], // Μ, μ, µ
        &[0x03A3, 0x03C3, 0x03C2], // Σ, σ, ς
        &[0x0392, 0x03B2, 0x03D0], // Β, β, ϐ
        &[0x0398, 0x03B8, 0x03D1], // Θ, θ, ϑ
        &[0x03A6, 0x03C6, 0x03D5], // Φ, φ, ϕ
        &[0x03A0, 0x03C0, 0x03D6], // Π, π, ϖ
        &[0x039A, 0x03BA, 0x03F0], // Κ, κ, ϰ
        &[0x03A1, 0x03C1, 0x03F1], // Ρ, ρ, ϱ
        &[0x0395, 0x03B5, 0x03F5], // Ε, ε, ϵ
        &[0x1E60, 0x1E61, 0x1E9B], // Ṡ, ṡ, ẛ
    ];
    let mut out = ranges.to_vec();
    for &(lo, hi) in ranges {
        if lo <= 0x005A && hi >= 0x0041 {
            out.push((lo.max(0x0041) + 0x20, hi.min(0x005A) + 0x20));
        }
        if lo <= 0x007A && hi >= 0x0061 {
            out.push((lo.max(0x0061) - 0x20, hi.min(0x007A) - 0x20));
        }
        for group in MULTI_GROUPS {
            if group.iter().any(|&cp| lo <= cp && cp <= hi) {
                for &m in *group {
                    out.push((m, m));
                }
            }
        }
        if hi >= 0x0080 {
            let nlo = lo.max(0x0080);
            let pairs = &*U_CASE_FOLD_PAIRS;
            let start = pairs.partition_point(|&(cp, _)| cp < nlo);
            let end = pairs.partition_point(|&(cp, _)| cp <= hi);
            for &(_, partner_cp) in &pairs[start..end] {
                out.push((partner_cp, partner_cp));
            }
        }
    }
    v_normalize_ranges(out)
}

fn v_js_whitespace_ranges() -> Vec<(u32, u32)> {
    vec![
        (0x0009, 0x000D), // \t \n \v \f \r
        (0x0020, 0x0020),
        (0x00A0, 0x00A0),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x202F, 0x202F),
        (0x205F, 0x205F),
        (0x3000, 0x3000),
        (0xFEFF, 0xFEFF),
    ]
}

fn v_known_property_ranges(expr: &str) -> Option<Vec<(u32, u32)>> {
    match expr {
        "ASCII_Hex_Digit" | "AHex" => Some(vec![(0x30, 0x39), (0x41, 0x46), (0x61, 0x66)]),
        "Hex_Digit" | "Hex" => Some(vec![
            (0x30, 0x39),
            (0x41, 0x46),
            (0x61, 0x66),
            (0xFF10, 0xFF19),
            (0xFF21, 0xFF26),
            (0xFF41, 0xFF46),
        ]),
        "ASCII" => Some(vec![(0x00, 0x7F)]),
        "Any" => Some(vec![(0x00, 0x10FFFF)]),
        "Emoji_Modifier" | "EMod" => Some(vec![(0x1F3FB, 0x1F3FF)]),
        _ => None,
    }
}

fn v_property_of_strings(expr: &str) -> EcmaResult<BTreeSet<String>> {
    if expr == "Emoji_Keycap_Sequence" {
        let mut set = BTreeSet::new();
        for base in ['#', '*', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] {
            let mut s = String::with_capacity(7);
            s.push(base);
            s.push('\u{FE0F}');
            s.push('\u{20E3}');
            set.insert(s);
        }
        return Ok(set);
    }
    Err(EcmaError::SyntaxError(format!(
        "Invalid RegExp: unsupported Unicode property of strings '{expr}'"
    )))
}

fn v_emit_char_in_class(ch: char, out: &mut String) {
    if matches!(ch, '\\' | '-' | '[' | ']' | '^' | '/') {
        out.push('\\');
        out.push(ch);
    } else if ch.is_ascii_graphic() || ch == ' ' {
        out.push(ch);
    } else {
        let _ = write!(out, "\\u{{{:X}}}", ch as u32);
    }
}

fn v_emit_char_outside_class(ch: char, out: &mut String) {
    if matches!(
        ch,
        '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '^' | '$' | '/'
    ) {
        out.push('\\');
        out.push(ch);
    } else if ch.is_ascii_graphic() || ch == ' ' {
        out.push(ch);
    } else {
        let _ = write!(out, "\\u{{{:X}}}", ch as u32);
    }
}

fn v_emit_escaped_string(s: &str, out: &mut String) {
    for ch in s.chars() {
        v_emit_char_outside_class(ch, out);
    }
}

fn v_emit_ranges_body(ranges: &[(u32, u32)], out: &mut String) {
    for &(lo, hi) in ranges {
        if lo > hi {
            continue;
        }
        if lo <= 0xD7FF && hi >= 0xD800 {
            v_emit_ranges_body(&[(lo, 0xD7FF)], out);
            let sur_hi = hi.min(0xDFFF);
            let pua_lo = utf16_unit_to_pua_char(0xD800);
            let pua_hi = utf16_unit_to_pua_char(sur_hi as u16);
            if pua_lo == pua_hi {
                v_emit_char_in_class(pua_lo, out);
            } else {
                v_emit_char_in_class(pua_lo, out);
                out.push('-');
                v_emit_char_in_class(pua_hi, out);
            }
            if hi >= 0xE000 {
                v_emit_ranges_body(&[(0xE000, hi)], out);
            }
            continue;
        }
        let (c_lo, c_hi) = if (0xD800..=0xDFFF).contains(&lo) {
            let sur_hi = hi.min(0xDFFF);
            let pua_lo = utf16_unit_to_pua_char(lo as u16);
            let pua_hi = utf16_unit_to_pua_char(sur_hi as u16);
            if hi >= 0xE000 {
                v_emit_ranges_body(&[(0xE000, hi)], out);
            }
            (pua_lo, pua_hi)
        } else {
            let Some(c_lo) = char::from_u32(lo) else {
                continue;
            };
            let Some(c_hi) = char::from_u32(hi) else {
                continue;
            };
            (c_lo, c_hi)
        };
        if c_lo == c_hi {
            v_emit_char_in_class(c_lo, out);
        } else {
            v_emit_char_in_class(c_lo, out);
            out.push('-');
            v_emit_char_in_class(c_hi, out);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum VCharSetExpr {
    Ranges(Vec<(u32, u32)>),
    Prop { expr: String, negated: bool },
    Union(Vec<VCharSetExpr>),
    Intersect(Box<VCharSetExpr>, Box<VCharSetExpr>),
    Diff(Box<VCharSetExpr>, Box<VCharSetExpr>),
    Not(Box<VCharSetExpr>),
}

impl VCharSetExpr {
    fn empty() -> Self {
        Self::Ranges(Vec::new())
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Ranges(r) if r.is_empty())
    }

    fn is_simple_class_atom(&self) -> bool {
        match self {
            Self::Ranges(_) | Self::Prop { negated: false, .. } => true,
            Self::Prop { expr, .. } => {
                !expr.starts_with("Script_Extensions=") && !expr.starts_with("scx=")
            }
            _ => false,
        }
    }

    fn union(a: Self, b: Self) -> Self {
        if a.is_empty() {
            return b;
        }
        if b.is_empty() {
            return a;
        }
        let mut ranges = Vec::new();
        let mut others: Vec<Self> = Vec::new();
        for side in [a, b] {
            match side {
                Self::Ranges(r) => ranges.extend(r),
                Self::Union(items) => {
                    for item in items {
                        if let Self::Ranges(r) = item {
                            ranges.extend(r);
                        } else if !others.contains(&item) {
                            others.push(item);
                        }
                    }
                }
                other => {
                    if !others.contains(&other) {
                        others.push(other);
                    }
                }
            }
        }
        let merged = v_normalize_ranges(ranges);
        if others.is_empty() {
            return Self::Ranges(merged);
        }
        if !merged.is_empty() {
            others.insert(0, Self::Ranges(merged));
        }
        if others.len() == 1
            && let Some(only) = others.pop()
        {
            return only;
        }
        Self::Union(others)
    }

    fn intersect(a: Self, b: Self) -> Self {
        if a.is_empty() || b.is_empty() {
            return Self::empty();
        }
        if a == b {
            return a;
        }
        match (a, b) {
            (Self::Ranges(ra), Self::Ranges(rb)) => Self::Ranges(v_ranges_intersect(&ra, &rb)),
            (
                Self::Prop {
                    expr: ea,
                    negated: na,
                },
                Self::Prop {
                    expr: eb,
                    negated: nb,
                },
            ) if ea == eb && na != nb => Self::empty(),
            (lhs, rhs) => Self::Intersect(Box::new(lhs), Box::new(rhs)),
        }
    }

    fn diff(a: Self, b: Self) -> Self {
        if a.is_empty() {
            return Self::empty();
        }
        if b.is_empty() {
            return a;
        }
        if a == b {
            return Self::empty();
        }
        match (a, b) {
            (Self::Ranges(ra), Self::Ranges(rb)) => Self::Ranges(v_ranges_diff(&ra, &rb)),
            (
                Self::Prop {
                    expr: ref ea,
                    negated: na,
                },
                Self::Prop {
                    expr: ref eb,
                    negated: nb,
                },
            ) if ea == eb && na != nb => Self::Prop {
                expr: ea.clone(),
                negated: na,
            },
            (lhs, rhs) => Self::Diff(Box::new(lhs), Box::new(rhs)),
        }
    }

    fn negate(a: Self) -> Self {
        match a {
            Self::Ranges(r) => Self::Ranges(v_ranges_complement(&r)),
            Self::Prop { expr, negated } => Self::Prop {
                expr,
                negated: !negated,
            },
            Self::Not(inner) => *inner,
            other => Self::Not(Box::new(other)),
        }
    }

    fn emit_class_item(&self, out: &mut String) {
        match self {
            Self::Ranges(r) => v_emit_ranges_body(r, out),
            Self::Prop { expr, negated } => {
                out.push_str(if *negated { "\\P{" } else { "\\p{" });
                out.push_str(expr);
                out.push('}');
            }
            _ => {}
        }
    }

    fn emit(&self, out: &mut String) {
        match self {
            Self::Ranges(r) if r.is_empty() => {
                out.push_str(r"(?:[^\u{0000}-\u{10FFFF}])");
            }
            Self::Ranges(r) => {
                out.push('[');
                v_emit_ranges_body(r, out);
                out.push(']');
            }
            Self::Prop { expr, negated } => {
                out.push_str(if *negated { "\\P{" } else { "\\p{" });
                out.push_str(expr);
                out.push('}');
            }
            Self::Union(items) => {
                if items.iter().all(Self::is_simple_class_atom) {
                    out.push('[');
                    for item in items {
                        item.emit_class_item(out);
                    }
                    out.push(']');
                } else {
                    out.push_str("(?:");
                    for (idx, item) in items.iter().enumerate() {
                        if idx > 0 {
                            out.push('|');
                        }
                        item.emit(out);
                    }
                    out.push(')');
                }
            }
            Self::Intersect(a, b) => {
                out.push_str("(?:(?=");
                a.emit(out);
                out.push(')');
                b.emit(out);
                out.push(')');
            }
            Self::Diff(a, b) => {
                out.push_str("(?:(?!");
                b.emit(out);
                out.push(')');
                a.emit(out);
                out.push(')');
            }
            Self::Not(inner) => match inner.as_ref() {
                Self::Union(items) if items.iter().all(Self::is_simple_class_atom) => {
                    out.push_str("[^");
                    for item in items {
                        item.emit_class_item(out);
                    }
                    out.push(']');
                }
                _ => {
                    out.push_str("(?:(?!");
                    inner.emit(out);
                    out.push_str(r")[\u{0000}-\u{10FFFF}])");
                }
            },
        }
    }
}

#[derive(Clone, Debug)]
struct VUnicodeClassSet {
    chars: VCharSetExpr,
    strings: BTreeSet<String>,
}

impl VUnicodeClassSet {
    fn empty() -> Self {
        Self {
            chars: VCharSetExpr::empty(),
            strings: BTreeSet::new(),
        }
    }

    fn from_chars(chars: VCharSetExpr) -> Self {
        Self {
            chars,
            strings: BTreeSet::new(),
        }
    }

    fn union(mut a: Self, b: Self) -> Self {
        a.chars = VCharSetExpr::union(a.chars, b.chars);
        a.strings.extend(b.strings);
        a
    }

    fn intersect(a: Self, b: Self) -> Self {
        let strings = a.strings.intersection(&b.strings).cloned().collect();
        Self {
            chars: VCharSetExpr::intersect(a.chars, b.chars),
            strings,
        }
    }

    fn diff(a: Self, b: Self) -> Self {
        let strings = a.strings.difference(&b.strings).cloned().collect();
        Self {
            chars: VCharSetExpr::diff(a.chars, b.chars),
            strings,
        }
    }

    fn negate(self) -> EcmaResult<Self> {
        if !self.strings.is_empty() {
            return Err(EcmaError::SyntaxError(
                "Invalid RegExp: negated character class cannot contain strings".into(),
            ));
        }
        Ok(Self {
            chars: VCharSetExpr::negate(self.chars),
            strings: BTreeSet::new(),
        })
    }

    fn emit(&self, out: &mut String) {
        let has_chars = !self.chars.is_empty();
        let has_strings = !self.strings.is_empty();
        if !has_chars && !has_strings {
            out.push_str(r"(?:[^\u{0000}-\u{10FFFF}])");
            return;
        }
        if !has_strings {
            self.chars.emit(out);
            return;
        }
        let mut non_empty_strings: Vec<&str> = self
            .strings
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        non_empty_strings.sort_by(|a, b| {
            b.chars()
                .count()
                .cmp(&a.chars().count())
                .then_with(|| a.cmp(b))
        });
        let has_empty_string = self.strings.contains("");
        let branch_count =
            non_empty_strings.len() + usize::from(has_chars) + usize::from(has_empty_string);
        if branch_count > 1 {
            out.push_str("(?:");
        }
        let mut first = true;
        for s in non_empty_strings {
            if !first {
                out.push('|');
            }
            first = false;
            v_emit_escaped_string(s, out);
        }
        if has_chars {
            if !first {
                out.push('|');
            }
            first = false;
            self.chars.emit(out);
        }
        if has_empty_string && !first {
            out.push('|');
        }
        if branch_count > 1 {
            out.push(')');
        }
    }
}

fn v_parse_hex_digits(chars: &[char], start: usize, count: usize) -> Option<u32> {
    if start + count > chars.len() {
        return None;
    }
    let mut val = 0u32;
    for &c in &chars[start..start + count] {
        let d = c.to_digit(16)?;
        val = (val << 4) | d;
    }
    Some(val)
}

fn v_parse_escape_code_point(chars: &[char], i: &mut usize) -> EcmaResult<u32> {
    // chars[*i] == '\\'
    *i += 1;
    let Some(&ch) = chars.get(*i) else {
        return Err(EcmaError::SyntaxError(
            "Invalid RegExp: unterminated escape in character class".into(),
        ));
    };
    *i += 1;
    match ch {
        'n' => Ok(0x0A),
        'r' => Ok(0x0D),
        't' => Ok(0x09),
        'f' => Ok(0x0C),
        'v' => Ok(0x0B),
        'b' => Ok(0x08),
        '0' => Ok(0x00),
        'x' => {
            let Some(cp) = v_parse_hex_digits(chars, *i, 2) else {
                return Err(EcmaError::SyntaxError(
                    "Invalid RegExp: invalid \\x escape".into(),
                ));
            };
            *i += 2;
            Ok(cp)
        }
        'u' => {
            if chars.get(*i) == Some(&'{') {
                *i += 1;
                let start = *i;
                while *i < chars.len() && chars[*i] != '}' {
                    *i += 1;
                }
                if *i >= chars.len() || *i == start {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: invalid \\u{...} escape".into(),
                    ));
                }
                let mut cp = 0u32;
                for &hc in &chars[start..*i] {
                    let Some(d) = hc.to_digit(16) else {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: invalid hex digit in \\u{...}".into(),
                        ));
                    };
                    cp = cp
                        .checked_mul(16)
                        .and_then(|v| v.checked_add(d))
                        .ok_or_else(|| {
                            EcmaError::SyntaxError("Invalid RegExp: code point out of range".into())
                        })?;
                    if cp > 0x10FFFF {
                        return Err(EcmaError::SyntaxError(
                            "Invalid RegExp: code point out of range".into(),
                        ));
                    }
                }
                *i += 1; // consume '}'
                Ok(cp)
            } else {
                let Some(mut cp) = v_parse_hex_digits(chars, *i, 4) else {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: invalid \\u escape".into(),
                    ));
                };
                *i += 4;
                if (0xD800..=0xDBFF).contains(&cp)
                    && chars.get(*i) == Some(&'\\')
                    && chars.get(*i + 1) == Some(&'u')
                    && chars.get(*i + 2) != Some(&'{')
                    && let Some(lo) = v_parse_hex_digits(chars, *i + 2, 4)
                    && (0xDC00..=0xDFFF).contains(&lo)
                {
                    *i += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                Ok(cp)
            }
        }
        'c' => {
            let Some(&ctrl) = chars.get(*i) else {
                return Err(EcmaError::SyntaxError(
                    "Invalid RegExp: incomplete \\c escape".into(),
                ));
            };
            if !ctrl.is_ascii_alphabetic() {
                return Err(EcmaError::SyntaxError(
                    "Invalid RegExp: invalid \\c escape".into(),
                ));
            }
            *i += 1;
            Ok((ctrl as u32) % 32)
        }
        other => Ok(other as u32),
    }
}

fn v_parse_escape_char(chars: &[char], i: &mut usize) -> EcmaResult<char> {
    let cp = v_parse_escape_code_point(chars, i)?;
    char::from_u32(cp)
        .ok_or_else(|| EcmaError::SyntaxError("Invalid RegExp: surrogate code point in \\u".into()))
}

fn v_parse_string_disjunction(
    chars: &[char],
    i: &mut usize,
    ignore_case: bool,
) -> EcmaResult<VUnicodeClassSet> {
    // Expects chars[*i..] to start with "\q{"
    *i += 3;
    let mut set = VUnicodeClassSet::empty();
    let mut ranges = Vec::new();
    let mut current = String::new();
    loop {
        let Some(&ch) = chars.get(*i) else {
            return Err(EcmaError::SyntaxError(
                "Invalid RegExp: unterminated \\q{...} escape".into(),
            ));
        };
        match ch {
            '}' | '|' => {
                let mut iter = current.chars();
                if let (Some(only), None) = (iter.next(), iter.next()) {
                    let cp = only as u32;
                    ranges.push((cp, cp));
                } else if ignore_case {
                    let folded = v_simple_case_fold_str(&current);
                    set.strings.insert(folded);
                } else {
                    set.strings.insert(std::mem::take(&mut current));
                }
                current.clear();
                *i += 1;
                if ch == '}' {
                    break;
                }
            }
            '\\' => {
                let esc = v_parse_escape_char(chars, i)?;
                current.push(esc);
            }
            _ => {
                current.push(ch);
                *i += 1;
            }
        }
    }
    let norm = v_normalize_ranges(ranges);
    let final_ranges = if ignore_case {
        v_expand_case_fold_ranges(&norm)
    } else {
        norm
    };
    set.chars = VCharSetExpr::Ranges(final_ranges);
    Ok(set)
}

fn v_parse_class_operand(
    chars: &[char],
    i: &mut usize,
    ignore_case: bool,
) -> EcmaResult<VUnicodeClassSet> {
    let ch = chars[*i];
    if ch == '[' {
        return v_parse_class_set(chars, i, ignore_case);
    }
    if ch == '\\' {
        let Some(&next) = chars.get(*i + 1) else {
            return Err(EcmaError::SyntaxError(
                "Invalid RegExp: unterminated escape in character class".into(),
            ));
        };
        match next {
            'd' => {
                *i += 2;
                return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(vec![(
                    0x30, 0x39,
                )])));
            }
            'D' => {
                *i += 2;
                return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(
                    v_ranges_complement(&[(0x30, 0x39)]),
                )));
            }
            'w' | 'W' => {
                *i += 2;
                let base = [(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)];
                let expanded = if ignore_case {
                    v_expand_case_fold_ranges(&base)
                } else {
                    base.to_vec()
                };
                let final_ranges = if next == 'W' {
                    v_ranges_complement(&expanded)
                } else {
                    expanded
                };
                return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(
                    final_ranges,
                )));
            }
            's' => {
                *i += 2;
                return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(
                    v_js_whitespace_ranges(),
                )));
            }
            'S' => {
                *i += 2;
                return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(
                    v_ranges_complement(&v_js_whitespace_ranges()),
                )));
            }
            'q' if chars.get(*i + 2) == Some(&'{') => {
                return v_parse_string_disjunction(chars, i, ignore_case);
            }
            'p' | 'P' if chars.get(*i + 2) == Some(&'{') => {
                let negated = next == 'P';
                let start = *i + 3;
                let mut j = start;
                while j < chars.len() && chars[j] != '}' {
                    j += 1;
                }
                if j >= chars.len() {
                    return Err(EcmaError::SyntaxError(
                        "Invalid RegExp: unterminated Unicode property escape".into(),
                    ));
                }
                let expr: String = chars[start..j].iter().collect();
                *i = j + 1;
                if is_unicode_property_of_strings(&expr) {
                    if negated {
                        return Err(EcmaError::SyntaxError(format!(
                            "Invalid RegExp: cannot negate Unicode property of strings '{expr}' with \\P"
                        )));
                    }
                    let strings = v_property_of_strings(&expr)?;
                    return Ok(VUnicodeClassSet {
                        chars: VCharSetExpr::empty(),
                        strings,
                    });
                }
                if let Some(ranges) = v_known_property_ranges(&expr) {
                    let expanded = if ignore_case {
                        v_expand_case_fold_ranges(&ranges)
                    } else {
                        ranges
                    };
                    let final_ranges = if negated {
                        v_ranges_complement(&expanded)
                    } else {
                        expanded
                    };
                    return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(
                        final_ranges,
                    )));
                }
                return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Prop {
                    expr,
                    negated,
                }));
            }
            _ => {}
        }
    }
    let lo = if ch == '\\' {
        v_parse_escape_code_point(chars, i)?
    } else {
        *i += 1;
        ch as u32
    };
    if chars.get(*i) == Some(&'-') && chars.get(*i + 1) != Some(&'-') {
        *i += 1;
        let hi = if chars.get(*i) == Some(&'\\') {
            v_parse_escape_code_point(chars, i)?
        } else if let Some(&c2) = chars.get(*i) {
            *i += 1;
            c2 as u32
        } else {
            return Err(EcmaError::SyntaxError(
                "Invalid RegExp: invalid character class range".into(),
            ));
        };
        if lo > hi {
            return Err(EcmaError::SyntaxError(
                "Invalid RegExp: range out of order in character class".into(),
            ));
        }
        let ranges = if ignore_case {
            v_expand_case_fold_ranges(&[(lo, hi)])
        } else {
            vec![(lo, hi)]
        };
        return Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(ranges)));
    }
    let ranges = if ignore_case {
        v_expand_case_fold_ranges(&[(lo, lo)])
    } else {
        vec![(lo, lo)]
    };
    Ok(VUnicodeClassSet::from_chars(VCharSetExpr::Ranges(ranges)))
}

fn v_parse_class_set(
    chars: &[char],
    i: &mut usize,
    ignore_case: bool,
) -> EcmaResult<VUnicodeClassSet> {
    *i += 1; // consume '['
    let negated = if chars.get(*i) == Some(&'^') {
        *i += 1;
        true
    } else {
        false
    };
    let mut acc: Option<VUnicodeClassSet> = None;
    let mut pending_op: Option<char> = None; // '&' or '-'
    while *i < chars.len() {
        let ch = chars[*i];
        if ch == ']' {
            *i += 1;
            let result = acc.unwrap_or_else(VUnicodeClassSet::empty);
            return if negated { result.negate() } else { Ok(result) };
        }
        if ch == '&' && chars.get(*i + 1) == Some(&'&') {
            pending_op = Some('&');
            *i += 2;
            continue;
        }
        if ch == '-' && chars.get(*i + 1) == Some(&'-') {
            pending_op = Some('-');
            *i += 2;
            continue;
        }
        let operand = v_parse_class_operand(chars, i, ignore_case)?;
        acc = Some(match (acc, pending_op.take()) {
            (None, _) => operand,
            (Some(lhs), Some('&')) => VUnicodeClassSet::intersect(lhs, operand),
            (Some(lhs), Some('-')) => VUnicodeClassSet::diff(lhs, operand),
            (Some(lhs), _) => VUnicodeClassSet::union(lhs, operand),
        });
    }
    Err(EcmaError::SyntaxError(
        "Invalid RegExp: unterminated character class".into(),
    ))
}

fn preprocess_unicode_sets_char_classes(
    pattern: &str,
    ignore_case: bool,
) -> EcmaResult<Cow<'_, str>> {
    if !pattern.contains('[') {
        return Ok(Cow::Borrowed(pattern));
    }
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len());
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '\\' => {
                out.push('\\');
                if let Some(&next) = chars.get(i + 1) {
                    out.push(next);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            '[' => {
                let set = v_parse_class_set(&chars, &mut i, ignore_case)?;
                set.emit(&mut out);
            }
            ch => {
                out.push(ch);
                i += 1;
            }
        }
    }
    Ok(Cow::Owned(out))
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
    has_u_or_v: bool,
) -> String {
    let translated = translate_js_pattern(source, has_u_or_v, ignore_case, multiline, dot_all);
    let emit_i = ignore_case && has_u_or_v;
    if !emit_i && !multiline && !dot_all {
        return translated;
    }
    let mut prefix = String::from("(?");
    if emit_i {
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

const TAIL_REGEX_CACHE_LIMIT: usize = 2048;

type TailRegexCacheMap = FxHashMap<(String, bool), Option<Arc<regexr::Regex>>>;

static TAIL_REGEX_CACHE: LazyLock<Mutex<TailRegexCacheMap>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

type PrevCharRegexCacheMap = FxHashMap<(String, bool), Option<Arc<regexr::Regex>>>;

static PREV_CHAR_REGEX_CACHE: LazyLock<Mutex<PrevCharRegexCacheMap>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

const ML_CARET_PATTERN: &str = r"(?:\A|(?<=[\r\n\u{2028}\u{2029}]))";
const ML_CARET_TAIL: &str = r"(?<=[\r\n\u{2028}\u{2029}])";

/// Analyzes left-context assertions in a translated `regexr` pattern.
/// Returns `(has_abs_start, has_multiline_caret, has_other_left_context)`.
fn analyze_left_context(pattern: &str) -> (bool, bool, bool) {
    let mut has_abs_start = false;
    let mut has_ml_caret = false;
    let mut has_other_left = false;
    let bytes = pattern.as_bytes();
    let mut in_class = false;
    let mut i = 0;
    while i < bytes.len() {
        if !in_class && pattern[i..].starts_with(ML_CARET_PATTERN) {
            has_ml_caret = true;
            i += ML_CARET_PATTERN.len();
            continue;
        }
        if !in_class && (pattern[i..].starts_with("(?<=") || pattern[i..].starts_with("(?<!")) {
            has_other_left = true;
            i += 4;
            continue;
        }
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if !in_class {
                if next == b'A' {
                    has_abs_start = true;
                } else if next == b'b' || next == b'B' {
                    has_other_left = true;
                }
            }
            let ch = pattern[i + 1..].chars().next().unwrap_or(next as char);
            i += 1 + ch.len_utf8();
            continue;
        }
        match b {
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'^' if !in_class => has_abs_start = true,
            _ => {}
        }
        let ch = pattern[i..].chars().next().unwrap_or(b as char);
        i += ch.len_utf8();
    }
    (has_abs_start, has_ml_caret, has_other_left)
}

/// Replaces every unescaped `\A` outside character classes with an unsatisfiable atom
/// `[^\u{0000}-\u{10FFFF}]`, and when `replace_ml_caret` is true also replaces every
/// multiline `^` (`ML_CARET_PATTERN` or raw `^`) with `(?<=[\r\n\u{2028}\u{2029}])`.
/// Preserves capture group numbering. Returns `None` if nothing was replaced.
fn replace_start_anchors_for_tail(pattern: &str, replace_ml_caret: bool) -> Option<String> {
    if !pattern.contains(r"\A") && !pattern.contains('^') {
        return None;
    }
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len() + 32);
    let mut in_class = false;
    let mut lb_depth = 0_usize;
    let mut paren_lb_stack: Vec<bool> = Vec::new();
    let mut i = 0;
    let mut replaced = false;
    while i < bytes.len() {
        if !in_class && pattern[i..].starts_with(ML_CARET_PATTERN) {
            if replace_ml_caret && lb_depth == 0 {
                out.push_str(ML_CARET_TAIL);
                replaced = true;
            } else {
                out.push_str(ML_CARET_PATTERN);
            }
            i += ML_CARET_PATTERN.len();
            continue;
        }
        if !in_class && (pattern[i..].starts_with("(?<=") || pattern[i..].starts_with("(?<!")) {
            out.push_str(&pattern[i..i + 4]);
            paren_lb_stack.push(true);
            lb_depth += 1;
            i += 4;
            continue;
        }
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if !in_class && next == b'A' && lb_depth == 0 {
                out.push_str(r"(?!)");
                replaced = true;
                i += 2;
                continue;
            }
            out.push('\\');
            let ch = pattern[i + 1..].chars().next().unwrap_or(next as char);
            out.push(ch);
            i += 1 + ch.len_utf8();
            continue;
        }
        if !in_class && lb_depth == 0 && b == b'^' {
            out.push_str(r"(?!)");
            replaced = true;
            i += 1;
            continue;
        }
        if !in_class && b == b'(' {
            paren_lb_stack.push(false);
        } else if !in_class && b == b')' {
            if paren_lb_stack.pop() == Some(true) {
                lb_depth = lb_depth.saturating_sub(1);
            }
        } else if b == b'[' && !in_class {
            in_class = true;
        } else if b == b']' && in_class {
            in_class = false;
        }
        let ch = pattern[i..].chars().next().unwrap_or(b as char);
        out.push(ch);
        i += ch.len_utf8();
    }
    replaced.then_some(out)
}

fn get_or_compile_tail_regex(pattern: &str, replace_ml_caret: bool) -> Option<Arc<regexr::Regex>> {
    if !pattern.contains(r"\A") && !pattern.contains('^') {
        return None;
    }
    let key = (pattern.to_owned(), replace_ml_caret);
    {
        let map = TAIL_REGEX_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = map.get(&key) {
            return cached.clone();
        }
    }
    let compiled = replace_start_anchors_for_tail(pattern, replace_ml_caret)
        .and_then(|tail_pat| compile_regex_with_limits(&tail_pat).ok())
        .map(Arc::new);
    let mut map = TAIL_REGEX_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= TAIL_REGEX_CACHE_LIMIT {
        map.clear();
    }
    map.insert(key, compiled.clone());
    compiled
}

fn get_or_compile_prev_char_regex(pattern: &str, sticky: bool) -> Option<Arc<regexr::Regex>> {
    let key = (pattern.to_owned(), sticky);
    {
        let map = PREV_CHAR_REGEX_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = map.get(&key) {
            return cached.clone();
        }
    }
    let wrapped = if sticky {
        format!(r"(?<=\A(?s:.))(?:{pattern})")
    } else {
        format!(r"(?<=(?s:.))(?:{pattern})")
    };
    let compiled = compile_regex_with_limits(&wrapped).ok().map(Arc::new);
    let mut map = PREV_CHAR_REGEX_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if map.len() >= TAIL_REGEX_CACHE_LIMIT {
        map.clear();
    }
    map.insert(key, compiled.clone());
    compiled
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
pub(super) enum LeftContextKind {
    /// No left-context assertions (`^`, `\b`, `\B`, lookbehind): `&input[start..]` is exact.
    None,
    /// Uses `^`, `\b`, or `\B` (no lookbehind): 1 UTF-8 char before `start` is exact in O(1).
    PrevChar,
    /// Contains lookbehind `(?<=` or `(?<!`: must match against full `input`.
    Full,
}

pub(super) fn left_context_kind(pattern: &str) -> LeftContextKind {
    let mut has_ui_wb = false;
    let check_str: std::borrow::Cow<'_, str> =
        if pattern.contains(JS_UI_WORD_BOUNDARY) || pattern.contains(JS_UI_NON_WORD_BOUNDARY) {
            has_ui_wb = true;
            std::borrow::Cow::Owned(
                pattern
                    .replace(JS_UI_WORD_BOUNDARY, "")
                    .replace(JS_UI_NON_WORD_BOUNDARY, ""),
            )
        } else {
            std::borrow::Cow::Borrowed(pattern)
        };
    if check_str.contains("(?<=") || check_str.contains("(?<!") {
        return LeftContextKind::Full;
    }
    let pattern = check_str.as_ref();
    let bytes = pattern.as_bytes();
    let mut in_class = false;
    let mut escaped = false;
    for &b in bytes {
        if escaped {
            escaped = false;
            if !in_class {
                if b == b'A' {
                    return LeftContextKind::Full;
                }
                if b == b'b' || b == b'B' {
                    return LeftContextKind::PrevChar;
                }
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
    if has_ui_wb {
        LeftContextKind::PrevChar
    } else {
        LeftContextKind::None
    }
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
pub(super) fn find_from_offset(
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
    let (has_abs_start, has_ml_caret, has_other_left) = analyze_left_context(regex.as_str());
    if !has_other_left {
        let prev_is_lt = has_ml_caret
            && input[..start]
                .chars()
                .next_back()
                .is_some_and(|c| matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}'));
        let replace_ml = has_ml_caret && !prev_is_lt;
        let tail = if has_abs_start || replace_ml {
            get_or_compile_tail_regex(regex.as_str(), replace_ml)
        } else {
            None
        };
        let target = tail.as_deref().unwrap_or(regex);
        return target
            .try_find(&input[start..])
            .map(|opt| opt.map(|m| (start + m.start(), start + m.end())))
            .map_err(|_| ());
    }
    if has_abs_start && let Some(tail) = get_or_compile_tail_regex(regex.as_str(), false) {
        return find_from_offset(&tail, input, start, sticky);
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
            if let Some(prev_re) = get_or_compile_prev_char_regex(regex.as_str(), sticky) {
                return prev_re
                    .try_find(slice)
                    .map(|opt| opt.map(|m| (base + m.start(), base + m.end())))
                    .map_err(|_| ());
            }
            Ok(regex
                .find_iter(slice)
                .take_while(|m| !sticky || m.start() <= rel_start)
                .find(|m| m.start() >= rel_start)
                .map(|m| (base + m.start(), base + m.end())))
        }
        LeftContextKind::Full => {
            for m in regex.find_iter(input) {
                if m.start() >= start {
                    return Ok((!sticky || m.start() == start).then_some((m.start(), m.end())));
                }
                if m.end() > start {
                    let mut pos = start;
                    let limit = if sticky {
                        start.saturating_add(1)
                    } else {
                        m.end()
                    };
                    while pos < limit {
                        let chars_before = input[..pos].chars().count();
                        let anchored =
                            format!(r"(?<=\A(?s:.){{{chars_before}}})(?:{})", regex.as_str());
                        if let Ok(re) = compile_regex_with_limits(&anchored)
                            && let Ok(Some(hit)) = re.try_find(input)
                        {
                            return Ok(Some((hit.start(), hit.end())));
                        }
                        if sticky {
                            return Ok(None);
                        }
                        let Some(ch) = input[pos..].chars().next() else {
                            break;
                        };
                        pos += ch.len_utf8();
                    }
                    if sticky {
                        return Ok(None);
                    }
                }
            }
            Ok(None)
        }
    }
}

/// Captures `regex` in `input` starting at byte offset `start`, returning `(captures, slice_base)`
/// so caller computes absolute offsets as `base + m.start()` / `base + m.end()`.
pub(super) fn captures_from_offset<'t>(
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
    let (has_abs_start, has_ml_caret, has_other_left) = analyze_left_context(regex.as_str());
    if !has_other_left {
        let prev_is_lt = has_ml_caret
            && input[..start]
                .chars()
                .next_back()
                .is_some_and(|c| matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}'));
        let replace_ml = has_ml_caret && !prev_is_lt;
        let tail = if has_abs_start || replace_ml {
            get_or_compile_tail_regex(regex.as_str(), replace_ml)
        } else {
            None
        };
        if let Some(tail_re) = tail {
            // Safety note: `tail_re` is cached for the process lifetime, and `Captures<'t>`
            // borrows only `input: &'t str`.
            let found = tail_re.try_captures(&input[start..]).map_err(|_| ())?;
            return Ok(found.map(|c| (c, start)));
        }
        return regex
            .try_captures(&input[start..])
            .map(|opt| opt.map(|c| (c, start)))
            .map_err(|_| ());
    }
    if has_abs_start && let Some(tail) = get_or_compile_tail_regex(regex.as_str(), false) {
        return captures_from_offset(&tail, input, start, sticky);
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
            if let Some(prev_re) = get_or_compile_prev_char_regex(regex.as_str(), sticky) {
                let found = prev_re.try_captures(slice).map_err(|_| ())?;
                return Ok(found.map(|c| (c, base)));
            }
            Ok(regex
                .captures_iter(slice)
                .take_while(|c| !sticky || c.get(0).is_some_and(|m| m.start() <= rel_start))
                .find(|c| c.get(0).is_some_and(|m| m.start() >= rel_start))
                .map(|c| (c, base)))
        }
        LeftContextKind::Full => {
            for c in regex.captures_iter(input) {
                let Some(m) = c.get(0) else {
                    continue;
                };
                if m.start() >= start {
                    return Ok((!sticky || m.start() == start).then_some((c, 0)));
                }
                if m.end() > start {
                    let mut pos = start;
                    let limit = if sticky {
                        start.saturating_add(1)
                    } else {
                        m.end()
                    };
                    while pos < limit {
                        let chars_before = input[..pos].chars().count();
                        let anchored =
                            format!(r"(?<=\A(?s:.){{{chars_before}}})(?:{})", regex.as_str());
                        if let Ok(re) = compile_regex_with_limits(&anchored)
                            && let Ok(Some(hit)) = re.try_captures(input)
                        {
                            return Ok(Some((hit, 0)));
                        }
                        if sticky {
                            return Ok(None);
                        }
                        let Some(ch) = input[pos..].chars().next() else {
                            break;
                        };
                        pos += ch.len_utf8();
                    }
                    if sticky {
                        return Ok(None);
                    }
                }
            }
            Ok(None)
        }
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
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "RegExp.prototype.test called on non-object".into(),
        ));
    }
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s_val = subject_string(vm, s_raw)?;
    // `RegExpExec` reads `exec`, so only an unmodified regex skips the lookup.
    let Some(h) = crate::builtins::regexp_fast::unmodified(vm, this) else {
        let result = regexp_exec_abstract(vm, this, s_val)?;
        return Ok(JsValue::from_bool(!result.is_null()));
    };
    let mut spans = vm.cur_realm.regexp_fast.take_spans();
    let matched =
        crate::builtins::regexp_fast::builtin_exec(vm, this, h, s_val, &mut spans, false)?;
    vm.cur_realm.regexp_fast.put_spans(spans);
    Ok(JsValue::from_bool(matched))
}

pub(crate) fn regexp_exec(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| vm.heap.regexp(*h).is_some()) else {
        return Err(EcmaError::TypeError("Expected RegExp receiver".into()));
    };
    let s_raw = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s_val = subject_string(vm, s_raw)?;
    exec_to_array(vm, this, h, s_val).map(|(result, _)| result)
}

/// `RegExpBuiltinExec` on a flat subject. Returns the result array or `null`, and whether
/// the match was empty.
fn exec_to_array(
    vm: &mut Vm,
    this: JsValue,
    h: Handle,
    s_val: JsValue,
) -> EcmaResult<(JsValue, bool)> {
    let (unicode, subject_cache) =
        crate::builtins::regexp_fast::cached_subject_for_regexp(vm, h, s_val)?;
    let mut spans = vm.cur_realm.regexp_fast.take_spans();
    if !crate::builtins::regexp_fast::builtin_exec_encoded(
        vm,
        this,
        h,
        s_val,
        &subject_cache,
        &mut spans,
        true,
    )? {
        vm.cur_realm.regexp_fast.put_spans(spans);
        return Ok((JsValue::null(), false));
    }
    let (has_indices, has_named_groups) = match vm.heap.regexp(h) {
        Some(re) => (re.flags.contains('d'), re.info.groups.is_some()),
        None => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    let (start, end) = spans.first().copied().flatten().unwrap_or_default();
    // Fast inline path: ASCII subject, no `d` indices, no named groups, fits inline array.
    if matches!(
        subject_cache,
        crate::builtins::regexp_fast::CachedSubject::Ascii
    ) && !has_indices
        && !has_named_groups
        && spans.len() <= crate::heap::arena_store::INLINE_ARRAY_CAP
    {
        let sh = s_val
            .as_handle()
            .filter(|h| h.kind() == crate::value::HeapKind::String)
            .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
        let total_len = vm.heap.string_as_flat_str(sh).map(str::len);
        let mark = vm.save_roots();
        vm.push_root(s_val);
        let mut bits = [JsValue::undefined().to_bits(); crate::heap::arena_store::INLINE_ARRAY_CAP];
        let span_len = spans.len();
        let build_res = (|| -> EcmaResult<Handle> {
            for (i, span) in spans.iter().enumerate() {
                if let Some((a, b)) = *span {
                    let len = b.saturating_sub(a);
                    let val = if len == 0 {
                        vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle)?
                    } else if total_len == Some(len) && a == 0 {
                        s_val
                    } else if len == 1
                        && let Some(byte) = vm
                            .heap
                            .string_as_flat_str(sh)
                            .and_then(|s| s.as_bytes().get(a).copied())
                    {
                        vm.get_or_alloc_ascii_char(byte)?
                    } else if len <= crate::heap::INLINE_STR_MAX_BYTES
                        && let Some(bytes) = vm
                            .heap
                            .string_as_flat_str(sh)
                            .and_then(|s| s.as_bytes().get(a..b))
                    {
                        let mut buf = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
                        buf[..len].copy_from_slice(bytes);
                        vm.heap
                            .alloc_inline_ascii(&buf[..len])
                            .map(JsValue::from_handle)?
                    } else {
                        vm.heap
                            .alloc_sliced_string(sh, a, b)
                            .map(JsValue::from_handle)?
                    };
                    if val != s_val {
                        vm.push_root(val);
                    }
                    bits[i] = val.to_bits();
                }
            }
            vm.heap.alloc_inline_array_bits(&bits[..span_len])
        })();
        vm.restore_roots(mark);
        vm.cur_realm.regexp_fast.put_spans(spans);
        let arr = build_res?;
        vm.set_regexp_match(
            arr,
            u32::try_from(start).unwrap_or(u32::MAX),
            s_val,
            JsValue::undefined(),
        );
        return Ok((JsValue::from_handle(arr), start == end));
    }
    let info = match vm.heap.regexp(h) {
        Some(re) => Arc::clone(&re.info),
        None => return Err(EcmaError::TypeError("Expected RegExp receiver".into())),
    };
    vm.push_root(s_val);
    let mut items = vm.rooted_vec_with_capacity(spans.len());
    let (index, offsets) = match &subject_cache {
        crate::builtins::regexp_fast::CachedSubject::Ascii => {
            for span in &spans {
                let val = match *span {
                    Some((a, b)) => crate::builtins::string::alloc_substring(vm, s_val, a, b)?,
                    None => JsValue::undefined(),
                };
                items.push(vm, val);
            }
            let offsets = if has_indices {
                spans.clone()
            } else {
                Vec::new()
            };
            (start, offsets)
        }
        crate::builtins::regexp_fast::CachedSubject::NonAscii {
            text,
            encoded,
            pua_surrogates,
            is_utf16_storage,
        } => {
            let sh = s_val
                .as_handle()
                .filter(|h| h.kind() == crate::value::HeapKind::String)
                .ok_or_else(|| EcmaError::TypeError("Expected string receiver".into()))?;
            let use_utf16_slice = *encoded || *is_utf16_storage;
            let total_u16 = if use_utf16_slice {
                vm.heap.string_utf16_len(sh).unwrap_or(0)
            } else {
                0
            };
            let mut offsets = if has_indices {
                Vec::with_capacity(spans.len())
            } else {
                Vec::new()
            };
            let mut index = 0usize;
            for (i, span) in spans.iter().enumerate() {
                match *span {
                    Some((a, b)) => {
                        let gc_runs = vm.heap.gc_runs();
                        if use_utf16_slice || has_indices || i == 0 {
                            let u_start = vm.cur_realm.regexp_fast.byte_to_utf16_cached(
                                sh,
                                gc_runs,
                                text,
                                a,
                                unicode,
                                *encoded,
                                *pua_surrogates,
                            );
                            let u_end = vm.cur_realm.regexp_fast.byte_to_utf16_cached(
                                sh,
                                gc_runs,
                                text,
                                b,
                                unicode,
                                *encoded,
                                *pua_surrogates,
                            );
                            if i == 0 {
                                index = u_start;
                            }
                            if has_indices {
                                offsets.push(Some((u_start, u_end)));
                            }
                            let val = if a >= b {
                                vm.heap.alloc_str("").map(JsValue::from_handle)?
                            } else if use_utf16_slice {
                                let clamped_end = u_end.min(total_u16);
                                let clamped_start = u_start.min(clamped_end);
                                if clamped_start == 0 && clamped_end == total_u16 {
                                    s_val
                                } else {
                                    vm.heap
                                        .alloc_sliced_utf16_string(sh, clamped_start, clamped_end)
                                        .map(JsValue::from_handle)?
                                }
                            } else {
                                crate::builtins::string::alloc_substring(vm, s_val, a, b)?
                            };
                            items.push(vm, val);
                        } else {
                            let val = crate::builtins::string::alloc_substring(vm, s_val, a, b)?;
                            items.push(vm, val);
                        }
                    }
                    None => {
                        if has_indices {
                            offsets.push(None);
                        }
                        items.push(vm, JsValue::undefined());
                    }
                }
            }
            (index, offsets)
        }
    };
    vm.cur_realm.regexp_fast.put_spans(spans);
    let groups = match &info.groups {
        Some(named) => {
            let items_vec = items.as_slice(vm).to_vec();
            crate::builtins::regexp_fast::groups_object(vm, named, &items_vec)?
        }
        None => JsValue::undefined(),
    };
    vm.push_root(groups);
    let arr_items = items.take(vm);
    let arr = vm.heap.alloc_array(arr_items)?;
    if has_indices {
        vm.push_root(JsValue::from_handle(arr));
        define_match_indices(vm, arr, &info, &offsets, index, s_val, groups)?;
    } else {
        vm.set_regexp_match(arr, u32::try_from(index).unwrap_or(u32::MAX), s_val, groups);
    }
    Ok((JsValue::from_handle(arr), start == end))
}

/// Defines `index`, `input`, `groups` and `indices` on a `d`-flag result array.
fn define_match_indices(
    vm: &mut Vm,
    arr: Handle,
    info: &RegExpInfo,
    offsets: &[Option<(usize, usize)>],
    index: usize,
    input: JsValue,
    groups: JsValue,
) -> EcmaResult<()> {
    let data_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, true, true),
    );
    let mut pairs = vm.rooted_vec_with_capacity(offsets.len());
    for offset in offsets {
        let pair_val = match *offset {
            Some((a, b)) => JsValue::from_handle(vm.heap.alloc_array(vec![
                Vm::number_to_value(a as f64),
                Vm::number_to_value(b as f64),
            ])?),
            None => JsValue::undefined(),
        };
        pairs.push(vm, pair_val);
    }
    let pair_groups = match &info.groups {
        Some(named) => {
            let pairs_vec = pairs.as_slice(vm).to_vec();
            crate::builtins::regexp_fast::groups_object(vm, named, &pairs_vec)?
        }
        None => JsValue::undefined(),
    };
    vm.push_root(pair_groups);
    let pairs_items = pairs.take(vm);
    let indices = vm.heap.alloc_array(pairs_items)?;
    let indices_bag = vm.resolve_prop_target(indices)?;
    let arr_bag = vm.resolve_prop_target(arr)?;
    let _ = vm.heap.define_property(
        indices_bag,
        "groups",
        pair_groups,
        data_desc,
        &mut vm.shapes,
    )?;
    for (name, value) in [
        ("index", Vm::number_to_value(index as f64)),
        ("input", input),
        ("groups", groups),
        ("indices", JsValue::from_handle(indices)),
    ] {
        let _ = vm
            .heap
            .define_property(arr_bag, name, value, data_desc, &mut vm.shapes)?;
    }
    Ok(())
}

fn decode_reg_exp_group_name(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_owned();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && bytes.get(i + 1) == Some(&b'u') {
            if bytes.get(i + 2) == Some(&b'{') {
                if let Some(rel) = raw[i + 3..].find('}') {
                    let hex = &raw[i + 3..i + 3 + rel];
                    if let Ok(cp) = u32::from_str_radix(hex, 16)
                        && let Some(ch) = char::from_u32(cp)
                    {
                        out.push(ch);
                        i += rel + 4;
                        continue;
                    }
                }
            } else if i + 6 <= bytes.len()
                && let Some(hex) = raw.get(i + 2..i + 6)
                && let Ok(u1) = u16::from_str_radix(hex, 16)
            {
                if (0xD800..=0xDBFF).contains(&u1)
                    && raw.get(i + 6..i + 8) == Some("\\u")
                    && let Some(hex2) = raw.get(i + 8..i + 12)
                    && let Ok(u2) = u16::from_str_radix(hex2, 16)
                    && (0xDC00..=0xDFFF).contains(&u2)
                {
                    let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                    if let Some(ch) = char::from_u32(cp) {
                        out.push(ch);
                        i += 12;
                        continue;
                    }
                }
                if let Some(ch) = char::from_u32(u1 as u32) {
                    out.push(ch);
                    i += 6;
                    continue;
                }
            }
        }
        let Some(ch) = raw[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_regexr_safe_group_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Rewrites JS named capturing groups and `\k<name>` backreferences for `regexr`:
/// - Non-ASCII / `$` / `\u...`-escaped group names and ES2025 duplicate names in separate
///   alternation branches are mapped to unique safe ASCII names (`__ecmar_gN__`).
/// - Forward, self-referencing, or sibling-alternative `\k<name>` backreferences are replaced
///   with `(?:)`.
/// - `\k<name>` matching multiple visible duplicate groups in prior alternatives is rewritten
///   to `(?:\c1)(?:\c2)...` so unmatched alternatives contribute `""` without
///   short-circuiting a later matched candidate.
fn preprocess_named_groups(pattern: &str) -> Cow<'_, str> {
    if !pattern.contains("(?<") && !pattern.contains("\\k<") {
        return Cow::Borrowed(pattern);
    }
    struct Scope {
        current_alt: std::collections::HashMap<String, Vec<(usize, String)>>,
        group_union: std::collections::HashMap<String, Vec<(usize, String)>>,
    }
    let bytes = pattern.as_bytes();
    let mut seen_names: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut next_synth = 0_usize;
    let mut next_cap_idx = 1_usize;
    let mut stack = vec![Scope {
        current_alt: std::collections::HashMap::new(),
        group_union: std::collections::HashMap::new(),
    }];
    let mut open_groups: Vec<Option<(String, usize, String)>> = Vec::new();
    let mut changed = false;
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut in_class = false;
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if in_class {
            if b == b'\\' && i + 1 < bytes.len() {
                let Some(ch) = pattern[i + 1..].chars().next() else {
                    out.push('\\');
                    i += 1;
                    continue;
                };
                out.push('\\');
                out.push(ch);
                i += 1 + ch.len_utf8();
                continue;
            }
            if b == b']' {
                in_class = false;
            }
            let Some(ch) = pattern[i..].chars().next() else {
                break;
            };
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'\\' {
            if bytes.get(i + 1) == Some(&b'k') && bytes.get(i + 2) == Some(&b'<') {
                let name_start = i + 3;
                if let Some(rel_end) = pattern[name_start..].find('>') {
                    let raw_name = &pattern[name_start..name_start + rel_end];
                    let decoded = decode_reg_exp_group_name(raw_name);
                    let mut candidates: Vec<(usize, &str)> = Vec::new();
                    for scope in &stack {
                        if let Some(entries) = scope.current_alt.get(&decoded) {
                            for (idx, safe) in entries {
                                candidates.push((*idx, safe.as_str()));
                            }
                        }
                    }
                    if candidates.is_empty() {
                        // Forward, self-referencing, or sibling-branch \k<name> matches empty string.
                        out.push_str("(?:)");
                        changed = true;
                    } else if candidates.len() == 1 {
                        let (_, safe) = candidates[0];
                        if safe == raw_name {
                            out.push_str(&pattern[i..name_start + rel_end + 1]);
                        } else {
                            out.push_str("\\k<");
                            out.push_str(safe);
                            out.push('>');
                            changed = true;
                        }
                    } else {
                        out.push_str("(?:");
                        for (k, (idx, _)) in candidates.iter().enumerate() {
                            if k > 0 {
                                out.push('|');
                            }
                            out.push('\\');
                            out.push_str(&idx.to_string());
                        }
                        out.push(')');
                        changed = true;
                    }
                    i = name_start + rel_end + 1;
                    continue;
                }
            }
            if i + 1 < bytes.len() {
                let Some(ch) = pattern[i + 1..].chars().next() else {
                    out.push('\\');
                    i += 1;
                    continue;
                };
                out.push('\\');
                out.push(ch);
                i += 1 + ch.len_utf8();
                continue;
            }
            out.push('\\');
            i += 1;
            continue;
        }
        if b == b'[' {
            in_class = true;
            out.push('[');
            i += 1;
            continue;
        }
        if b == b'|' {
            if let Some(top) = stack.last_mut() {
                for (name, entries) in top.current_alt.drain() {
                    top.group_union.entry(name).or_default().extend(entries);
                }
            }
            out.push('|');
            i += 1;
            continue;
        }
        if b == b'(' {
            if bytes.get(i + 1) == Some(&b'?')
                && bytes.get(i + 2) == Some(&b'<')
                && !matches!(bytes.get(i + 3), Some(b'=') | Some(b'!'))
            {
                let name_start = i + 3;
                if let Some(rel_end) = pattern[name_start..].find('>') {
                    let raw_name = &pattern[name_start..name_start + rel_end];
                    let decoded = decode_reg_exp_group_name(raw_name);
                    let cap_idx = next_cap_idx;
                    next_cap_idx += 1;
                    let safe_name = if !seen_names.contains(&decoded)
                        && is_regexr_safe_group_name(&decoded)
                        && raw_name == decoded
                    {
                        decoded.clone()
                    } else {
                        let synth = format!("__ecmar_g{next_synth}__");
                        next_synth += 1;
                        changed = true;
                        synth
                    };
                    seen_names.insert(decoded.clone());
                    out.push_str("(?<");
                    out.push_str(&safe_name);
                    out.push('>');
                    open_groups.push(Some((decoded, cap_idx, safe_name)));
                    stack.push(Scope {
                        current_alt: std::collections::HashMap::new(),
                        group_union: std::collections::HashMap::new(),
                    });
                    i = name_start + rel_end + 1;
                    continue;
                }
            } else if bytes.get(i + 1) != Some(&b'?') {
                next_cap_idx += 1;
            }
            open_groups.push(None);
            stack.push(Scope {
                current_alt: std::collections::HashMap::new(),
                group_union: std::collections::HashMap::new(),
            });
            out.push('(');
            i += 1;
            continue;
        }
        if b == b')' {
            if stack.len() > 1
                && let Some(mut closed) = stack.pop()
            {
                for (name, entries) in closed.current_alt.drain() {
                    closed.group_union.entry(name).or_default().extend(entries);
                }
                if let Some(parent) = stack.last_mut() {
                    for (name, entries) in closed.group_union {
                        parent.current_alt.entry(name).or_default().extend(entries);
                    }
                    if let Some(Some((name, cap_idx, safe_name))) = open_groups.pop() {
                        parent
                            .current_alt
                            .entry(name)
                            .or_default()
                            .push((cap_idx, safe_name));
                    }
                }
            } else {
                let _ = open_groups.pop();
            }
            out.push(')');
            i += 1;
            continue;
        }
        let Some(ch) = pattern[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(pattern)
    }
}

fn collect_named_group_indices(pattern: &str) -> Vec<(String, usize)> {
    let bytes = pattern.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut in_class = false;
    let mut cap_idx = 0_usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            if let Some(ch) = pattern[i + 1..].chars().next() {
                i += 1 + ch.len_utf8();
            } else {
                i = bytes.len();
            }
            continue;
        }
        if b == b'[' {
            in_class = true;
            i += 1;
            continue;
        }
        if b == b']' {
            in_class = false;
            i += 1;
            continue;
        }
        if !in_class && b == b'(' {
            if bytes.get(i + 1) == Some(&b'?') {
                if bytes.get(i + 2) == Some(&b'<')
                    && !matches!(bytes.get(i + 3), Some(b'=') | Some(b'!'))
                {
                    let name_start = i + 3;
                    if let Some(rel_end) = pattern[name_start..].find('>') {
                        cap_idx += 1;
                        let name = &pattern[name_start..name_start + rel_end];
                        out.push((decode_reg_exp_group_name(name), cap_idx));
                        i = name_start + rel_end + 1;
                        continue;
                    }
                }
                i += 2;
                continue;
            }
            cap_idx += 1;
        }
        i += 1;
    }
    out
}

fn set_last_index(vm: &mut Vm, handle: Handle, next: usize) {
    if let Some(re) = vm.heap.regexp_mut(handle) {
        re.last_index = next;
    }
}

fn ensure_regexp_match_materialized(vm: &mut Vm) {
    let (input_h, re, start) = match vm.cur_realm.last_regexp_match.as_mut() {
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
    if start > input.len() {
        return;
    }
    if let Ok(Some((caps, base))) = captures_from_offset(&re, input, start, false)
        && let Some(m0) = caps.get(0)
    {
        let (groups, last_paren) = capture_groups(&caps, base);
        let abs_start = base + m0.start();
        let abs_end = base + m0.end();
        if let Some(m) = vm.cur_realm.last_regexp_match.as_mut() {
            m.start = abs_start;
            m.end = abs_end;
            m.groups = groups;
            m.last_paren = last_paren;
        }
    }
}

fn require_regexp_ctor_this(vm: &Vm, this: JsValue, prop: &str) -> EcmaResult<()> {
    let ctor = vm
        .cur_realm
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

fn alloc_static_slice(
    vm: &mut Vm,
    input_h: Handle,
    start: Option<usize>,
    end: Option<usize>,
    utf16_offsets: bool,
) -> EcmaResult<JsValue> {
    if utf16_offsets || vm.heap.string_is_utf16(input_h) {
        let units = vm.heap.collect_utf16_units(input_h);
        let a = start.unwrap_or(0).min(units.len());
        let b = end.unwrap_or(units.len()).min(units.len());
        return if a <= b {
            vm.heap
                .alloc_utf16_string(&units[a..b])
                .map(JsValue::from_handle)
        } else {
            vm.heap.alloc_string("")
        };
    }
    let s = vm
        .heap
        .as_str(JsValue::from_handle(input_h))
        .and_then(|input| match (start, end) {
            (Some(a), Some(b)) => input.get(a..b).map(str::to_owned),
            (None, Some(b)) => input.get(..b).map(str::to_owned),
            (Some(a), None) => input.get(a..).map(str::to_owned),
            (None, None) => Some(input.into_owned()),
        })
        .unwrap_or_default();
    vm.heap.alloc_string(s)
}

fn regexp_static_last_match(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "lastMatch")?;
    ensure_regexp_match_materialized(vm);
    let Some((input_h, start, end, utf16)) = vm
        .cur_realm
        .last_regexp_match
        .as_ref()
        .map(|m| (m.input, m.start, m.end, m.utf16_offsets))
    else {
        return vm.heap.alloc_string("");
    };
    alloc_static_slice(vm, input_h, Some(start), Some(end), utf16)
}

fn regexp_static_left_context(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "leftContext")?;
    ensure_regexp_match_materialized(vm);
    let Some((input_h, start, utf16)) = vm
        .cur_realm
        .last_regexp_match
        .as_ref()
        .map(|m| (m.input, m.start, m.utf16_offsets))
    else {
        return vm.heap.alloc_string("");
    };
    alloc_static_slice(vm, input_h, None, Some(start), utf16)
}

fn regexp_static_right_context(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "rightContext")?;
    ensure_regexp_match_materialized(vm);
    let Some((input_h, end, utf16)) = vm
        .cur_realm
        .last_regexp_match
        .as_ref()
        .map(|m| (m.input, m.end, m.utf16_offsets))
    else {
        return vm.heap.alloc_string("");
    };
    alloc_static_slice(vm, input_h, Some(end), None, utf16)
}

fn regexp_static_input(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "input")?;
    if let Some(m) = &vm.cur_realm.last_regexp_match {
        return Ok(JsValue::from_handle(m.input));
    }
    vm.heap.alloc_string("")
}

fn regexp_static_set_input(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ctor = vm
        .cur_realm
        .globals
        .get("RegExp")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    if !same_value_js(vm, this, ctor) {
        return Err(EcmaError::TypeError(
            "set RegExp.input called on incompatible receiver".into(),
        ));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let s = to_string_checked(vm, val)?;
    let input_val = vm.heap.alloc_string(&s)?;
    let Some(input_h) = input_val.as_handle() else {
        return Ok(JsValue::undefined());
    };
    if let Some(m) = vm.cur_realm.last_regexp_match.as_mut() {
        m.input = input_h;
    } else {
        vm.cur_realm.last_regexp_match = Some(crate::vm::LastRegExpMatch {
            input: input_h,
            start: 0,
            end: 0,
            groups: [None; 10],
            last_paren: None,
            pending_regex: None,
            utf16_offsets: false,
        });
    }
    Ok(JsValue::undefined())
}

fn regexp_static_last_paren(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_regexp_ctor_this(vm, this, "lastParen")?;
    ensure_regexp_match_materialized(vm);
    let Some((input_h, a, b, utf16)) = vm
        .cur_realm
        .last_regexp_match
        .as_ref()
        .and_then(|m| m.last_paren.map(|(a, b)| (m.input, a, b, m.utf16_offsets)))
    else {
        return vm.heap.alloc_string("");
    };
    alloc_static_slice(vm, input_h, Some(a), Some(b), utf16)
}

fn regexp_static_group<const N: usize>(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let ctor = vm
        .cur_realm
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
    let Some((input_h, a, b, utf16)) = vm.cur_realm.last_regexp_match.as_ref().and_then(|m| {
        m.groups
            .get(N - 1)
            .copied()
            .flatten()
            .map(|(a, b)| (m.input, a, b, m.utf16_offsets))
    }) else {
        return vm.heap.alloc_string("");
    };
    alloc_static_slice(vm, input_h, Some(a), Some(b), utf16)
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
                // Scripts of one realm share lexical scope, so the names must be new.
                const re2 = /(\w+)-(\d+)/;
                const s = "baz-789";
                re2.test(s) === true &&
                    re2.exec(s)[1] === "baz" &&
                    s.replace(re2, "$1:$2") === "baz:789";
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
            realm.vm().regexp_match_handles.len() < 3500,
            "expected dead re.exec() match slots to be collected during minor GC, got {}",
            realm.vm().regexp_match_handles.len()
        );
        realm.vm_mut().collect_garbage();
        assert_eq!(
            realm.vm().regexp_match_handles.len(),
            1,
            "only the rooted match slot should remain after GC"
        );
        assert!(
            realm.vm().array_props.is_empty(),
            "lazy re.exec() match arrays should not populate array_props"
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
            realm.vm().get_regexp_match(m_handle),
            Some(crate::vm::RegExpMatchMeta { index: 0, .. })
        ));
        let _ = realm.eval(
            "for (let i = 0; i < 6000; i++) { globalThis.__churn = { a: i, b: 'x' + i }; }",
        )?;
        realm.vm_mut().collect_garbage();
        assert!(matches!(
            realm.vm().get_regexp_match(m_handle),
            Some(crate::vm::RegExpMatchMeta { index: 0, .. })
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

    #[test]
    fn regexp_annex_b_lone_braces_brackets_and_dash() -> Result<(), Box<dyn std::error::Error>> {
        let mut realm = crate::Realm::new()?;
        let res = realm.eval(
            r#"
                /]/ .test("]")
                    && /\[[^\]]*]/.test("[abc]")
                    && /}/.test("}")
                    && /{foo}/.test("{foo}")
                    && /\${([^}]+)}/.exec("${bar}")[1] === "bar"
                    && /\{([^}]+)}/.exec("{baz}")[1] === "baz"
                    // A brace quantifier with no atom is "Nothing to repeat", even in Annex B.
                    && ["{1}", "(?:{2})", "a|{1}"].every((source) => {
                        try { new RegExp(source); return false; }
                        catch (e) { return e instanceof SyntaxError; }
                    })
                    && /a{1,2}/.exec("aaa")[0] === "aa"
                    && /a{1,2}?/.exec("aaa")[0] === "a"
                    && (() => {
                        try { new RegExp("a{1,2}{3}"); return false; }
                        catch (e) { return e instanceof SyntaxError; }
                    })()
                    && /[a-\d]/.test("-")
                    && /[a-\d]/.test("a")
                    && /[a-\d]/.test("5")
                    && (() => {
                        try { new RegExp("}", "u"); return false; }
                        catch (e) { return e instanceof SyntaxError; }
                    })()
                    && (() => {
                        try { new RegExp("]", "u"); return false; }
                        catch (e) { return e instanceof SyntaxError; }
                    })();
            "#,
        )?;
        assert_eq!(realm.format_value(res), "true");
        Ok(())
    }

    #[test]
    fn regexp_class_hyphen_after_range() -> crate::EcmaResult<()> {
        let mut realm = Realm::new()?;
        let res = realm.eval(
            r#"
                const re1 = /^[a-zA-Z0-9-._]+$/;
                const re2 = /^[a-z0-9-_]+$/;
                const re3 = /^[\x20--]+$/;
                re1.test("maps-v1.0_ok")
                    && !re1.test("bad space")
                    && re2.test("abc-123_z")
                    && re3.test(" !-")
                    && !re3.test("a")
            "#,
        )?;
        assert_eq!(realm.format_value(res), "true");
        Ok(())
    }
}
