//! ECMA-402 `Intl` namespace object and internationalization built-ins.
//!
//! Provides:
//! - [`Intl.Locale`](locale) — BCP 47 locale tag parsing, extension fields, `maximize`, `minimize`
//! - [`Intl.NumberFormat`](formatters) — locale-aware decimal/currency/percent/unit formatting
//! - [`Intl.DateTimeFormat`](formatters) — date/time formatting with UTC & fixed-offset zones
//! - [`Intl.Collator`](formatters) — sensitivity, numeric, punctuation, and caseFirst collation
//! - [`Intl.PluralRules`](formatters) — cardinal & ordinal plural categories
//! - [`Intl.RelativeTimeFormat`](formatters) — relative time strings (`always` / `auto`)
//! - [`Intl.Segmenter`](segmenter) — grapheme, word, and sentence segmentation
//! - [`Intl.ListFormat`](segmenter) — conjunction, disjunction, and unit list formatting
//! - [`Intl.DisplayNames`](segmenter) — language, region, script, and currency display names
//! - [`Intl.DurationFormat`](segmenter) — human-readable and digital duration formatting
//! - `Intl.getCanonicalLocales(locales)` and `Intl.supportedValuesOf(key)`

mod formatters;
pub(crate) use formatters::{
    compare_default_strings, compare_locale, format_bigint_locale, format_date_locale,
    format_number_locale,
};
mod locale;
mod segmenter;

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

pub(crate) use locale::{ParsedLocale, canonicalize_tag, parse_bcp47};

/// Installs the global `Intl` namespace object and all ECMA-402 constructors.
pub(crate) fn install_intl(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let intl = vm.heap.alloc_object(Some(object_proto))?;
    set_to_string_tag(vm, intl, "Intl")?;

    let gcl = vm.alloc_builtin(intl_get_canonical_locales)?;
    set_fn_meta(vm, gcl, "getCanonicalLocales", 1)?;
    let sv = vm.alloc_builtin(intl_supported_values_of)?;
    set_fn_meta(vm, sv, "supportedValuesOf", 1)?;
    let fn_desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(intl, "getCanonicalLocales", gcl, fn_desc, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(intl, "supportedValuesOf", sv, fn_desc, &mut vm.shapes)?;

    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() {
        let desc = vm.heap.alloc_string("IntlLegacyConstructedSymbol")?;
        if let Ok(sym_val) = vm.call_value(sym_ctor, JsValue::undefined(), &[desc])
            && sym_val
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            vm.heap
                .set_host_data(intl, Box::new(IntlFallbackSymbol(sym_val)))?;
        }
    }

    locale::install(vm, intl, object_proto)?;
    formatters::install(vm, intl, object_proto)?;
    segmenter::install(vm, intl, object_proto)?;

    vm.cur_realm
        .globals
        .insert("Intl".into(), JsValue::from_handle(intl));
    Ok(())
}

struct IntlFallbackSymbol(JsValue);

impl crate::property::HostData for IntlFallbackSymbol {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(self.0);
    }
}

/// Returns `%Intl%.[[FallbackSymbol]]` (`IntlLegacyConstructedSymbol`).
pub(crate) fn fallback_symbol(vm: &Vm) -> Option<JsValue> {
    let intl_h = vm.cur_realm.globals.get("Intl").copied()?.as_handle()?;
    Some(vm.heap.host_data::<IntlFallbackSymbol>(intl_h)?.0)
}

/// Ensures `%Intl%.[[FallbackSymbol]]` is initialized lazily (since `install_intl`
/// runs before `Symbol` is registered in `vm.globals`) and returns its property key.
pub(crate) fn fallback_symbol_key(vm: &mut Vm) -> Option<String> {
    let sym_val = if let Some(existing) = fallback_symbol(vm) {
        existing
    } else {
        let intl_h = vm.cur_realm.globals.get("Intl").copied()?.as_handle()?;
        let sym_ctor = vm.cur_realm.globals.get("Symbol").copied()?;
        let desc = vm.heap.alloc_string("IntlLegacyConstructedSymbol").ok()?;
        let sym_val = vm
            .call_value(sym_ctor, JsValue::undefined(), &[desc])
            .ok()?;
        if !sym_val
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            return None;
        }
        vm.heap
            .set_host_data(intl_h, Box::new(IntlFallbackSymbol(sym_val)))
            .ok()?;
        sym_val
    };
    Some(vm.to_property_key(sym_val).into_owned())
}

/// Defines `[Symbol.toStringTag]` on `target` with `{ writable: false, enumerable: false, configurable: true }`.
pub(crate) fn set_to_string_tag(vm: &mut Vm, target: Handle, tag: &str) -> EcmaResult<()> {
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
        && tag_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(tag_sym).into_owned();
        let val = vm.heap.alloc_string(tag)?;
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(target, &key, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

/// Sets `name` and `length` metadata (`{ writable: false, enumerable: false, configurable: true }`)
/// on a native function value.
pub(crate) fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = fn_val.as_handle() else {
        return Ok(());
    };
    let Some(id) = vm.heap.native_fn(h) else {
        return Ok(());
    };
    let nid = id.0;
    let bag = match vm.native_props.get(&nid).copied() {
        Some(b) => b,
        None => {
            let b = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.native_props.insert(nid, b);
            vm.mark_native_prop_dirty(nid);
            b
        }
    };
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
    Ok(())
}

/// Returns `true` if `val` is an object whose prototype chain contains `proto`.
pub(crate) fn inherits_from(vm: &Vm, val: JsValue, proto: Handle) -> bool {
    let mut cur = val.as_handle();
    while let Some(ch) = cur {
        if let Some(o) = vm.heap.obj(ch) {
            if o.proto() == Some(proto) {
                return true;
            }
            cur = o.proto();
        } else {
            break;
        }
    }
    false
}

/// Returns a fresh instance inheriting from `proto`, reusing `this` only when
/// invoked with `new` / `Reflect.construct` or on the matching prototype.
pub(crate) fn ctor_instance(vm: &mut Vm, this: JsValue, proto: Handle) -> EcmaResult<Handle> {
    if vm.active_new_target.is_some_and(|nt| !nt.is_undefined())
        && let Some(h) = this.as_handle()
        && vm.heap.obj(h).is_some()
    {
        return Ok(h);
    }
    if let Some(h) = this.as_handle()
        && let Some(o) = vm.heap.obj(h)
        && o.proto() == Some(proto)
    {
        return Ok(h);
    }
    vm.heap.alloc_object(Some(proto))
}

/// Returns the fresh `this` instance for constructors that require `new`,
/// throwing `TypeError` when `NewTarget` is undefined or `this` is already initialized.
pub(crate) fn require_ctor_instance<T: crate::property::HostData>(
    vm: &Vm,
    this: JsValue,
    _proto: Handle,
    name: &str,
) -> EcmaResult<Handle> {
    if vm.active_new_target.is_some_and(|nt| !nt.is_undefined())
        && let Some(h) = this.as_handle()
        && vm.heap.host_data::<T>(h).is_none()
    {
        return Ok(h);
    }
    Err(EcmaError::TypeError(format!(
        "Constructor Intl.{name} requires 'new'"
    )))
}

/// Attaches a slice of builtin methods onto `proto` with `name`/`length` metadata.
pub(crate) fn attach_methods_meta(
    vm: &mut Vm,
    proto: Handle,
    methods: &[(&str, crate::vm::BuiltinFn, i32)],
) -> EcmaResult<()> {
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    for &(name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

/// Attaches a slice of builtin methods onto `proto`.
#[allow(dead_code)]
pub(crate) fn attach_methods(
    vm: &mut Vm,
    proto: Handle,
    methods: &[(&str, crate::vm::BuiltinFn)],
) -> EcmaResult<()> {
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    for &(name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, 0)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

/// `Intl.*.supportedLocalesOf(locales, options?)` (ECMA-402 §9.2.9).
fn intl_supported_locales_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let locales_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let requested = parse_requested_locales(vm, locales_arg)?;
    let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !opts.is_undefined()
        && let Some(lm) = get_opt_str(vm, opts, "localeMatcher")?
        && !matches!(lm.as_str(), "lookup" | "best fit")
    {
        return Err(EcmaError::RangeError(format!(
            "Invalid localeMatcher value '{lm}'"
        )));
    }
    let mut vals = Vec::with_capacity(requested.len());
    for tag in requested {
        if let Ok(parsed) = parse_bcp47(&tag)
            && parsed.language == "zxx"
        {
            continue;
        }
        vals.push(vm.heap.alloc_string(tag)?);
    }
    let arr = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(arr))
}

/// Registers a constructor handle on the `Intl` namespace object with a
/// `.prototype` link back to `proto`, using `proto` directly as the
/// constructor's `HostCtor` prototype so `new Intl.*` sets the matching proto.
pub(crate) fn create_intl_ctor<F>(
    vm: &mut Vm,
    intl: Handle,
    name: &str,
    proto: Handle,
    ctor: F,
) -> EcmaResult<()>
where
    F: Fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue> + 'static,
{
    let id = vm.alloc_native_id(crate::vm::NativeCallable::HostCtor {
        ctor: std::rc::Rc::new(ctor),
        prototype: proto,
    });
    vm.cur_realm
        .named_protos
        .insert(format!("Intl.{name}"), proto);
    let ctor_h = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let ctor_val = JsValue::from_handle(ctor_h);
    let ctor_len = match name {
        "Locale" => 1,
        "DisplayNames" => 2,
        _ => 0,
    };
    set_fn_meta(vm, ctor_val, name, ctor_len)?;
    if let Some(&bag) = vm.native_props.get(&id.0) {
        let proto_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            proto_desc,
            &mut vm.shapes,
        )?;
    }
    if name != "Locale" {
        let slo = vm.alloc_builtin(intl_supported_locales_of)?;
        set_fn_meta(vm, slo, "supportedLocalesOf", 1)?;
        vm.set_native_prop(id.0, "supportedLocalesOf", slo)?;
    }
    set_to_string_tag(vm, proto, &format!("Intl.{name}"))?;
    let fn_desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor_val, fn_desc, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(intl, name, ctor_val, fn_desc, &mut vm.shapes)?;
    Ok(())
}

/// Allocates a `{ type, value }` object used by `formatToParts`.
pub(crate) fn make_part(vm: &mut Vm, kind: &str, value: &str) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    let k = vm.heap.alloc_string(kind)?;
    let v = vm.heap.alloc_string(value)?;
    let _ = vm.heap.set_property(obj, "type", k, &mut vm.shapes)?;
    let _ = vm.heap.set_property(obj, "value", v, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

const SUPPORTED_NUMBERING_SYSTEMS: &[&str] = &[
    "adlm", "ahom", "arab", "arabext", "bali", "beng", "bhks", "brah", "cakm", "cham", "deva",
    "diak", "fullwide", "gara", "gong", "gonm", "gujr", "gukh", "guru", "hanidec", "hmng", "hmnp",
    "java", "kali", "kawi", "khmr", "knda", "krai", "lana", "lanatham", "laoo", "latn", "lepc",
    "limb", "mathbold", "mathdbl", "mathmono", "mathsanb", "mathsans", "mlym", "modi", "mong",
    "mroo", "mtei", "mymr", "mymrepka", "mymrpao", "mymrshan", "mymrtlng", "nagm", "newa", "nkoo",
    "olck", "onao", "orya", "osma", "outlined", "rohg", "saur", "segment", "shrd", "sind", "sinh",
    "sora", "sund", "sunu", "takr", "talu", "tamldec", "telu", "thai", "tibt", "tirh", "tnsa",
    "tols", "vaii", "wara", "wcho",
];

pub(crate) fn is_supported_numbering_system(nu: &str) -> bool {
    SUPPORTED_NUMBERING_SYSTEMS.contains(&nu)
}

/// Checks an ECMA-402 options argument per `CoerceOptionsToObject` (`undefined` -> `false`,
/// `null` -> `TypeError`, primitives accepted via `ToObject` semantics).
pub(crate) fn check_options_arg(options: JsValue) -> EcmaResult<bool> {
    if options.is_undefined() {
        return Ok(false);
    }
    if options.is_null() {
        return Err(EcmaError::TypeError(
            "Options argument must be an object".into(),
        ));
    }
    Ok(true)
}

/// Spec-compliant `GetOption(options, key, "string", ...)` helper.
/// Treats `undefined` as omitted (`None`), coerces `null` to `"null"`,
/// throws `TypeError` on `Symbol`, and propagates abrupt `ToPrimitive`/`ToString`.
pub(crate) fn get_opt_str(vm: &mut Vm, options: JsValue, key: &str) -> EcmaResult<Option<String>> {
    if !check_options_arg(options)? {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, key, u32::MAX, 0)?;
    if val.is_undefined() {
        return Ok(None);
    }
    let prim = if val.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn
        )
    }) {
        vm.to_primitive_hint(val, "string")?
    } else {
        val
    };
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    Ok(Some(vm.format_value(prim)))
}

/// Reads an optional boolean property from `options` (`undefined` yields `None`, `null` throws `TypeError`).
pub(crate) fn get_opt_bool(vm: &mut Vm, options: JsValue, key: &str) -> EcmaResult<Option<bool>> {
    if !check_options_arg(options)? {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, key, u32::MAX, 0)?;
    if val.is_undefined() {
        return Ok(None);
    }
    Ok(Some(vm.is_truthy(val)))
}

/// Reads an optional non-negative integer property from `options` (`undefined` yields `None`, `null` throws `TypeError`).
pub(crate) fn get_opt_usize(vm: &mut Vm, options: JsValue, key: &str) -> EcmaResult<Option<usize>> {
    if !check_options_arg(options)? {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, key, u32::MAX, 0)?;
    if val.is_undefined() {
        return Ok(None);
    }
    let n = vm.to_number_checked(val)?;
    if !n.is_finite() || n < 0.0 {
        return Err(EcmaError::RangeError(format!(
            "Invalid value for option '{key}'"
        )));
    }
    Ok(Some(n.trunc() as usize))
}

/// Extracts canonicalized locale tags per ECMA-402 `CanonicalizeLocaleList` (§9.2.1).
pub(crate) fn parse_requested_locales(vm: &mut Vm, arg: JsValue) -> EcmaResult<Vec<String>> {
    if arg.is_undefined() {
        return Ok(Vec::new());
    }
    if arg.is_null() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(s) = vm.heap.as_str(arg) {
        return Ok(vec![canonicalize_tag(&s)?]);
    }
    if let Some(h) = arg.as_handle()
        && let Some(loc) = vm.heap.host_data::<locale::LocaleData>(h)
    {
        return Ok(vec![loc.0.to_tag()]);
    }
    // ECMA-402 §9.2.1 CanonicalizeLocaleList:
    // Use ToObject(locales), ToLength(Get(O, "length")), HasProperty(O, Pk), and Get(O, Pk).
    let is_primitive = arg.is_number()
        || arg.as_bool().is_some()
        || arg
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::Symbol | HeapKind::BigInt));
    let target = if is_primitive {
        if let Some(obj_ctor) = vm.cur_realm.globals.get("Object").copied() {
            let saved_nt = vm.active_new_target.take();
            let res = vm.call_value(obj_ctor, JsValue::undefined(), &[arg]);
            vm.active_new_target = saved_nt;
            res?
        } else {
            arg
        }
    } else {
        arg
    };
    let len_val = vm.get_prop_ic(target, "length", u32::MAX, 0)?;
    let len = if len_val.is_undefined() {
        0usize
    } else {
        let n = vm.to_number_checked(len_val)?;
        if !n.is_finite() || n <= 0.0 {
            0usize
        } else {
            n.trunc().min(1024.0) as usize
        }
    };
    let proxy_h = target.as_handle().filter(|h| h.kind() == HeapKind::Proxy);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let key = i.to_string();
        let has = if let Some(ph) = proxy_h {
            let key_val = vm.heap.alloc_string(&key)?;
            crate::builtins::proxy_has(vm, ph, key_val)?
        } else {
            vm.has_property_str(target, &key)
        };
        if !has {
            continue;
        }
        let elem = vm.get_prop_ic(target, &key, u32::MAX, 0)?;
        let tag = coerce_locale_tag(vm, elem)?;
        if !out.contains(&tag) {
            out.push(tag);
        }
    }
    Ok(out)
}

fn coerce_locale_tag(vm: &mut Vm, elem: JsValue) -> EcmaResult<String> {
    if let Some(s) = vm.heap.as_str(elem) {
        return canonicalize_tag(&s);
    }
    let Some(h) = elem.as_handle() else {
        return Err(EcmaError::TypeError(
            "Language tag must be a string or an object".into(),
        ));
    };
    if h.kind() == HeapKind::Symbol || h.kind() == HeapKind::BigInt {
        return Err(EcmaError::TypeError(
            "Language tag must be a string or an object".into(),
        ));
    }
    if let Some(loc) = vm.heap.host_data::<locale::LocaleData>(h) {
        return Ok(loc.0.to_tag());
    }
    let prim = vm.to_primitive_hint(elem, "string")?;
    if prim
        .as_handle()
        .is_some_and(|ph| ph.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let s = vm.format_value(prim);
    canonicalize_tag(&s)
}

/// Resolves the best-matching canonical locale tag, defaulting to `"en-US"`.
pub(crate) fn resolve_locale(vm: &mut Vm, arg: JsValue) -> EcmaResult<ParsedLocale> {
    let tags = parse_requested_locales(vm, arg)?;
    if let Some(first) = tags.first() {
        parse_bcp47(first)
    } else {
        parse_bcp47("en-US")
    }
}

/// `Intl.getCanonicalLocales(locales)`
fn intl_get_canonical_locales(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let tags = parse_requested_locales(vm, arg)?;
    let mut vals = Vec::with_capacity(tags.len());
    for tag in tags {
        vals.push(vm.heap.alloc_string(tag)?);
    }
    let arr = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(arr))
}

/// `Intl.supportedValuesOf(key)`
fn intl_supported_values_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw_key = args.first().copied().unwrap_or_else(JsValue::undefined);
    if raw_key
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    let prim_key = if raw_key.as_handle().is_some() {
        let p = vm.to_primitive_hint(raw_key, "string")?;
        if p.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol) {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        }
        p
    } else {
        raw_key
    };
    let key = vm.format_value(prim_key);
    let items: &[&str] = match key.as_str() {
        "calendar" => &[
            "buddhist",
            "chinese",
            "coptic",
            "dangi",
            "ethioaa",
            "ethiopic",
            "gregory",
            "hebrew",
            "indian",
            "islamic-civil",
            "islamic-tbla",
            "islamic-umalqura",
            "iso8601",
            "japanese",
            "persian",
            "roc",
        ],
        "collation" => &["dict", "emoji", "eor", "phonebk", "pinyin", "trad"],
        "currency" => &[
            "AUD", "BRL", "CAD", "CHF", "CNY", "EUR", "GBP", "HKD", "IDR", "INR", "JPY", "KRW",
            "MXN", "MYR", "NZD", "RUB", "SEK", "SGD", "THB", "USD", "ZAR",
        ],
        "numberingSystem" => SUPPORTED_NUMBERING_SYSTEMS,
        "timeZone" => &[
            "America/Los_Angeles",
            "America/New_York",
            "Asia/Kuala_Lumpur",
            "Asia/Shanghai",
            "Asia/Singapore",
            "Asia/Tokyo",
            "Etc/GMT+1",
            "Etc/GMT+10",
            "Etc/GMT+11",
            "Etc/GMT+12",
            "Etc/GMT+2",
            "Etc/GMT+3",
            "Etc/GMT+4",
            "Etc/GMT+5",
            "Etc/GMT+6",
            "Etc/GMT+7",
            "Etc/GMT+8",
            "Etc/GMT+9",
            "Etc/GMT-1",
            "Etc/GMT-10",
            "Etc/GMT-11",
            "Etc/GMT-12",
            "Etc/GMT-13",
            "Etc/GMT-14",
            "Etc/GMT-2",
            "Etc/GMT-3",
            "Etc/GMT-4",
            "Etc/GMT-5",
            "Etc/GMT-6",
            "Etc/GMT-7",
            "Etc/GMT-8",
            "Etc/GMT-9",
            "Europe/Berlin",
            "Europe/London",
            "Europe/Paris",
            "UTC",
        ],
        "unit" => &[
            "acre",
            "bit",
            "byte",
            "celsius",
            "centimeter",
            "day",
            "degree",
            "fahrenheit",
            "fluid-ounce",
            "foot",
            "gallon",
            "gigabit",
            "gigabyte",
            "gram",
            "hectare",
            "hour",
            "inch",
            "kilobit",
            "kilobyte",
            "kilogram",
            "kilometer",
            "liter",
            "megabit",
            "megabyte",
            "meter",
            "microsecond",
            "mile",
            "mile-scandinavian",
            "milliliter",
            "millimeter",
            "millisecond",
            "minute",
            "month",
            "nanosecond",
            "ounce",
            "percent",
            "petabyte",
            "pound",
            "second",
            "stone",
            "terabit",
            "terabyte",
            "week",
            "yard",
            "year",
        ],
        _ => {
            return Err(EcmaError::RangeError(format!(
                "Invalid key '{key}' for Intl.supportedValuesOf"
            )));
        }
    };
    let mut vals = Vec::with_capacity(items.len());
    for &item in items {
        vals.push(vm.heap.alloc_string(item)?);
    }
    let arr = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(arr))
}
