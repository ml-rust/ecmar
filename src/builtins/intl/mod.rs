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
mod locale;
mod segmenter;

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

pub(crate) use locale::{ParsedLocale, canonicalize_tag, parse_bcp47};

/// Installs the global `Intl` namespace object and all ECMA-402 constructors.
pub(crate) fn install_intl(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let intl = vm.heap.alloc_object(Some(object_proto))?;

    let gcl = vm.alloc_builtin(intl_get_canonical_locales)?;
    let sv = vm.alloc_builtin(intl_supported_values_of)?;
    let _ = vm
        .heap
        .set_property(intl, "getCanonicalLocales", gcl, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(intl, "supportedValuesOf", sv, &mut vm.shapes)?;

    locale::install(vm, intl, object_proto)?;
    formatters::install(vm, intl, object_proto)?;
    segmenter::install(vm, intl, object_proto)?;

    vm.globals.insert("Intl".into(), JsValue::from_handle(intl));
    Ok(())
}

/// Returns a fresh instance inheriting from `proto`, reusing `this` only when
/// invoked with `new` on the matching constructor.
pub(crate) fn ctor_instance(vm: &mut Vm, this: JsValue, proto: Handle) -> EcmaResult<Handle> {
    if let Some(h) = this.as_handle()
        && let Some(HeapObject::Object(o)) = vm.heap.get(h)
        && o.proto == Some(proto)
    {
        return Ok(h);
    }
    vm.heap.alloc_object(Some(proto))
}

/// Attaches a slice of builtin methods onto `proto`.
pub(crate) fn attach_methods(
    vm: &mut Vm,
    proto: Handle,
    methods: &[(&str, crate::vm::BuiltinFn)],
) -> EcmaResult<()> {
    for &(name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    Ok(())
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
    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::HostCtor {
        ctor: Box::new(ctor),
        prototype: proto,
    });
    let ctor_h = vm.heap.alloc(HeapObject::NativeFn(id))?;
    vm.set_native_prop(id.0, "prototype", JsValue::from_handle(proto))?;
    let _ = vm.heap.set_property(
        proto,
        "constructor",
        JsValue::from_handle(ctor_h),
        &mut vm.shapes,
    )?;
    let _ = vm
        .heap
        .set_property(intl, name, JsValue::from_handle(ctor_h), &mut vm.shapes)?;
    Ok(())
}

/// Allocates a `{ type, value }` object used by `formatToParts`.
pub(crate) fn make_part(vm: &mut Vm, kind: &str, value: &str) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let k = vm.heap.alloc_string(kind)?;
    let v = vm.heap.alloc_string(value)?;
    let _ = vm.heap.set_property(obj, "type", k, &mut vm.shapes)?;
    let _ = vm.heap.set_property(obj, "value", v, &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

/// Reads an optional string property from `options` (undefined/null yields `None`).
pub(crate) fn get_opt_str(vm: &mut Vm, options: JsValue, key: &str) -> EcmaResult<Option<String>> {
    if options.is_undefined() || options.is_null() {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, key, u32::MAX, 0)?;
    if val.is_undefined() || val.is_null() {
        return Ok(None);
    }
    Ok(Some(vm.format_value(val)))
}

/// Reads an optional boolean property from `options`.
pub(crate) fn get_opt_bool(vm: &mut Vm, options: JsValue, key: &str) -> EcmaResult<Option<bool>> {
    if options.is_undefined() || options.is_null() {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, key, u32::MAX, 0)?;
    if val.is_undefined() {
        return Ok(None);
    }
    Ok(Some(vm.is_truthy(val)))
}

/// Reads an optional non-negative integer property from `options`.
pub(crate) fn get_opt_usize(vm: &mut Vm, options: JsValue, key: &str) -> EcmaResult<Option<usize>> {
    if options.is_undefined() || options.is_null() {
        return Ok(None);
    }
    let val = vm.get_prop_ic(options, key, u32::MAX, 0)?;
    if val.is_undefined() {
        return Ok(None);
    }
    let n = vm.to_number(val);
    if !n.is_finite() || n < 0.0 {
        return Err(EcmaError::RangeError(format!(
            "Invalid value for option '{key}'"
        )));
    }
    Ok(Some(n.trunc() as usize))
}

/// Extracts canonicalized locale tags from a string, `Intl.Locale`, or array argument.
pub(crate) fn parse_requested_locales(vm: &Vm, arg: JsValue) -> EcmaResult<Vec<String>> {
    if arg.is_undefined() {
        return Ok(Vec::new());
    }
    if let Some(s) = vm.heap.as_str(arg) {
        return Ok(vec![canonicalize_tag(&s)?]);
    }
    if let Some(h) = arg.as_handle() {
        if let Some(loc) = vm.heap.host_data::<locale::LocaleData>(h) {
            return Ok(vec![loc.0.to_tag()]);
        }
        if h.kind() == HeapKind::Array
            && let Some(HeapObject::Array(elems)) = vm.heap.get(h)
        {
            let mut out = Vec::with_capacity(elems.len());
            for &elem in elems {
                let tag = if let Some(eh) = elem.as_handle()
                    && let Some(loc) = vm.heap.host_data::<locale::LocaleData>(eh)
                {
                    loc.0.to_tag()
                } else if let Some(s) = vm.heap.as_str(elem) {
                    canonicalize_tag(&s)?
                } else {
                    canonicalize_tag(&vm.format_value(elem))?
                };
                if !out.contains(&tag) {
                    out.push(tag);
                }
            }
            return Ok(out);
        }
    }
    Err(EcmaError::TypeError(
        "Locale argument must be a string, Intl.Locale, or array of tags".into(),
    ))
}

/// Resolves the best-matching canonical locale tag, defaulting to `"en-US"`.
pub(crate) fn resolve_locale(vm: &Vm, arg: JsValue) -> EcmaResult<ParsedLocale> {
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
    let key = vm.format_value(args.first().copied().unwrap_or_else(JsValue::undefined));
    let items: &[&str] = match key.as_str() {
        "calendar" => &[
            "buddhist", "chinese", "gregory", "hebrew", "islamic", "japanese",
        ],
        "collation" => &[
            "default", "dict", "emoji", "eor", "phonebk", "pinyin", "search", "standard",
        ],
        "currency" => &[
            "AUD", "BRL", "CAD", "CHF", "CNY", "EUR", "GBP", "HKD", "IDR", "INR", "JPY", "KRW",
            "MXN", "MYR", "NZD", "RUB", "SEK", "SGD", "THB", "USD", "ZAR",
        ],
        "numberingSystem" => &[
            "arab", "beng", "deva", "fullwide", "hanidec", "latn", "thai",
        ],
        "timeZone" => &[
            "UTC",
            "Etc/UTC",
            "America/New_York",
            "America/Los_Angeles",
            "Europe/London",
            "Europe/Berlin",
            "Europe/Paris",
            "Asia/Kuala_Lumpur",
            "Asia/Singapore",
            "Asia/Tokyo",
            "Asia/Shanghai",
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
