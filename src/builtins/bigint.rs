//! `BigInt` global constructor, `BigInt.asIntN`, `BigInt.asUintN`, and prototype methods.

use crate::error::{EcmaError, EcmaResult};
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = fn_val.as_handle() else {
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

/// Internal `[[BigIntData]]` slot attached to boxed `BigInt` wrapper objects.
pub(crate) struct BigIntData(pub(crate) i128);

impl crate::HostData for BigIntData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn receiver_bigint(vm: &Vm, this: JsValue) -> EcmaResult<i128> {
    if let Some(n) = vm.heap.as_bigint(this) {
        return Ok(n);
    }
    if let Some(h) = this.as_handle()
        && let Some(bd) = vm.heap.host_data::<BigIntData>(h)
    {
        return Ok(bd.0);
    }
    Err(EcmaError::TypeError("Expected BigInt receiver".into()))
}

/// Installs the global `BigInt` function and `BigInt.prototype`.
pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let to_str = vm.alloc_builtin(bigint_to_string)?;
    let to_locale_str = vm.alloc_builtin(bigint_to_locale_string)?;
    let val_of = vm.alloc_builtin(bigint_value_of)?;
    set_fn_meta(vm, to_str, "toString", 0)?;
    set_fn_meta(vm, to_locale_str, "toLocaleString", 0)?;
    set_fn_meta(vm, val_of, "valueOf", 0)?;
    let _ = vm
        .heap
        .define_property(proto, "toString", to_str, non_enum, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        proto,
        "toLocaleString",
        to_locale_str,
        non_enum,
        &mut vm.shapes,
    )?;
    let _ = vm
        .heap
        .define_property(proto, "valueOf", val_of, non_enum, &mut vm.shapes)?;
    crate::builtins::intl::set_to_string_tag(vm, proto, "BigInt")?;

    let ctor = vm.alloc_builtin(bigint_ctor)?;
    set_fn_meta(vm, ctor, "BigInt", 1)?;
    if let Some(nid) = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        let as_int_n = vm.alloc_builtin(bigint_as_int_n)?;
        let as_uint_n = vm.alloc_builtin(bigint_as_uint_n)?;
        set_fn_meta(vm, as_int_n, "asIntN", 2)?;
        set_fn_meta(vm, as_uint_n, "asUintN", 2)?;
        vm.set_native_prop(nid, "asIntN", as_int_n)?;
        vm.set_native_prop(nid, "asUintN", as_uint_n)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.globals.insert("BigInt".into(), ctor);
    Ok(())
}

/// Converts a [`JsValue`] into an `i128` for `BigInt(...)`.
pub(crate) fn to_bigint_value(vm: &Vm, val: JsValue) -> EcmaResult<i128> {
    if let Some(n) = vm.heap.as_bigint(val) {
        return Ok(n);
    }
    if let Some(b) = val.as_bool() {
        return Ok(i128::from(b));
    }
    if let Some(i) = val.as_int() {
        return Ok(i128::from(i));
    }
    if let Some(f) = val.as_f64() {
        if !f.is_finite() || f.fract() != 0.0 {
            return Err(EcmaError::RangeError(
                "Cannot convert non-integer Number to BigInt".into(),
            ));
        }
        return Ok(f as i128);
    }
    if let Some(s) = vm.heap.as_str(val) {
        let is_ws = |c: char| {
            matches!(c, '\u{0009}' | '\u{000B}' | '\u{000C}' | '\u{FEFF}') || c.is_whitespace()
        };
        let trimmed = s.trim_matches(is_ws);
        if trimmed.is_empty() {
            return Ok(0);
        }
        let syntax_err = || EcmaError::SyntaxError(format!("Cannot convert '{s}' to a BigInt"));
        if let Some(hex) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(syntax_err());
            }
            return i128::from_str_radix(hex, 16).map_err(|_| syntax_err());
        }
        if let Some(bin) = trimmed
            .strip_prefix("0b")
            .or_else(|| trimmed.strip_prefix("0B"))
        {
            if bin.is_empty() || !bin.bytes().all(|b| matches!(b, b'0' | b'1')) {
                return Err(syntax_err());
            }
            return i128::from_str_radix(bin, 2).map_err(|_| syntax_err());
        }
        if let Some(oct) = trimmed
            .strip_prefix("0o")
            .or_else(|| trimmed.strip_prefix("0O"))
        {
            if oct.is_empty() || !oct.bytes().all(|b| matches!(b, b'0'..=b'7')) {
                return Err(syntax_err());
            }
            return i128::from_str_radix(oct, 8).map_err(|_| syntax_err());
        }
        let (neg, digits) = if let Some(rest) = trimmed.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = trimmed.strip_prefix('+') {
            (false, rest)
        } else {
            (false, trimmed)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(syntax_err());
        }
        let mag = digits.parse::<i128>().map_err(|_| syntax_err())?;
        return Ok(if neg { mag.wrapping_neg() } else { mag });
    }
    Err(EcmaError::TypeError(
        "Cannot convert value to BigInt".into(),
    ))
}

fn bigint_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(n) = val.as_int() {
        return vm.heap.alloc_bigint(i128::from(n));
    }
    let prim = vm.to_primitive_hint(val, "number")?;
    let n = to_bigint_value(vm, prim)?;
    vm.heap.alloc_bigint(n)
}

fn bigint_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_bigint(vm, this)?;
    if vm.heap.as_bigint(this).is_some() {
        Ok(this)
    } else {
        vm.heap.alloc_bigint(n)
    }
}

fn bigint_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_bigint(vm, this)?;
    let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
    let options = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    super::intl::format_bigint_locale(vm, n, locales, options)
}

fn bigint_to_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_bigint(vm, this)?;
    let radix = match args.first().copied() {
        None => 10u32,
        Some(v) if v.is_undefined() => 10u32,
        Some(v) => {
            let r = vm.to_number(v) as i32;
            if !(2..=36).contains(&r) {
                return Err(EcmaError::RangeError(
                    "toString() radix argument must be between 2 and 36".into(),
                ));
            }
            r as u32
        }
    };
    vm.heap.alloc_string(format_i128_radix(n, radix))
}

fn format_i128_radix(n: i128, radix: u32) -> String {
    if radix == 10 {
        return n.to_string();
    }
    if n == 0 {
        return "0".into();
    }
    let neg = n < 0;
    let mut mag = n.unsigned_abs();
    let r = u128::from(radix);
    let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut buf = Vec::new();
    while mag > 0 {
        let d = (mag % r) as usize;
        buf.push(digits[d] as char);
        mag /= r;
    }
    if neg {
        buf.push('-');
    }
    buf.into_iter().rev().collect()
}

/// `ToIndex` for the width argument of `asIntN` / `asUintN`, saturated to `u32`.
///
/// Every width of 128 or more behaves the same on the `i128` representation.
fn to_bit_width(vm: &mut Vm, val: JsValue) -> EcmaResult<u32> {
    if let Some(i) = val.as_int()
        && let Ok(bits) = u32::try_from(i)
    {
        return Ok(bits);
    }
    let num = vm.to_number_checked(val)?;
    let int = if num.is_nan() { 0.0 } else { num.trunc() };
    if !(0.0..=9_007_199_254_740_991.0).contains(&int) {
        return Err(EcmaError::RangeError("Invalid BigInt bit width".into()));
    }
    Ok(int as u32)
}

/// Decodes the `(bits, bigint)` argument pair, converting in argument order.
fn width_and_bigint(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<(u32, i128)> {
    let bits = to_bit_width(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let n = match vm.heap.as_bigint(val) {
        Some(n) => n,
        None => super::typed_array::to_bigint_strict(vm, val)?,
    };
    Ok((bits, n))
}

fn bigint_as_int_n(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (bits, n) = width_and_bigint(vm, args)?;
    let res = match bits {
        0 => 0,
        1..128 => {
            let shift = 128 - bits;
            (n << shift) >> shift
        }
        _ => n,
    };
    vm.heap.alloc_bigint(res)
}

fn bigint_as_uint_n(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (bits, n) = width_and_bigint(vm, args)?;
    let res = match bits {
        0 => 0,
        1..128 => ((n as u128) & ((1u128 << bits) - 1)) as i128,
        // `i128` cannot hold `2^bits + n` for negative `n`; the value is returned unchanged.
        _ => n,
    };
    vm.heap.alloc_bigint(res)
}
