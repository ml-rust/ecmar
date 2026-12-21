//! `Number` global constructor, static helpers, constants, and `Number.prototype` methods.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
const MIN_SAFE_INTEGER: f64 = -9_007_199_254_740_991.0;
const RADIX_DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

/// Installs the global `Number` constructor, statics, constants, and `Number.prototype`.
pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 5] = [
        ("toString", num_to_string),
        ("toFixed", num_to_fixed),
        ("toPrecision", num_to_precision),
        ("toExponential", num_to_exponential),
        ("valueOf", num_value_of),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }

    let ctor = vm.alloc_builtin(number_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let statics: [(&str, crate::vm::BuiltinFn); 6] = [
            ("isFinite", num_is_finite),
            ("isNaN", num_is_nan),
            ("isInteger", num_is_integer),
            ("isSafeInteger", num_is_safe_integer),
            ("parseInt", num_parse_int),
            ("parseFloat", num_parse_float),
        ];
        for (name, f) in statics {
            let val = vm.alloc_builtin(f)?;
            vm.set_native_prop(nid, name, val)?;
        }
        let constants: [(&str, f64); 8] = [
            ("MAX_SAFE_INTEGER", MAX_SAFE_INTEGER),
            ("MIN_SAFE_INTEGER", MIN_SAFE_INTEGER),
            ("EPSILON", f64::EPSILON),
            ("MAX_VALUE", f64::MAX),
            ("MIN_VALUE", f64::from_bits(1)),
            ("POSITIVE_INFINITY", f64::INFINITY),
            ("NEGATIVE_INFINITY", f64::NEG_INFINITY),
            ("NaN", f64::NAN),
        ];
        for (name, c) in constants {
            vm.set_native_prop(nid, name, JsValue::from_f64(c))?;
        }
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    vm.globals.insert("Number".into(), ctor);
    let global_fns: [(&str, crate::vm::BuiltinFn); 4] = [
        ("parseInt", num_parse_int),
        ("parseFloat", num_parse_float),
        ("isNaN", global_is_nan),
        ("isFinite", global_is_finite),
    ];
    for (name, f) in global_fns {
        let val = vm.alloc_builtin(f)?;
        vm.globals.insert(name.into(), val);
    }
    vm.globals
        .entry("NaN".into())
        .or_insert_with(|| JsValue::from_f64(f64::NAN));
    vm.globals
        .entry("Infinity".into())
        .or_insert_with(|| JsValue::from_f64(f64::INFINITY));
    vm.globals
        .entry("undefined".into())
        .or_insert_with(JsValue::undefined);
    Ok(())
}

fn global_is_nan(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(vm.to_number(val).is_nan()))
}

fn global_is_finite(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(vm.to_number(val).is_finite()))
}

fn receiver_num(this: JsValue) -> EcmaResult<f64> {
    this.as_number()
        .ok_or_else(|| EcmaError::TypeError("Expected Number receiver".into()))
}

fn number_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(&val) = args.first() else {
        return Ok(JsValue::from_int(0));
    };
    Ok(Vm::number_to_value(vm.to_number(val)))
}

fn num_value_of(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(this)?;
    Ok(Vm::number_to_value(n))
}

fn num_is_finite(_vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(
        val.as_number().is_some_and(f64::is_finite),
    ))
}

fn num_is_nan(_vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(val.as_number().is_some_and(f64::is_nan)))
}

fn num_is_integer(_vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(
        val.as_number()
            .is_some_and(|n| n.is_finite() && n.fract() == 0.0),
    ))
}

fn num_is_safe_integer(_vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(val.as_number().is_some_and(|n| {
        n.is_finite() && n.fract() == 0.0 && n.abs() <= MAX_SAFE_INTEGER
    })))
}

fn num_to_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(this)?;
    let radix = match args.first().copied() {
        None => 10u32,
        Some(v) if v.is_undefined() => 10u32,
        Some(v) => {
            let r_f = vm.to_number(v);
            if r_f.is_nan() || !r_f.is_finite() {
                return Err(EcmaError::RangeError(
                    "toString() radix argument must be between 2 and 36".into(),
                ));
            }
            let r = r_f.trunc() as i32;
            if !(2..=36).contains(&r) {
                return Err(EcmaError::RangeError(
                    "toString() radix argument must be between 2 and 36".into(),
                ));
            }
            r as u32
        }
    };
    if n.is_nan() {
        return vm.heap.alloc_string("NaN");
    }
    if n.is_infinite() {
        return vm
            .heap
            .alloc_string(if n < 0.0 { "-Infinity" } else { "Infinity" });
    }
    if n == 0.0 {
        return vm.heap.alloc_string("0");
    }
    if radix == 10 {
        let s = vm.format_value(Vm::number_to_value(n));
        return vm.heap.alloc_string(s);
    }
    vm.heap.alloc_string(format_f64_radix(n, radix))
}

fn format_f64_radix(n: f64, radix: u32) -> String {
    let neg = n < 0.0;
    let mag = n.abs();
    let r_f = f64::from(radix);

    let mut int_buf = Vec::new();
    let mut int_val = mag.floor();
    if int_val == 0.0 {
        int_buf.push('0');
    } else if int_val <= u128::MAX as f64 {
        let mut u = int_val as u128;
        let r = u128::from(radix);
        while u > 0 {
            int_buf.push(RADIX_DIGITS[(u % r) as usize] as char);
            u /= r;
        }
        int_buf.reverse();
    } else {
        while int_val >= 1.0 {
            let rem = (int_val % r_f) as usize;
            int_buf.push(RADIX_DIGITS[rem.min(35)] as char);
            int_val = (int_val / r_f).floor();
        }
        int_buf.reverse();
    }

    let mut out = String::with_capacity(int_buf.len() + 16);
    if neg {
        out.push('-');
    }
    for ch in int_buf {
        out.push(ch);
    }

    let mut frac = mag.fract();
    if frac > 0.0 {
        out.push('.');
        let mut delta = 0.5 * (mag * f64::EPSILON).max(f64::MIN_POSITIVE);
        for _ in 0..52 {
            frac *= r_f;
            delta *= r_f;
            let digit = frac.floor() as usize;
            out.push(RADIX_DIGITS[digit.min(35)] as char);
            frac -= digit as f64;
            if frac <= delta {
                break;
            }
        }
    }
    out
}

fn num_to_fixed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(this)?;
    let digits = match args.first().copied() {
        None => 0usize,
        Some(v) if v.is_undefined() => 0usize,
        Some(v) => {
            let d = vm.to_number(v);
            if d.is_nan() {
                0usize
            } else {
                let t = d.trunc();
                if !t.is_finite() || !(0.0..=100.0).contains(&t) {
                    return Err(EcmaError::RangeError(
                        "toFixed() digits argument must be between 0 and 100".into(),
                    ));
                }
                t as usize
            }
        }
    };
    if n.is_nan() {
        return vm.heap.alloc_string("NaN");
    }
    if n.is_infinite() {
        return vm
            .heap
            .alloc_string(if n < 0.0 { "-Infinity" } else { "Infinity" });
    }
    if n.abs() >= 1e21 {
        let s = vm.format_value(Vm::number_to_value(n));
        return vm.heap.alloc_string(s);
    }
    let norm = if n == 0.0 { 0.0 } else { n };
    vm.heap.alloc_string(format!("{norm:.digits$}"))
}

fn format_exponential(norm: f64, frac_digits: Option<usize>) -> String {
    let raw = match frac_digits {
        Some(d) => format!("{norm:.d$e}"),
        None => format!("{norm:e}"),
    };
    if let Some((mant, exp)) = raw.split_once('e') {
        if exp.starts_with('-') {
            format!("{mant}e{exp}")
        } else {
            format!("{mant}e+{exp}")
        }
    } else {
        raw
    }
}

fn num_to_exponential(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(this)?;
    let norm = if n == 0.0 { 0.0 } else { n };
    let frac = match args.first().copied() {
        None => None,
        Some(v) if v.is_undefined() => None,
        Some(v) => {
            let f = vm.to_number(v);
            if f.is_nan() {
                Some(0usize)
            } else {
                let t = f.trunc();
                if !t.is_finite() || !(0.0..=100.0).contains(&t) {
                    return Err(EcmaError::RangeError(
                        "toExponential() argument must be between 0 and 100".into(),
                    ));
                }
                Some(t as usize)
            }
        }
    };
    if n.is_nan() {
        return vm.heap.alloc_string("NaN");
    }
    if n.is_infinite() {
        return vm
            .heap
            .alloc_string(if n < 0.0 { "-Infinity" } else { "Infinity" });
    }
    vm.heap.alloc_string(format_exponential(norm, frac))
}

fn num_to_precision(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(this)?;
    let Some(arg) = args.first().copied().filter(|v| !v.is_undefined()) else {
        return num_to_string(vm, this, &[]);
    };
    if n.is_nan() {
        return vm.heap.alloc_string("NaN");
    }
    if n.is_infinite() {
        return vm
            .heap
            .alloc_string(if n < 0.0 { "-Infinity" } else { "Infinity" });
    }
    let p_f = vm.to_number(arg);
    let t = p_f.trunc();
    if !t.is_finite() || !(1.0..=100.0).contains(&t) {
        return Err(EcmaError::RangeError(
            "toPrecision() argument must be between 1 and 100".into(),
        ));
    }
    let p = t as i32;
    let norm = if n == 0.0 { 0.0 } else { n };
    if norm == 0.0 {
        let out = if p == 1 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat((p - 1) as usize))
        };
        return vm.heap.alloc_string(out);
    }
    let exp = norm.abs().log10().floor() as i32;
    let out = if exp < -6 || exp >= p {
        format_exponential(norm, Some((p - 1) as usize))
    } else {
        let frac_digits = (p - 1 - exp).max(0) as usize;
        format!("{norm:.frac_digits$}")
    };
    vm.heap.alloc_string(out)
}

fn num_parse_int(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    let s = raw.trim_start();
    let (neg, mut body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    };
    let mut radix = match args.get(1).copied() {
        None => 0i32,
        Some(v) if v.is_undefined() => 0i32,
        Some(v) => {
            let r = vm.to_number(v);
            if r.is_nan() || !r.is_finite() {
                0
            } else {
                r.trunc() as i32
            }
        }
    };
    let mut strip_prefix = true;
    if radix != 0 {
        if !(2..=36).contains(&radix) {
            return Ok(JsValue::from_f64(f64::NAN));
        }
        if radix != 16 {
            strip_prefix = false;
        }
    } else {
        radix = 10;
    }
    if strip_prefix && let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        body = hex;
        radix = 16;
    }
    let mut acc = 0.0f64;
    let mut saw_digit = false;
    let r_u32 = radix as u32;
    let r_f64 = f64::from(r_u32);
    for ch in body.chars() {
        let Some(d) = ch.to_digit(r_u32) else {
            break;
        };
        saw_digit = true;
        acc = acc * r_f64 + f64::from(d);
    }
    if !saw_digit {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let val = if neg { -acc } else { acc };
    Ok(Vm::number_to_value(val))
}

fn num_parse_float(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw = args
        .first()
        .map(|v| vm.format_value(*v))
        .unwrap_or_default();
    let s = raw.trim_start();
    if s.starts_with("Infinity") || s.starts_with("+Infinity") {
        return Ok(JsValue::from_f64(f64::INFINITY));
    }
    if s.starts_with("-Infinity") {
        return Ok(JsValue::from_f64(f64::NEG_INFINITY));
    }
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut has_digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let mut end = i;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i > exp_start {
            end = i;
        }
    }
    match s[..end].parse::<f64>() {
        Ok(val) => Ok(Vm::number_to_value(val)),
        Err(_) => Ok(JsValue::from_f64(f64::NAN)),
    }
}
