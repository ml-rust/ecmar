//! `BigInt` global constructor, `BigInt.asIntN`, `BigInt.asUintN`, and prototype methods.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

/// Installs the global `BigInt` function and `BigInt.prototype`.
pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let to_str = vm.alloc_builtin(bigint_to_string)?;
    let val_of = vm.alloc_builtin(bigint_value_of)?;
    let _ = vm
        .heap
        .set_property(proto, "toString", to_str, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "valueOf", val_of, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(bigint_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let as_int_n = vm.alloc_builtin(bigint_as_int_n)?;
        let as_uint_n = vm.alloc_builtin(bigint_as_uint_n)?;
        vm.set_native_prop(nid, "asIntN", as_int_n)?;
        vm.set_native_prop(nid, "asUintN", as_uint_n)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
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
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
            (true, rest)
        } else if let Some(rest) = trimmed.strip_prefix('+') {
            (false, rest)
        } else {
            (false, trimmed)
        };
        let mag = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            i128::from_str_radix(hex, 16)
        } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
            i128::from_str_radix(bin, 2)
        } else if let Some(oct) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
            i128::from_str_radix(oct, 8)
        } else {
            body.parse::<i128>()
        }
        .map_err(|_| EcmaError::SyntaxError(format!("Cannot convert '{s}' to a BigInt")))?;
        return Ok(if neg { mag.wrapping_neg() } else { mag });
    }
    Err(EcmaError::TypeError(
        "Cannot convert value to BigInt".into(),
    ))
}

fn bigint_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let n = to_bigint_value(vm, val)?;
    vm.heap.alloc_bigint(n)
}

fn bigint_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.heap.as_bigint(this).is_some() {
        Ok(this)
    } else {
        Err(EcmaError::TypeError("Expected BigInt receiver".into()))
    }
}

fn bigint_to_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = vm
        .heap
        .as_bigint(this)
        .ok_or_else(|| EcmaError::TypeError("Expected BigInt receiver".into()))?;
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

fn bigint_as_int_n(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let bits_f = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    if !bits_f.is_finite() || bits_f < 0.0 {
        return Err(EcmaError::RangeError("Invalid bit width for asIntN".into()));
    }
    let bits = bits_f as u32;
    let n = to_bigint_value(vm, args.get(1).copied().unwrap_or_else(JsValue::undefined))?;
    if bits == 0 {
        return vm.heap.alloc_bigint(0);
    }
    if bits >= 128 {
        return vm.heap.alloc_bigint(n);
    }
    let shift = 128 - bits;
    let res = (n << shift) >> shift;
    vm.heap.alloc_bigint(res)
}

fn bigint_as_uint_n(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let bits_f = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    if !bits_f.is_finite() || bits_f < 0.0 {
        return Err(EcmaError::RangeError(
            "Invalid bit width for asUintN".into(),
        ));
    }
    let bits = bits_f as u32;
    let n = to_bigint_value(vm, args.get(1).copied().unwrap_or_else(JsValue::undefined))?;
    if bits == 0 {
        return vm.heap.alloc_bigint(0);
    }
    if bits >= 128 {
        return vm.heap.alloc_bigint(n);
    }
    let mask = (1u128 << bits) - 1;
    let res = ((n as u128) & mask) as i128;
    vm.heap.alloc_bigint(res)
}
