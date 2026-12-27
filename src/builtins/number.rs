//! `Number` global constructor, static helpers, constants, and `Number.prototype` methods.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

fn set_builtin_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    if let Some(h) = fn_val.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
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
    }
    Ok(())
}

const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
const MIN_SAFE_INTEGER: f64 = -9_007_199_254_740_991.0;
const RADIX_DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";

/// Installs the global `Number` constructor, statics, constants, and `Number.prototype`.
pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    vm.heap.set_host_data(proto, Box::new(NumberData(0.0)))?;
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let non_enum_fixed = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));

    let methods: [(&str, crate::vm::BuiltinFn, i32); 6] = [
        ("toString", num_to_string, 1),
        ("toLocaleString", num_to_locale_string, 0),
        ("toFixed", num_to_fixed, 1),
        ("toPrecision", num_to_precision, 1),
        ("toExponential", num_to_exponential, 1),
        ("valueOf", num_value_of, 0),
    ];
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_builtin_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }

    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: number_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    set_builtin_meta(vm, ctor, "Number", 1)?;
    let parse_int_fn = vm.alloc_builtin(num_parse_int)?;
    set_builtin_meta(vm, parse_int_fn, "parseInt", 2)?;
    let parse_float_fn = vm.alloc_builtin(num_parse_float)?;
    set_builtin_meta(vm, parse_float_fn, "parseFloat", 1)?;
    if let Some(ctor_h) = ctor.as_handle() {
        let bag = vm.resolve_prop_target(ctor_h)?;
        let statics: [(&str, crate::vm::BuiltinFn, i32); 4] = [
            ("isFinite", num_is_finite, 1),
            ("isNaN", num_is_nan, 1),
            ("isInteger", num_is_integer, 1),
            ("isSafeInteger", num_is_safe_integer, 1),
        ];
        for (name, f, len) in statics {
            let val = vm.alloc_builtin(f)?;
            set_builtin_meta(vm, val, name, len)?;
            let _ = vm
                .heap
                .define_property(bag, name, val, non_enum, &mut vm.shapes)?;
        }
        let _ = vm
            .heap
            .define_property(bag, "parseInt", parse_int_fn, non_enum, &mut vm.shapes)?;
        let _ =
            vm.heap
                .define_property(bag, "parseFloat", parse_float_fn, non_enum, &mut vm.shapes)?;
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
            let _ = vm.heap.define_property(
                bag,
                name,
                JsValue::from_f64(c),
                non_enum_fixed,
                &mut vm.shapes,
            )?;
        }
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            non_enum_fixed,
            &mut vm.shapes,
        )?;
    }
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.cur_realm.globals.insert("Number".into(), ctor);
    vm.cur_realm.globals.insert("parseInt".into(), parse_int_fn);
    vm.cur_realm
        .globals
        .insert("parseFloat".into(), parse_float_fn);
    let global_fns: [(&str, crate::vm::BuiltinFn, i32); 2] = [
        ("isNaN", global_is_nan, 1),
        ("isFinite", global_is_finite, 1),
    ];
    for (name, f, len) in global_fns {
        let val = vm.alloc_builtin(f)?;
        set_builtin_meta(vm, val, name, len)?;
        vm.cur_realm.globals.insert(name.into(), val);
    }
    vm.cur_realm
        .globals
        .entry("NaN".into())
        .or_insert_with(|| JsValue::from_f64(f64::NAN));
    vm.cur_realm
        .globals
        .entry("Infinity".into())
        .or_insert_with(|| JsValue::from_f64(f64::INFINITY));
    vm.cur_realm
        .globals
        .entry("undefined".into())
        .or_insert_with(JsValue::undefined);
    Ok(())
}

fn global_is_nan(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(vm.to_number_checked(val)?.is_nan()))
}

fn global_is_finite(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(vm.to_number_checked(val)?.is_finite()))
}

/// Internal `[[NumberData]]` slot attached to boxed `Number` wrapper objects.
struct NumberData(f64);

pub(crate) fn has_number_data(vm: &Vm, h: Handle) -> bool {
    vm.heap.host_data::<NumberData>(h).is_some()
}

impl HostData for NumberData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn is_fresh_instance_of(vm: &Vm, this: JsValue, target_proto: Option<Handle>) -> Option<Handle> {
    let target = target_proto?;
    let h = this.as_handle()?;
    if h.kind() != HeapKind::Object {
        return None;
    }
    let obj = vm.heap.obj(h)?;
    if obj.has_host_data() {
        return None;
    }
    let mut cur = obj.proto();
    for _ in 0..32 {
        let p = cur?;
        if p == target {
            return Some(h);
        }
        cur = vm.heap.obj(p).and_then(|po| po.proto());
    }
    None
}

fn receiver_num(vm: &Vm, this: JsValue) -> EcmaResult<f64> {
    if let Some(n) = this.as_number() {
        return Ok(n);
    }
    if let Some(h) = this.as_handle() {
        if let Some(nd) = vm.heap.host_data::<NumberData>(h) {
            return Ok(nd.0);
        }
        if vm.cur_realm.number_proto == Some(h) {
            return Ok(0.0);
        }
    }
    Err(EcmaError::TypeError("Expected Number receiver".into()))
}

fn parse_radix_prefix_number(s: &str) -> Option<f64> {
    let trimmed = s.trim_matches(crate::lexer::is_js_whitespace);
    let (radix, digits) = if let Some(rest) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        (16u32, rest)
    } else if let Some(rest) = trimmed
        .strip_prefix("0b")
        .or_else(|| trimmed.strip_prefix("0B"))
    {
        (2u32, rest)
    } else if let Some(rest) = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
    {
        (8u32, rest)
    } else {
        let rest = trimmed
            .strip_prefix('-')
            .or_else(|| trimmed.strip_prefix('+'))?;
        if rest.starts_with("0x")
            || rest.starts_with("0X")
            || rest.starts_with("0b")
            || rest.starts_with("0B")
            || rest.starts_with("0o")
            || rest.starts_with("0O")
        {
            return Some(f64::NAN);
        }
        return None;
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return Some(f64::NAN);
    }
    if let Ok(v) = u128::from_str_radix(digits, radix) {
        return Some(v as f64);
    }
    Some(crate::lexer::radix_digits_to_f64(digits, radix))
}

fn parse_special_string_number(s: &str) -> Option<f64> {
    if let Some(v) = parse_radix_prefix_number(s) {
        return Some(v);
    }
    let trimmed = s.trim_matches(crate::lexer::is_js_whitespace);
    let unsigned = trimmed
        .strip_prefix('+')
        .or_else(|| trimmed.strip_prefix('-'))
        .unwrap_or(trimmed);
    if unsigned.eq_ignore_ascii_case("infinity") && unsigned != "Infinity" {
        return Some(f64::NAN);
    }
    if unsigned.eq_ignore_ascii_case("inf") {
        return Some(f64::NAN);
    }
    None
}

fn number_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = match args.first() {
        Some(&val) => {
            let prim = vm.to_primitive_hint(val, "number")?;
            if let Some(bi) = vm.heap.as_js_bigint(prim) {
                bi.to_f64()
            } else if let Some(s) = vm.heap.as_str(prim) {
                parse_special_string_number(&s).unwrap_or_else(|| vm.to_number(prim))
            } else {
                vm.to_number_checked(prim)?
            }
        }
        None => 0.0,
    };
    if let Some(h) = is_fresh_instance_of(vm, this, vm.cur_realm.number_proto) {
        vm.heap.set_host_data(h, Box::new(NumberData(n)))?;
        return Ok(this);
    }
    Ok(Vm::number_to_value(n))
}

fn num_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(vm, this)?;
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

fn num_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(vm, this)?;
    let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
    let options = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    crate::builtins::intl::format_number_locale(vm, n, locales, options)
}

fn num_to_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(vm, this)?;
    let radix = match args.first().copied() {
        None => 10u32,
        Some(v) if v.is_undefined() => 10u32,
        Some(v) => {
            let r_f = vm.to_number_checked(v)?;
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
    let n = receiver_num(vm, this)?;
    let digits = match args.first().copied() {
        None => 0usize,
        Some(v) if v.is_undefined() => 0usize,
        Some(v) => {
            let d = vm.to_number_checked(v)?;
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
    vm.heap.alloc_string(format_fixed_tie_aware(norm, digits))
}

fn format_fixed_tie_aware(norm: f64, frac_digits: usize) -> String {
    let out = format!("{norm:.frac_digits$}");
    let unsigned = out.strip_prefix('-').unwrap_or(&out);
    if is_exact_even_half_tie(norm.abs(), unsigned, 0, frac_digits) {
        let mut bytes = out.into_bytes();
        if let Some(last) = bytes.last_mut() {
            *last += 1;
        }
        return String::from_utf8(bytes).unwrap_or_default();
    }
    out
}

fn is_exact_even_half_tie(abs: f64, mant: &str, exp: i32, frac_digits: usize) -> bool {
    let Some(last) = mant.bytes().last() else {
        return false;
    };
    if !matches!(last, b'0' | b'2' | b'4' | b'6' | b'8') {
        return false;
    }
    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac_bits = bits & ((1u64 << 52) - 1);
    let (mut sig, bin_exp) = if exp_bits == 0 {
        if frac_bits == 0 {
            return false;
        }
        (frac_bits, -1074i32)
    } else {
        ((1u64 << 52) | frac_bits, exp_bits - 1075)
    };
    let tz = sig.trailing_zeros() as i32;
    sig >>= tz;
    let e2 = bin_exp + tz;
    let k10 = exp - (frac_digits as i32) - 1;
    // Exact tie iff sig * 2^e2 == M * 10^k10 where M = digits(mant) * 10 + 5.
    // Split 10^k10 = 2^k10 * 5^k10 and cancel powers of 2:
    //   lhs_2 = e2 - k10, rhs_5 = k10.
    // Only finite-terminating ties with sig * 2^(e2 - k10) == M * 5^k10 can match.
    let mut m_digits: Vec<u8> = mant.bytes().filter(|b| b.is_ascii_digit()).collect();
    m_digits.push(b'5');
    // Big-endian decimal representation is awkward for mul/div; use base-1e9 little-endian.
    const BASE: u64 = 1_000_000_000;
    fn mul_small(a: &mut Vec<u32>, k: u32) {
        let mut carry = 0u64;
        for limb in a.iter_mut() {
            let v = u64::from(*limb) * u64::from(k) + carry;
            *limb = (v % BASE) as u32;
            carry = v / BASE;
        }
        if carry > 0 {
            a.push(carry as u32);
        }
    }
    fn pow_mul(a: &mut Vec<u32>, factor: u32, count: i32) {
        for _ in 0..count {
            mul_small(a, factor);
        }
    }
    let mut lhs = vec![(sig % BASE) as u32];
    if sig >= BASE {
        let hi = sig / BASE;
        lhs.push((hi % BASE) as u32);
        if hi >= BASE {
            lhs.push((hi / BASE) as u32);
        }
    }
    let mut rhs: Vec<u32> = Vec::new();
    let mut acc = 0u64;
    let mut mul = 1u64;
    for &b in m_digits.iter().rev() {
        acc += u64::from(b - b'0') * mul;
        mul *= 10;
        if mul == BASE {
            rhs.push(acc as u32);
            acc = 0;
            mul = 1;
        }
    }
    if acc > 0 || rhs.is_empty() {
        rhs.push(acc as u32);
    }
    let pow2 = e2 - k10;
    if pow2 > 0 {
        pow_mul(&mut lhs, 2, pow2);
    } else if pow2 < 0 {
        pow_mul(&mut rhs, 2, -pow2);
    }
    if k10 > 0 {
        pow_mul(&mut rhs, 5, k10);
    } else if k10 < 0 {
        pow_mul(&mut lhs, 5, -k10);
    }
    while lhs.len() > 1 && lhs.last() == Some(&0) {
        lhs.pop();
    }
    while rhs.len() > 1 && rhs.last() == Some(&0) {
        rhs.pop();
    }
    lhs == rhs
}

fn format_exponential(norm: f64, frac_digits: Option<usize>) -> String {
    let mut raw = match frac_digits {
        Some(d) => format!("{norm:.d$e}"),
        None => format!("{norm:e}"),
    };
    if let Some(d) = frac_digits
        && let Some((mant, exp_str)) = raw.split_once('e')
        && let Ok(exp) = exp_str.parse::<i32>()
    {
        let unsigned_mant = mant.strip_prefix('-').unwrap_or(mant);
        if is_exact_even_half_tie(norm.abs(), unsigned_mant, exp, d) {
            let mut bytes = mant.as_bytes().to_vec();
            if let Some(last) = bytes.last_mut() {
                *last += 1;
            }
            if let Ok(new_mant) = String::from_utf8(bytes) {
                raw = format!("{new_mant}e{exp_str}");
            }
        }
    }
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
    let n = receiver_num(vm, this)?;
    let norm = if n == 0.0 { 0.0 } else { n };
    let arg = args.first().copied().filter(|v| !v.is_undefined());
    let frac_f = match arg {
        Some(v) => Some(vm.to_number_checked(v)?),
        None => None,
    };
    if n.is_nan() {
        return vm.heap.alloc_string("NaN");
    }
    if n.is_infinite() {
        return vm
            .heap
            .alloc_string(if n < 0.0 { "-Infinity" } else { "Infinity" });
    }
    let frac = match frac_f {
        None => None,
        Some(f) if f.is_nan() => Some(0usize),
        Some(f) => {
            let t = f.trunc();
            if !t.is_finite() || !(0.0..=100.0).contains(&t) {
                return Err(EcmaError::RangeError(
                    "toExponential() argument must be between 0 and 100".into(),
                ));
            }
            Some(t as usize)
        }
    };
    vm.heap.alloc_string(format_exponential(norm, frac))
}

fn num_to_precision(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_num(vm, this)?;
    let Some(arg) = args.first().copied().filter(|v| !v.is_undefined()) else {
        return num_to_string(vm, this, &[]);
    };
    let p_f = vm.to_number_checked(arg)?;
    if n.is_nan() {
        return vm.heap.alloc_string("NaN");
    }
    if n.is_infinite() {
        return vm
            .heap
            .alloc_string(if n < 0.0 { "-Infinity" } else { "Infinity" });
    }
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
        format_fixed_tie_aware(norm, frac_digits)
    };
    vm.heap.alloc_string(out)
}

fn num_parse_int(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw = match args.first().copied() {
        Some(v) => vm.to_js_string(v)?,
        None => String::new(),
    };
    let s = raw.trim_start_matches(crate::lexer::is_js_whitespace);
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
    let r_u32 = radix as u32;
    let mut digit_end = 0usize;
    for (idx, ch) in body.char_indices() {
        if ch.to_digit(r_u32).is_none() {
            break;
        }
        digit_end = idx + ch.len_utf8();
    }
    if digit_end == 0 {
        return Ok(JsValue::from_f64(f64::NAN));
    }
    let digits = &body[..digit_end];
    let acc = if r_u32 == 10 {
        // Use exact decimal-to-binary rounding for large integers (e.g. 99999999999999999999999 -> 1e23).
        match digits.parse::<u64>() {
            Ok(v) => v as f64,
            Err(_) => digits.parse::<f64>().unwrap_or(f64::INFINITY),
        }
    } else {
        let mut acc = 0.0f64;
        let r_f64 = f64::from(r_u32);
        for ch in digits.chars() {
            if let Some(d) = ch.to_digit(r_u32) {
                acc = acc * r_f64 + f64::from(d);
            }
        }
        acc
    };
    let val = if neg { -acc } else { acc };
    Ok(Vm::number_to_value(val))
}

fn num_parse_float(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let raw = match args.first().copied() {
        Some(v) => vm.to_js_string(v)?,
        None => String::new(),
    };
    let s = raw.trim_start_matches(crate::lexer::is_js_whitespace);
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
