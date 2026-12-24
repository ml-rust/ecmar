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
pub(crate) struct BigIntData(pub(crate) crate::bigint::JsBigInt);

impl crate::HostData for BigIntData {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn receiver_bigint(vm: &Vm, this: JsValue) -> EcmaResult<crate::bigint::JsBigInt> {
    if let Some(n) = vm.heap.as_js_bigint(this) {
        return Ok(n);
    }
    if let Some(h) = this.as_handle()
        && let Some(bd) = vm.heap.host_data::<BigIntData>(h)
    {
        return Ok(bd.0.clone());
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

    let ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.native_realms.push(vm.current_realm);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: bigint_ctor,
        prototype: proto,
    });
    vm.mark_native_dirty(ctor_id.0);
    let ctor = JsValue::from_handle(vm.heap.alloc(crate::heap::HeapObject::NativeFn(ctor_id))?);
    set_fn_meta(vm, ctor, "BigInt", 1)?;
    if let Some(h) = ctor.as_handle()
        && let Some(nid) = vm.heap.native_fn(h).map(|id| id.0)
    {
        let as_int_n = vm.alloc_builtin(bigint_as_int_n)?;
        let as_uint_n = vm.alloc_builtin(bigint_as_uint_n)?;
        set_fn_meta(vm, as_int_n, "asIntN", 2)?;
        set_fn_meta(vm, as_uint_n, "asUintN", 2)?;
        vm.set_native_prop(nid, "asIntN", as_int_n)?;
        vm.set_native_prop(nid, "asUintN", as_uint_n)?;
        let bag = vm.resolve_prop_target(h)?;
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
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.cur_realm.globals.insert("BigInt".into(), ctor);
    Ok(())
}

/// Converts a [`JsValue`] into a [`crate::bigint::JsBigInt`] for `BigInt(...)`.
pub(crate) fn to_bigint_value(vm: &Vm, val: JsValue) -> EcmaResult<crate::bigint::JsBigInt> {
    if let Some(n) = vm.heap.as_js_bigint(val) {
        return Ok(n);
    }
    if let Some(b) = val.as_bool() {
        return Ok(crate::bigint::JsBigInt::Small(i128::from(b)));
    }
    if let Some(i) = val.as_int() {
        return Ok(crate::bigint::JsBigInt::Small(i128::from(i)));
    }
    if let Some(f) = val.as_f64() {
        return crate::bigint::JsBigInt::from_f64_exact(f).ok_or_else(|| {
            EcmaError::RangeError("Cannot convert non-integer Number to BigInt".into())
        });
    }
    if let Some(s) = vm.heap.as_str(val) {
        return crate::bigint::JsBigInt::parse_js_str(&s)
            .ok_or_else(|| EcmaError::SyntaxError(format!("Cannot convert '{s}' to a BigInt")));
    }
    Err(EcmaError::TypeError(
        "Cannot convert value to BigInt".into(),
    ))
}

fn bigint_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.active_new_target.is_some_and(|nt| !nt.is_undefined()) {
        return Err(EcmaError::TypeError("BigInt is not a constructor".into()));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(n) = val.as_int() {
        return vm.heap.alloc_bigint(i128::from(n));
    }
    let prim = vm.to_primitive_hint(val, "number")?;
    let n = to_bigint_value(vm, prim)?;
    vm.heap.alloc_js_bigint(n)
}

fn bigint_value_of(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_bigint(vm, this)?;
    if vm.heap.as_js_bigint(this).is_some() {
        Ok(this)
    } else {
        vm.heap.alloc_js_bigint(n)
    }
}

fn bigint_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_bigint(vm, this)?;
    match n {
        crate::bigint::JsBigInt::Small(i) => {
            let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
            let options = args.get(1).copied().unwrap_or_else(JsValue::undefined);
            super::intl::format_bigint_locale(vm, i, locales, options)
        }
        crate::bigint::JsBigInt::Large(_) => vm.heap.alloc_string(n.to_str_radix(10)),
    }
}

fn bigint_to_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = receiver_bigint(vm, this)?;
    let radix = match args.first().copied() {
        None => 10u32,
        Some(v) if v.is_undefined() => 10u32,
        Some(v) => {
            let num = vm.to_number_checked(v)?;
            let r = if num.is_nan() { 0.0 } else { num.trunc() };
            if !(2.0..=36.0).contains(&r) {
                return Err(EcmaError::RangeError(
                    "toString() radix argument must be between 2 and 36".into(),
                ));
            }
            r as u32
        }
    };
    vm.heap.alloc_string(n.to_str_radix(radix))
}

/// `ToIndex` for the width argument of `asIntN` / `asUintN`.
fn to_bit_width(vm: &mut Vm, val: JsValue) -> EcmaResult<u64> {
    if let Some(i) = val.as_int()
        && let Ok(bits) = u64::try_from(i)
    {
        return Ok(bits);
    }
    let num = vm.to_number_checked(val)?;
    let int = if num.is_nan() { 0.0 } else { num.trunc() };
    if !(0.0..=9_007_199_254_740_991.0).contains(&int) {
        return Err(EcmaError::RangeError("Invalid BigInt bit width".into()));
    }
    Ok(int as u64)
}

/// Decodes the `(bits, bigint)` argument pair, converting in argument order.
fn width_and_bigint(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<(u64, crate::bigint::JsBigInt)> {
    let bits = to_bit_width(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let n = match vm.heap.as_js_bigint(val) {
        Some(n) => n,
        None => super::typed_array::to_js_bigint_strict(vm, val)?,
    };
    Ok((bits, n))
}

fn bigint_as_int_n(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (bits, n) = width_and_bigint(vm, args)?;
    let res = n
        .as_int_n(bits)
        .map_err(|e| EcmaError::RangeError(e.into()))?;
    vm.heap.alloc_js_bigint(res)
}

fn bigint_as_uint_n(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (bits, n) = width_and_bigint(vm, args)?;
    let res = n
        .as_uint_n(bits)
        .map_err(|e| EcmaError::RangeError(e.into()))?;
    vm.heap.alloc_js_bigint(res)
}
