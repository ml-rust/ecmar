//! `Object`, `Math`, and `console` built-in namespaces.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{ConsoleEntry, ConsoleLevel, Vm};

pub(crate) fn install_object(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let ctor = vm.alloc_builtin(obj_ctor)?;
    let methods: [(&str, crate::vm::BuiltinFn); 22] = [
        ("keys", obj_keys),
        ("values", obj_values),
        ("entries", obj_entries),
        ("fromEntries", obj_from_entries),
        ("assign", obj_assign),
        ("defineProperty", obj_define_property),
        ("defineProperties", obj_define_properties),
        ("getOwnPropertyDescriptor", obj_get_own_property_descriptor),
        (
            "getOwnPropertyDescriptors",
            obj_get_own_property_descriptors,
        ),
        ("getOwnPropertyNames", obj_get_own_property_names),
        ("getOwnPropertySymbols", obj_get_own_property_symbols),
        ("create", obj_create),
        ("getPrototypeOf", obj_get_prototype_of),
        ("setPrototypeOf", obj_set_prototype_of),
        ("freeze", obj_freeze),
        ("seal", obj_seal),
        ("preventExtensions", obj_prevent_extensions),
        ("isFrozen", obj_is_frozen),
        ("isSealed", obj_is_sealed),
        ("isExtensible", obj_is_extensible),
        ("hasOwn", obj_has_own),
        ("is", obj_is),
    ];
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        for (name, f) in methods {
            let val = vm.alloc_builtin(f)?;
            if name == "assign" {
                vm.tag_builtin(val, crate::ic::BuiltinId::ObjectAssign);
            }
            vm.set_native_prop(nid, name, val)?;
        }
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    vm.globals.insert("Object".into(), ctor);

    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;

    let proto_methods: [(&str, crate::vm::BuiltinFn); 5] = [
        ("hasOwnProperty", obj_proto_has_own_property),
        ("toString", obj_proto_to_string),
        ("valueOf", obj_proto_value_of),
        ("isPrototypeOf", obj_proto_is_prototype_of),
        ("propertyIsEnumerable", obj_proto_property_is_enumerable),
    ];
    for (name, f) in proto_methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }

    let proto_getter = vm.alloc_builtin(obj_proto_get)?;
    let proto_setter = vm.alloc_builtin(obj_proto_set)?;
    vm.define_accessor(
        proto,
        "__proto__",
        Some(proto_getter),
        Some(proto_setter),
        PropertyAttributes::new(false, false, true),
    )?;
    install_boolean(vm, proto)?;
    Ok(())
}

fn install_boolean(vm: &mut Vm, obj_proto: Handle) -> EcmaResult<()> {
    let bool_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(bool_proto);
    let to_string_fn = vm.alloc_builtin(bool_to_string)?;
    let value_of_fn = vm.alloc_builtin(bool_value_of)?;
    let _ = vm
        .heap
        .set_property(bool_proto, "toString", to_string_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(bool_proto, "valueOf", value_of_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(boolean_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(bool_proto))?;
    }
    let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(bool_proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.globals.insert("Boolean".into(), ctor);
    Ok(())
}

fn boolean_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(vm.is_truthy(val)))
}

fn bool_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let b = this
        .as_bool()
        .ok_or_else(|| EcmaError::TypeError("Expected Boolean receiver".into()))?;
    vm.heap.alloc_string(if b { "true" } else { "false" })
}

fn bool_value_of(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let b = this
        .as_bool()
        .ok_or_else(|| EcmaError::TypeError("Expected Boolean receiver".into()))?;
    Ok(JsValue::from_bool(b))
}

fn obj_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(val) = args.first().copied() else {
        let obj = vm.heap.alloc_object(vm.object_proto)?;
        return Ok(JsValue::from_handle(obj));
    };
    if val.is_nullish() {
        let obj = vm.heap.alloc_object(vm.object_proto)?;
        return Ok(JsValue::from_handle(obj));
    }
    Ok(val)
}

fn lookup_to_string_tag(vm: &mut Vm, target: JsValue) -> Option<String> {
    let sym_ctor = vm.globals.get("Symbol").copied()?;
    let sym = vm.get_property(sym_ctor, "toStringTag").ok()?;
    if sym.is_undefined() {
        return None;
    }
    let key = vm.to_property_key(sym).into_owned();
    let tag_val = vm.get_property(target, &key).ok()?;
    vm.heap.as_str(tag_val).map(std::borrow::Cow::into_owned)
}

fn obj_proto_has_own_property(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    has_own_impl(vm, this, key)
}

fn obj_proto_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_undefined() {
        return vm.heap.alloc_string("[object Undefined]");
    }
    if this.is_null() {
        return vm.heap.alloc_string("[object Null]");
    }
    if this.as_bool().is_some() {
        return vm.heap.alloc_string("[object Boolean]");
    }
    if this.is_number() {
        return vm.heap.alloc_string("[object Number]");
    }
    let Some(h) = this.as_handle() else {
        return vm.heap.alloc_string("[object Object]");
    };
    if let Some(custom) = lookup_to_string_tag(vm, this) {
        return vm.heap.alloc_string(format!("[object {custom}]"));
    }
    let tag = match h.kind() {
        HeapKind::Array => "Array",
        HeapKind::Function | HeapKind::NativeFn => "Function",
        HeapKind::String => "String",
        HeapKind::Symbol => "Symbol",
        HeapKind::BigInt => "BigInt",
        HeapKind::RegExp => "RegExp",
        HeapKind::Map => "Map",
        HeapKind::Set => "Set",
        HeapKind::Promise => "Promise",
        HeapKind::ArrayBuffer => "ArrayBuffer",
        HeapKind::SharedArrayBuffer => "SharedArrayBuffer",
        HeapKind::DataView => "DataView",
        HeapKind::TypedArray => match vm.heap.get(h) {
            Some(HeapObject::TypedArray(ta)) => ta.kind.ctor_name(),
            _ => "TypedArray",
        },
        HeapKind::WeakMap => "WeakMap",
        HeapKind::WeakSet => "WeakSet",
        HeapKind::WeakRef => "WeakRef",
        HeapKind::FinalizationRegistry => "FinalizationRegistry",
        HeapKind::Generator => match vm.heap.get(h) {
            Some(HeapObject::Generator(g)) if g.is_async => "AsyncGenerator",
            _ => "Generator",
        },
        HeapKind::Object => {
            if crate::builtins::error_builtins::is_error_object(vm, this) {
                "Error"
            } else if vm
                .heap
                .host_data::<crate::builtins::date::DateData>(h)
                .is_some()
            {
                "Date"
            } else {
                "Object"
            }
        }
        HeapKind::Proxy | HeapKind::Iterator => "Object",
    };
    vm.heap.alloc_string(format!("[object {tag}]"))
}

fn obj_proto_value_of(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

fn obj_proto_is_prototype_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(this_h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = target.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let mut cur = get_proto_handle(vm, target_h);
    let mut guard = 0usize;
    while let Some(p) = cur {
        if p == this_h {
            return Ok(JsValue::from_bool(true));
        }
        if guard > 64 {
            break;
        }
        guard += 1;
        cur = match vm.heap.get(p) {
            Some(HeapObject::Object(o)) => o.proto,
            _ => None,
        };
    }
    Ok(JsValue::from_bool(false))
}

fn obj_proto_property_is_enumerable(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let key = vm.to_property_key(args.first().copied().unwrap_or_else(JsValue::undefined));
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let enumerable = match h.kind() {
        HeapKind::Object => vm
            .heap
            .get_property_descriptor(h, &key, &vm.shapes)
            .is_some_and(|(_, d)| d.attrs.enumerable),
        HeapKind::Array => key
            .parse::<usize>()
            .ok()
            .zip(match vm.heap.get(h) {
                Some(HeapObject::Array(a)) => Some(a.len()),
                _ => None,
            })
            .is_some_and(|(idx, len)| idx < len),
        HeapKind::String => key
            .parse::<usize>()
            .ok()
            .zip(vm.heap.get_string(h).map(|s| s.chars().count()))
            .is_some_and(|(idx, len)| idx < len),
        HeapKind::TypedArray => key
            .parse::<usize>()
            .ok()
            .zip(match vm.heap.get(h) {
                Some(HeapObject::TypedArray(ta)) => Some(ta.length),
                _ => None,
            })
            .is_some_and(|(idx, len)| idx < len),
        _ => false,
    };
    Ok(JsValue::from_bool(enumerable))
}

pub(crate) fn install_function(vm: &mut Vm, obj_proto: Handle) -> EcmaResult<()> {
    let fn_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(fn_proto);
    let call_fn = vm.alloc_builtin(fn_call)?;
    let apply_fn = vm.alloc_builtin(fn_apply)?;
    let bind_fn = vm.alloc_builtin(fn_bind)?;
    let to_string_fn = vm.alloc_builtin(fn_to_string)?;
    let _ = vm
        .heap
        .set_property(fn_proto, "call", call_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(fn_proto, "apply", apply_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(fn_proto, "bind", bind_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(fn_proto, "toString", to_string_fn, &mut vm.shapes)?;
    vm.function_proto = Some(fn_proto);
    Ok(())
}

fn fn_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    vm.heap.alloc_string(vm.format_value(this))
}

fn check_fn_receiver(this: JsValue) -> EcmaResult<()> {
    let is_callable = this.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
        )
    });
    if !is_callable {
        return Err(EcmaError::TypeError("Value is not a function".into()));
    }
    Ok(())
}

fn fn_call(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    vm.call_value(this, this_arg, call_args)
}

fn fn_apply(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let arg_list: Vec<JsValue> = match args.get(1).copied() {
        None => Vec::new(),
        Some(v) if v.is_nullish() => Vec::new(),
        Some(v) => {
            if let Some(h) = v.as_handle() {
                match vm.heap.get(h) {
                    Some(HeapObject::Array(a)) => a.clone(),
                    Some(HeapObject::TypedArray(ta)) => {
                        let len = ta.length;
                        let mut items = Vec::with_capacity(len);
                        for i in 0..len {
                            if let Some(e) = crate::builtins::typed_array_get(&vm.heap, h, i) {
                                items.push(e);
                            }
                        }
                        items
                    }
                    _ => {
                        return Err(EcmaError::TypeError(
                            "CreateListFromArrayLike called on non-object".into(),
                        ));
                    }
                }
            } else {
                return Err(EcmaError::TypeError(
                    "CreateListFromArrayLike called on non-object".into(),
                ));
            }
        }
    };
    vm.call_value(this, this_arg, &arg_list)
}

fn fn_bind(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    check_fn_receiver(this)?;
    let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let bound_args = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        Vec::new()
    };
    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::Bound {
        target: this,
        this_arg,
        bound_args,
    });
    let h = vm.heap.alloc(HeapObject::NativeFn(id))?;
    Ok(JsValue::from_handle(h))
}

fn get_proto_handle(vm: &Vm, h: Handle) -> Option<Handle> {
    match h.kind() {
        HeapKind::Object => match vm.heap.get(h) {
            Some(HeapObject::Object(o)) => o.proto,
            _ => None,
        },
        HeapKind::Array => vm.array_proto,
        HeapKind::String => vm.string_proto,
        HeapKind::Promise => vm.promise_proto,
        HeapKind::Map => vm.map_proto,
        HeapKind::Set => vm.set_proto,
        HeapKind::Symbol => vm.symbol_proto,
        HeapKind::TypedArray => vm.typed_array_proto,
        HeapKind::RegExp => vm.regexp_proto,
        HeapKind::Generator => match vm.heap.get(h) {
            Some(HeapObject::Generator(g)) if g.is_async => vm.async_generator_proto,
            _ => vm.generator_proto,
        },
        HeapKind::ArrayBuffer => vm.array_buffer_proto,
        HeapKind::SharedArrayBuffer => vm.shared_array_buffer_proto,
        HeapKind::DataView => vm.data_view_proto,
        HeapKind::WeakMap => vm.weak_map_proto,
        HeapKind::WeakSet => vm.weak_set_proto,
        HeapKind::WeakRef => vm.weak_ref_proto,
        HeapKind::FinalizationRegistry => vm.finalization_registry_proto,
        HeapKind::BigInt => vm.bigint_proto,
        HeapKind::Iterator => vm.iterator_proto,
        HeapKind::Function => match vm.heap.get(h) {
            Some(HeapObject::Function(f)) => f.proto.or(vm.function_proto).or(vm.object_proto),
            _ => vm.function_proto.or(vm.object_proto),
        },
        HeapKind::NativeFn => match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => vm
                .native_protos
                .get(&id.0)
                .copied()
                .or(vm.function_proto)
                .or(vm.object_proto),
            _ => vm.function_proto.or(vm.object_proto),
        },
        HeapKind::Proxy => vm.object_proto,
    }
}

fn obj_is(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = args.first().copied().unwrap_or_else(JsValue::undefined);
    let b = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let same = if let (Some(na), Some(nb)) = (a.as_number(), b.as_number()) {
        if na.is_nan() && nb.is_nan() {
            true
        } else {
            na.to_bits() == nb.to_bits()
        }
    } else {
        vm.strict_eq(a, b)
    };
    Ok(JsValue::from_bool(same))
}

fn obj_proto_get(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::null());
    };
    let proto = get_proto_handle(vm, h);
    Ok(proto.map_or_else(JsValue::null, JsValue::from_handle))
}

fn obj_proto_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let new_proto = args.first().copied().unwrap_or_else(JsValue::undefined);
    let target_proto = if new_proto.is_null() {
        None
    } else if let Some(ph) = new_proto.as_handle()
        && ph.kind() == HeapKind::Object
    {
        Some(ph)
    } else {
        return Ok(JsValue::undefined());
    };
    if let Some(p) = target_proto {
        vm.heap.mark_as_prototype(p);
    }
    if let Some(HeapObject::Object(o)) = vm.heap.get_mut(h) {
        o.proto = target_proto;
    }
    vm.bump_proto_epoch();
    Ok(JsValue::undefined())
}

pub(crate) fn install_math(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let math = vm.heap.alloc_object(Some(proto))?;
    let methods: [(&str, crate::vm::BuiltinFn); 34] = [
        ("floor", math_floor),
        ("ceil", math_ceil),
        ("round", math_round),
        ("trunc", math_trunc),
        ("sign", math_sign),
        ("abs", math_abs),
        ("min", math_min),
        ("max", math_max),
        ("sqrt", math_sqrt),
        ("cbrt", math_cbrt),
        ("pow", math_pow),
        ("exp", math_exp),
        ("expm1", math_expm1),
        ("log", math_log),
        ("log2", math_log2),
        ("log10", math_log10),
        ("log1p", math_log1p),
        ("sin", math_sin),
        ("cos", math_cos),
        ("tan", math_tan),
        ("asin", math_asin),
        ("acos", math_acos),
        ("atan", math_atan),
        ("atan2", math_atan2),
        ("sinh", math_sinh),
        ("cosh", math_cosh),
        ("tanh", math_tanh),
        ("clz32", math_clz32),
        ("imul", math_imul),
        ("fround", math_fround),
        ("f16round", math_f16round),
        ("hypot", math_hypot),
        ("random", math_random),
        ("acosh", |vm, _, a| {
            Ok(Vm::number_to_value(
                a.first()
                    .map(|v| vm.to_number(*v))
                    .unwrap_or(f64::NAN)
                    .acosh(),
            ))
        }),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        match name {
            "floor" => vm.tag_builtin(val, crate::ic::BuiltinId::MathFloor),
            "abs" => vm.tag_builtin(val, crate::ic::BuiltinId::MathAbs),
            "min" => vm.tag_builtin(val, crate::ic::BuiltinId::MathMin),
            "max" => vm.tag_builtin(val, crate::ic::BuiltinId::MathMax),
            "sqrt" => vm.tag_builtin(val, crate::ic::BuiltinId::MathSqrt),
            "sin" => vm.tag_builtin(val, crate::ic::BuiltinId::MathSin),
            "cos" => vm.tag_builtin(val, crate::ic::BuiltinId::MathCos),
            "imul" => vm.tag_builtin(val, crate::ic::BuiltinId::MathImul),
            _ => {}
        }
        let _ = vm.heap.set_property(math, name, val, &mut vm.shapes)?;
    }
    let asinh_fn = vm.alloc_builtin(|vm, _, a| {
        Ok(Vm::number_to_value(
            a.first()
                .map(|v| vm.to_number(*v))
                .unwrap_or(f64::NAN)
                .asinh(),
        ))
    })?;
    let atanh_fn = vm.alloc_builtin(|vm, _, a| {
        Ok(Vm::number_to_value(
            a.first()
                .map(|v| vm.to_number(*v))
                .unwrap_or(f64::NAN)
                .atanh(),
        ))
    })?;
    let _ = vm
        .heap
        .set_property(math, "asinh", asinh_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(math, "atanh", atanh_fn, &mut vm.shapes)?;

    let constants: [(&str, f64); 8] = [
        ("E", std::f64::consts::E),
        ("LN10", std::f64::consts::LN_10),
        ("LN2", std::f64::consts::LN_2),
        ("LOG10E", std::f64::consts::LOG10_E),
        ("LOG2E", std::f64::consts::LOG2_E),
        ("PI", std::f64::consts::PI),
        ("SQRT1_2", std::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", std::f64::consts::SQRT_2),
    ];
    for (name, c) in constants {
        let _ = vm
            .heap
            .set_property(math, name, JsValue::from_f64(c), &mut vm.shapes)?;
    }
    vm.globals.insert("Math".into(), JsValue::from_handle(math));
    Ok(())
}

pub(crate) fn install_console(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let console = vm.heap.alloc_object(Some(proto))?;
    let log = vm.alloc_builtin(|vm, _, args| console_emit(vm, ConsoleLevel::Log, args))?;
    let warn = vm.alloc_builtin(|vm, _, args| console_emit(vm, ConsoleLevel::Warn, args))?;
    let err = vm.alloc_builtin(|vm, _, args| console_emit(vm, ConsoleLevel::Error, args))?;
    let _ = vm.heap.set_property(console, "log", log, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(console, "warn", warn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(console, "error", err, &mut vm.shapes)?;
    vm.globals
        .insert("console".into(), JsValue::from_handle(console));
    Ok(())
}

fn console_emit(vm: &mut Vm, level: ConsoleLevel, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.console.len() >= crate::vm::MAX_CONSOLE_ENTRIES {
        return Ok(JsValue::undefined());
    }
    let message = args
        .iter()
        .map(|v| vm.format_value(*v))
        .collect::<Vec<_>>()
        .join(" ");
    vm.console.push(ConsoleEntry { level, message });
    Ok(JsValue::undefined())
}

fn obj_keys(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let keys = if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        crate::builtins::proxy_enumerable_own_keys(vm, h)?
    } else {
        vm.own_keys(target)
    };
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(vm.heap.alloc_string(k)?);
    }
    let h = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(h))
}

fn obj_values(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let mut vals = Vec::new();
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let keys = crate::builtins::proxy_enumerable_own_keys(vm, h)?;
            vals.reserve(keys.len());
            for k in keys {
                vals.push(vm.get_property(target, &k)?);
            }
        } else {
            let keys = vm.own_keys(target);
            vals.reserve(keys.len());
            for k in keys {
                let v = vm
                    .heap
                    .get_own_property(h, &k, &vm.shapes)
                    .unwrap_or_else(JsValue::undefined);
                vals.push(v);
            }
        }
    }
    let out = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(out))
}

fn obj_entries(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let mut pairs = Vec::new();
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let keys = crate::builtins::proxy_enumerable_own_keys(vm, h)?;
            pairs.reserve(keys.len());
            for k in keys {
                let v = vm.get_property(target, &k)?;
                let kv = vm.heap.alloc_string(k)?;
                let pair = vm.heap.alloc_array(vec![kv, v])?;
                pairs.push(JsValue::from_handle(pair));
            }
        } else {
            let keys = vm.own_keys(target);
            pairs.reserve(keys.len());
            for k in keys {
                let v = vm
                    .heap
                    .get_own_property(h, &k, &vm.shapes)
                    .unwrap_or_else(JsValue::undefined);
                let kv = vm.heap.alloc_string(k)?;
                let pair = vm.heap.alloc_array(vec![kv, v])?;
                pairs.push(JsValue::from_handle(pair));
            }
        }
    }
    let out = vm.heap.alloc_array(pairs)?;
    Ok(JsValue::from_handle(out))
}

fn has_inherited_accessor(vm: &Vm, start: Handle, key: &str) -> bool {
    let mut cur = match vm.heap.get(start) {
        Some(HeapObject::Object(o)) => o.proto,
        _ => None,
    };
    let mut guard = 0usize;
    while let Some(h) = cur {
        if guard > 64 {
            break;
        }
        guard += 1;
        if let Some(desc) = vm.heap.get_property_descriptor(h, key, &vm.shapes) {
            return matches!(desc.1.kind, PropertyKind::Accessor { .. });
        }
        cur = match vm.heap.get(h) {
            Some(HeapObject::Object(o)) => o.proto,
            _ => None,
        };
    }
    false
}

fn obj_assign(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = target.as_handle().filter(|h| is_object_like_handle(*h)) else {
        return Ok(target);
    };
    for src in args.iter().skip(1) {
        let Some(src_h) = src.as_handle().filter(|h| is_object_like_handle(*h)) else {
            continue;
        };
        let target_is_plain = {
            let op = vm.object_proto;
            match vm.heap.get(target_h) {
                Some(HeapObject::Object(tobj))
                    if tobj.dict.is_none()
                        && tobj.descriptors.is_none()
                        && tobj.extensible
                        && !tobj.is_prototype
                        && tobj.proto == op =>
                {
                    vm.is_virtual_alloc_proto_clean()
                        || op.is_some_and(|p| {
                            matches!(
                                vm.heap.get(p),
                                Some(HeapObject::Object(pobj))
                                    if pobj.descriptors.is_none()
                                        && pobj.dict.is_none()
                                        && pobj.proto.is_none()
                            )
                        })
                }
                _ => false,
            }
        };
        if target_is_plain
            && let Some((src_shape, src_len)) = match vm.heap.get(src_h) {
                Some(HeapObject::Object(sobj))
                    if sobj.dict.is_none() && sobj.descriptors.is_none() =>
                {
                    Some((sobj.shape, sobj.slot_len as usize))
                }
                _ => None,
            }
        {
            let target_is_empty = matches!(
                vm.heap.get(target_h),
                Some(HeapObject::Object(tobj)) if tobj.shape == ShapeId::ROOT
            );
            if target_is_empty {
                vm.heap.clone_object_slots_into(src_h, target_h, src_shape);
                continue;
            }
            for slot_idx in 0..src_len {
                let Some((key, val)) = (match vm.heap.get(src_h) {
                    Some(HeapObject::Object(sobj)) => {
                        let k = vm
                            .shapes
                            .keys(sobj.shape)
                            .get(slot_idx)
                            .map(|k| k.to_string());
                        let v = vm.heap.get_object_slot(src_h, slot_idx as u32);
                        k.zip(v)
                    }
                    _ => None,
                }) else {
                    break;
                };
                let _ = vm.heap.set_property(target_h, &key, val, &mut vm.shapes)?;
            }
            vm.heap.refresh_fast_meta(target_h);
            continue;
        }
        let keys = if src_h.kind() == HeapKind::Proxy {
            crate::builtins::proxy_enumerable_own_keys(vm, src_h)?
        } else {
            vm.own_keys(*src)
        };
        for k in keys {
            let v = vm.get_property(*src, &k)?;
            if target_h.kind() == HeapKind::Object
                && let Some(HeapObject::Object(tobj)) = vm.heap.get(target_h)
                && (!tobj.extensible || tobj.frozen)
                && vm.heap.get_own_property(target_h, &k, &vm.shapes).is_none()
                && !has_inherited_accessor(vm, target_h, &k)
            {
                return Err(EcmaError::TypeError(format!(
                    "Cannot add property {k}, object is not extensible"
                )));
            }
            vm.set_property(target, &k, v)?;
        }
    }
    Ok(target)
}

fn check_callable(val: JsValue, label: &str) -> EcmaResult<Option<JsValue>> {
    if val.is_undefined() {
        return Ok(None);
    }
    let is_fn = val
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn));
    if !is_fn {
        return Err(EcmaError::TypeError(format!("{label} must be a function")));
    }
    Ok(Some(val))
}

fn apply_define_property(
    vm: &mut Vm,
    target: Handle,
    key: &str,
    desc_val: JsValue,
) -> EcmaResult<()> {
    let Some(desc_h) = desc_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Object)
    else {
        return Err(EcmaError::TypeError(
            "Property description must be an object".into(),
        ));
    };

    let existing = vm.heap.get_property_descriptor(target, key, &vm.shapes);
    let own_get = vm.heap.get_own_property(desc_h, "get", &vm.shapes);
    let own_set = vm.heap.get_own_property(desc_h, "set", &vm.shapes);
    let own_value = vm.heap.get_own_property(desc_h, "value", &vm.shapes);
    let own_writable = vm.heap.get_own_property(desc_h, "writable", &vm.shapes);
    let own_enumerable = vm.heap.get_own_property(desc_h, "enumerable", &vm.shapes);
    let own_configurable = vm.heap.get_own_property(desc_h, "configurable", &vm.shapes);

    let is_accessor = own_get.is_some() || own_set.is_some();
    let has_data = own_value.is_some() || own_writable.is_some();
    if is_accessor && has_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor: cannot specify both accessors and value/writable".into(),
        ));
    }

    let base_attrs = existing
        .map(|(_, d)| d.attrs)
        .unwrap_or(PropertyAttributes::DEFAULT_DEFINE);
    let enumerable = own_enumerable
        .map(|v| vm.is_truthy(v))
        .unwrap_or(base_attrs.enumerable);
    let configurable = own_configurable
        .map(|v| vm.is_truthy(v))
        .unwrap_or(base_attrs.configurable);

    let existing_accessor = matches!(
        existing,
        Some((
            _,
            PropertyDescriptor {
                kind: PropertyKind::Accessor { .. },
                ..
            },
        ))
    );

    if is_accessor || (!has_data && existing_accessor) {
        let (prev_get, prev_set) = match existing {
            Some((
                _,
                PropertyDescriptor {
                    kind: PropertyKind::Accessor { getter, setter },
                    ..
                },
            )) => (getter, setter),
            _ => (None, None),
        };
        let getter = match own_get {
            Some(v) => check_callable(v, "Getter")?,
            None => prev_get,
        };
        let setter = match own_set {
            Some(v) => check_callable(v, "Setter")?,
            None => prev_set,
        };
        let desc = PropertyDescriptor::accessor(
            getter,
            setter,
            PropertyAttributes {
                writable: false,
                enumerable,
                configurable,
            },
        );
        let _ = vm
            .heap
            .define_property(target, key, JsValue::undefined(), desc, &mut vm.shapes)?;
    } else {
        let value = own_value
            .or_else(|| existing.map(|(v, _)| v))
            .unwrap_or_else(JsValue::undefined);
        let writable = own_writable
            .map(|v| vm.is_truthy(v))
            .unwrap_or(base_attrs.writable);
        let desc = PropertyDescriptor::data(PropertyAttributes {
            writable,
            enumerable,
            configurable,
        });
        let _ = vm
            .heap
            .define_property(target, key, value, desc, &mut vm.shapes)?;
    }
    if matches!(vm.heap.get(target), Some(HeapObject::Object(o)) if o.is_prototype) {
        vm.bump_proto_epoch();
    }
    Ok(())
}

fn resolve_define_target(
    vm: &mut Vm,
    target: JsValue,
    fn_name: &str,
) -> EcmaResult<Option<Handle>> {
    let Some(h) = target.as_handle() else {
        return Err(EcmaError::TypeError(format!(
            "{fn_name} called on non-object"
        )));
    };
    match h.kind() {
        HeapKind::Object => Ok(Some(h)),
        HeapKind::Function => {
            let existing = match vm.heap.get(h) {
                Some(HeapObject::Function(f)) => f.props,
                _ => None,
            };
            if let Some(bag) = existing {
                return Ok(Some(bag));
            }
            let bag = vm.heap.alloc_object(vm.object_proto)?;
            if let Some(HeapObject::Function(f)) = vm.heap.get_mut(h) {
                f.props = Some(bag);
            }
            Ok(Some(bag))
        }
        HeapKind::NativeFn => {
            let id = match vm.heap.get(h) {
                Some(HeapObject::NativeFn(id)) => id.0,
                _ => return Ok(None),
            };
            if let Some(&bag) = vm.native_props.get(&id) {
                return Ok(Some(bag));
            }
            let bag = vm.heap.alloc_object(vm.object_proto)?;
            vm.native_props.insert(id, bag);
            vm.bump_proto_epoch();
            Ok(Some(bag))
        }
        HeapKind::Proxy => {
            let inner = match vm.heap.get(h) {
                Some(HeapObject::Proxy(p)) => p.target,
                _ => JsValue::undefined(),
            };
            resolve_define_target(vm, inner, fn_name)
        }
        HeapKind::Array
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::RegExp
        | HeapKind::Promise
        | HeapKind::TypedArray
        | HeapKind::ArrayBuffer
        | HeapKind::DataView => Ok(None),
        _ => Err(EcmaError::TypeError(format!(
            "{fn_name} called on non-object"
        ))),
    }
}

fn obj_define_property(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key = vm
        .to_property_key(args.get(1).copied().unwrap_or_else(JsValue::undefined))
        .into_owned();
    let desc = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if let Some(target_h) = resolve_define_target(vm, target, "Object.defineProperty")? {
        apply_define_property(vm, target_h, &key, desc)?;
    }
    Ok(target)
}

fn build_property_descriptor(
    vm: &mut Vm,
    val: JsValue,
    desc: PropertyDescriptor,
) -> EcmaResult<JsValue> {
    let out = vm.heap.alloc_object(vm.object_proto)?;
    match desc.kind {
        PropertyKind::Data => {
            let _ = vm.heap.set_property(out, "value", val, &mut vm.shapes)?;
            let _ = vm.heap.set_property(
                out,
                "writable",
                JsValue::from_bool(desc.attrs.writable),
                &mut vm.shapes,
            )?;
        }
        PropertyKind::Accessor { getter, setter } => {
            let _ = vm.heap.set_property(
                out,
                "get",
                getter.unwrap_or_else(JsValue::undefined),
                &mut vm.shapes,
            )?;
            let _ = vm.heap.set_property(
                out,
                "set",
                setter.unwrap_or_else(JsValue::undefined),
                &mut vm.shapes,
            )?;
        }
    }
    let _ = vm.heap.set_property(
        out,
        "enumerable",
        JsValue::from_bool(desc.attrs.enumerable),
        &mut vm.shapes,
    )?;
    let _ = vm.heap.set_property(
        out,
        "configurable",
        JsValue::from_bool(desc.attrs.configurable),
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(out))
}

fn all_own_string_keys(vm: &Vm, target: JsValue) -> Vec<String> {
    let Some(h) = target.as_handle() else {
        return Vec::new();
    };
    match vm.heap.get(h) {
        Some(HeapObject::Object(o)) => {
            if let Some(dict) = o.dict.as_ref() {
                dict.entries
                    .iter()
                    .map(|(k, _, _)| k)
                    .filter(|k| !Vm::is_symbol_key(k))
                    .cloned()
                    .collect()
            } else {
                vm.shapes
                    .keys(o.shape)
                    .iter()
                    .filter(|k| !Vm::is_symbol_key(k))
                    .map(|k| k.to_string())
                    .collect()
            }
        }
        Some(HeapObject::Array(a)) => {
            let mut keys: Vec<String> = (0..a.len()).map(|i| i.to_string()).collect();
            keys.push("length".into());
            keys
        }
        Some(HeapObject::String(_)) => {
            let count = target
                .as_handle()
                .and_then(|h| vm.heap.get_string(h))
                .map_or(0, |s| s.chars().count());
            let mut keys: Vec<String> = (0..count).map(|i| i.to_string()).collect();
            keys.push("length".into());
            keys
        }
        Some(HeapObject::TypedArray(ta)) => (0..ta.length).map(|i| i.to_string()).collect(),
        Some(HeapObject::RegExp(_)) => vec!["lastIndex".into()],
        Some(HeapObject::Function(f)) => {
            let mut keys = f
                .props
                .and_then(|p| match vm.heap.get(p) {
                    Some(HeapObject::Object(o)) => {
                        if let Some(dict) = o.dict.as_ref() {
                            Some(
                                dict.entries
                                    .iter()
                                    .map(|(k, _, _)| k)
                                    .filter(|k| !Vm::is_symbol_key(k))
                                    .cloned()
                                    .collect::<Vec<_>>(),
                            )
                        } else {
                            Some(
                                vm.shapes
                                    .keys(o.shape)
                                    .iter()
                                    .filter(|k| !Vm::is_symbol_key(k))
                                    .map(|k| k.to_string())
                                    .collect::<Vec<_>>(),
                            )
                        }
                    }
                    _ => None,
                })
                .unwrap_or_default();
            if !keys.iter().any(|k| k == "prototype") {
                keys.push("prototype".into());
            }
            keys
        }
        Some(HeapObject::NativeFn(id)) => {
            if matches!(
                vm.natives.get(id.0 as usize),
                Some(crate::vm::NativeCallable::HostCtor { .. })
            ) {
                vec!["prototype".into()]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

fn get_own_descriptor_for(
    vm: &mut Vm,
    target_h: Handle,
    key: &str,
    depth: usize,
) -> EcmaResult<Option<(JsValue, PropertyDescriptor)>> {
    if depth > 8 {
        return Ok(None);
    }
    match target_h.kind() {
        HeapKind::Object => Ok(vm.heap.get_property_descriptor(target_h, key, &vm.shapes)),
        HeapKind::Array => {
            if key == "length" {
                let len = match vm.heap.get(target_h) {
                    Some(HeapObject::Array(a)) => a.len(),
                    _ => 0,
                };
                return Ok(Some((
                    Vm::number_to_value(len as f64),
                    PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
                )));
            }
            if let Ok(idx) = key.parse::<usize>()
                && let Some(HeapObject::Array(a)) = vm.heap.get(target_h)
            {
                let Some(&elem) = a.get(idx) else {
                    return Ok(None);
                };
                if elem.is_empty() {
                    return Ok(None);
                }
                return Ok(Some((
                    elem,
                    PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                )));
            }
            if let Some(entry) = vm.array_props.get(&target_h).copied() {
                return Ok(match entry {
                    crate::vm::ArrayPropBag::Obj(bag) => {
                        vm.heap.get_property_descriptor(bag, key, &vm.shapes)
                    }
                    crate::vm::ArrayPropBag::RegExpMatch {
                        index,
                        input,
                        groups,
                    } => {
                        crate::vm::ArrayPropBag::regexp_prop(index, input, groups, key).map(|val| {
                            (
                                val,
                                PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                            )
                        })
                    }
                });
            }
            Ok(None)
        }
        HeapKind::Function => {
            let (props, proto_id) = match vm.heap.get(target_h) {
                Some(HeapObject::Function(f)) => (f.props, f.proto_id),
                _ => return Ok(None),
            };
            if let Some(bag) = props
                && let Some(found) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Ok(Some(found));
            }
            match key {
                "name" => {
                    let fn_name = vm
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.name.clone())
                        .unwrap_or_default();
                    let val = vm.heap.alloc_string(fn_name)?;
                    Ok(Some((
                        val,
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "length" => {
                    let arity = vm
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.param_count);
                    Ok(Some((
                        JsValue::from_int(i32::from(arity)),
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "prototype" => {
                    let prototype = vm.ensure_fn_prototype(target_h)?;
                    Ok(prototype.map(|p| {
                        (
                            JsValue::from_handle(p),
                            PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
                        )
                    }))
                }
                _ => Ok(None),
            }
        }
        HeapKind::NativeFn => {
            let Some(nid) = (match vm.heap.get(target_h) {
                Some(HeapObject::NativeFn(id)) => Some(id.0),
                _ => None,
            }) else {
                return Ok(None);
            };
            if let Some(bag) = vm.native_props.get(&nid).copied()
                && let Some(found) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Ok(Some(found));
            }
            match key {
                "name" => {
                    let val = vm.heap.alloc_string("")?;
                    Ok(Some((
                        val,
                        PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                    )))
                }
                "length" => Ok(Some((
                    JsValue::from_int(0),
                    PropertyDescriptor::data(PropertyAttributes::new(false, false, true)),
                ))),
                "prototype" => match vm.natives.get(nid as usize) {
                    Some(crate::vm::NativeCallable::HostCtor { prototype, .. }) => Ok(Some((
                        JsValue::from_handle(*prototype),
                        PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
                    ))),
                    _ => Ok(None),
                },
                _ => Ok(None),
            }
        }
        HeapKind::String => {
            let Some(s) = vm
                .heap
                .get_string(target_h)
                .map(std::borrow::Cow::into_owned)
            else {
                return Ok(None);
            };
            if key == "length" {
                let len = s.chars().count();
                return Ok(Some((
                    JsValue::from_int(len as i32),
                    PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
                )));
            }
            if let Ok(idx) = key.parse::<usize>()
                && let Some(ch) = s.chars().nth(idx)
            {
                let val = vm.heap.alloc_string(ch.to_string())?;
                return Ok(Some((
                    val,
                    PropertyDescriptor::data(PropertyAttributes::new(false, true, false)),
                )));
            }
            Ok(None)
        }
        HeapKind::Proxy => {
            let inner = match vm.heap.get(target_h) {
                Some(HeapObject::Proxy(p)) => p.target,
                _ => return Ok(None),
            };
            let Some(inner_h) = inner.as_handle() else {
                return Ok(None);
            };
            get_own_descriptor_for(vm, inner_h, key, depth + 1)
        }
        _ => Ok(None),
    }
}

fn obj_get_own_property_descriptor(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = target.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let key_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if target_h.kind() == HeapKind::Proxy {
        let key_arg = if key_val
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::String | HeapKind::Symbol))
        {
            key_val
        } else {
            let s = vm.to_property_key(key_val).into_owned();
            vm.heap.alloc_string(s)?
        };
        return crate::builtins::proxy_get_own_descriptor(vm, target_h, key_arg);
    }
    let key = vm.to_property_key(key_val).into_owned();
    let Some((val, desc)) = get_own_descriptor_for(vm, target_h, &key, 0)? else {
        return Ok(JsValue::undefined());
    };
    build_property_descriptor(vm, val, desc)
}

fn obj_get_own_property_descriptors(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let out = vm.heap.alloc_object(vm.object_proto)?;
    let Some(target_h) = target.as_handle() else {
        return Ok(JsValue::from_handle(out));
    };
    match target_h.kind() {
        HeapKind::Object => {
            for key in all_own_string_keys(vm, target) {
                if let Some((val, desc)) =
                    vm.heap.get_property_descriptor(target_h, &key, &vm.shapes)
                {
                    let desc_obj = build_property_descriptor(vm, val, desc)?;
                    let _ = vm.heap.set_property(out, &key, desc_obj, &mut vm.shapes)?;
                }
            }
        }
        HeapKind::Array => {
            let items = match vm.heap.get(target_h) {
                Some(HeapObject::Array(a)) => a.clone(),
                _ => Vec::new(),
            };
            let len = items.len();
            for (i, val) in items.into_iter().enumerate() {
                let desc_obj = build_property_descriptor(
                    vm,
                    val,
                    PropertyDescriptor::data(PropertyAttributes::new(true, true, true)),
                )?;
                let _ = vm
                    .heap
                    .set_property(out, &i.to_string(), desc_obj, &mut vm.shapes)?;
            }
            let len_desc = build_property_descriptor(
                vm,
                Vm::number_to_value(len as f64),
                PropertyDescriptor::data(PropertyAttributes::new(true, false, false)),
            )?;
            let _ = vm
                .heap
                .set_property(out, "length", len_desc, &mut vm.shapes)?;
        }
        HeapKind::Proxy => {
            for key in crate::builtins::proxy_own_keys(vm, target_h)? {
                if Vm::is_symbol_key(&key) {
                    continue;
                }
                let key_val = vm.heap.alloc_string(key.clone())?;
                let desc_obj = crate::builtins::proxy_get_own_descriptor(vm, target_h, key_val)?;
                if desc_obj.as_handle().is_some_and(is_object_like_handle) {
                    let _ = vm.heap.set_property(out, &key, desc_obj, &mut vm.shapes)?;
                }
            }
        }
        _ => {}
    }
    Ok(JsValue::from_handle(out))
}

fn obj_get_own_property_names(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let keys = if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        crate::builtins::proxy_own_keys(vm, h)?
    } else {
        all_own_string_keys(vm, target)
    };
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(vm.heap.alloc_string(k)?);
    }
    let out = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(out))
}

fn obj_get_own_property_symbols(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let out = vm.heap.alloc_array(Vec::new())?;
    Ok(JsValue::from_handle(out))
}

fn obj_define_properties(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let target_h = resolve_define_target(vm, target, "Object.defineProperties")?;
    let props = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if props.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let (Some(target_h), Some(props_h)) = (
        target_h,
        props.as_handle().filter(|h| h.kind() == HeapKind::Object),
    ) {
        let keys = vm.own_keys(props);
        for key in keys {
            if let Some(desc_val) = vm.heap.get_own_property(props_h, &key, &vm.shapes) {
                apply_define_property(vm, target_h, &key, desc_val)?;
            }
        }
    }
    Ok(target)
}

fn obj_from_entries(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let iterable = args.first().copied().unwrap_or_else(JsValue::undefined);
    if iterable.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let items = crate::builtins::iterator::collect_iterable(vm, iterable)?;
    let out = vm.heap.alloc_object(vm.object_proto)?;
    for entry in items {
        let Some(eh) = entry.as_handle() else {
            return Err(EcmaError::TypeError(
                "Iterator value is not an entry object".into(),
            ));
        };
        let (k, v) = match vm.heap.get(eh) {
            Some(HeapObject::Array(a)) => (
                a.first().copied().unwrap_or_else(JsValue::undefined),
                a.get(1).copied().unwrap_or_else(JsValue::undefined),
            ),
            Some(HeapObject::Object(_)) => (
                vm.heap
                    .get_own_property(eh, "0", &vm.shapes)
                    .unwrap_or_else(JsValue::undefined),
                vm.heap
                    .get_own_property(eh, "1", &vm.shapes)
                    .unwrap_or_else(JsValue::undefined),
            ),
            _ => {
                return Err(EcmaError::TypeError(
                    "Iterator value is not an entry object".into(),
                ));
            }
        };
        let key_str = vm.to_property_key(k).into_owned();
        let _ = vm.heap.set_property(out, &key_str, v, &mut vm.shapes)?;
    }
    Ok(JsValue::from_handle(out))
}

fn existing_prop_bag(vm: &Vm, h: Handle) -> Option<Handle> {
    match h.kind() {
        HeapKind::Object => Some(h),
        HeapKind::Array => match vm.array_props.get(&h).copied() {
            Some(crate::vm::ArrayPropBag::Obj(bag)) => Some(bag),
            Some(crate::vm::ArrayPropBag::RegExpMatch { .. }) | None => None,
        },
        HeapKind::Function => match vm.heap.get(h) {
            Some(HeapObject::Function(f)) => f.props,
            _ => None,
        },
        HeapKind::NativeFn => match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => vm.native_props.get(&id.0).copied(),
            _ => None,
        },
        _ => None,
    }
}

/// Implements ECMA-262 §7.2.5 `IsExtensible(O)` for all JS value kinds.
pub(crate) fn is_extensible_value(vm: &mut Vm, val: JsValue) -> EcmaResult<bool> {
    let Some(h) = val.as_handle() else {
        return Ok(false);
    };
    match h.kind() {
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt => Ok(false),
        HeapKind::Proxy => crate::builtins::proxy_is_extensible(vm, h),
        HeapKind::Object => Ok(vm.heap.is_extensible(h)),
        HeapKind::Array | HeapKind::Function | HeapKind::NativeFn => {
            Ok(existing_prop_bag(vm, h).is_none_or(|bag| vm.heap.is_extensible(bag)))
        }
        HeapKind::Promise
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::ArrayBuffer
        | HeapKind::TypedArray
        | HeapKind::RegExp
        | HeapKind::Generator
        | HeapKind::WeakMap
        | HeapKind::WeakSet
        | HeapKind::WeakRef
        | HeapKind::FinalizationRegistry
        | HeapKind::DataView
        | HeapKind::SharedArrayBuffer
        | HeapKind::Iterator => Ok(true),
    }
}

fn obj_seal(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle() {
        match th.kind() {
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_prevent_extensions(vm, th)?;
                if !ok {
                    return Err(EcmaError::TypeError("Cannot seal proxy".into()));
                }
            }
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn => {
                let bag = vm.resolve_prop_target(th)?;
                let slot_count = match vm.heap.get(bag) {
                    Some(HeapObject::Object(o)) => {
                        if o.dict.is_some() {
                            0
                        } else {
                            vm.shapes.get(o.shape).map_or(0, |s| s.slot_count())
                        }
                    }
                    _ => 0,
                };
                if let Some(HeapObject::Object(o)) = vm.heap.get_mut(bag) {
                    o.extensible = false;
                    if let Some(dict) = o.dict.as_mut() {
                        for (_, _, desc_opt) in &mut dict.entries {
                            let entry =
                                desc_opt.get_or_insert_with(PropertyDescriptor::data_default);
                            entry.attrs.configurable = false;
                        }
                    } else if slot_count > 0 {
                        let descs = o
                            .descriptors
                            .get_or_insert_with(|| Box::new(crate::fxhash::FxHashMap::default()));
                        for slot in 0..slot_count as u32 {
                            let entry = descs
                                .entry(slot)
                                .or_insert_with(PropertyDescriptor::data_default);
                            entry.attrs.configurable = false;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(target)
}

fn obj_prevent_extensions(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle() {
        match th.kind() {
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_prevent_extensions(vm, th)?;
                if !ok {
                    return Err(EcmaError::TypeError(
                        "Cannot prevent extensions on proxy".into(),
                    ));
                }
            }
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn => {
                let bag = vm.resolve_prop_target(th)?;
                vm.heap.prevent_extensions(bag);
            }
            _ => {}
        }
    }
    Ok(target)
}

fn obj_is_extensible(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let extensible = is_extensible_value(vm, target)?;
    Ok(JsValue::from_bool(extensible))
}

fn obj_is_sealed(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(th) = target.as_handle() else {
        return Ok(JsValue::from_bool(true));
    };
    if matches!(
        th.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(JsValue::from_bool(true));
    }
    if th.kind() == HeapKind::Proxy {
        return Ok(JsValue::from_bool(!crate::builtins::proxy_is_extensible(
            vm, th,
        )?));
    }
    let sealed = match existing_prop_bag(vm, th).and_then(|bag| vm.heap.get(bag)) {
        Some(HeapObject::Object(o)) => {
            if o.frozen {
                true
            } else if o.extensible {
                false
            } else if let Some(dict) = o.dict.as_ref() {
                dict.entries
                    .iter()
                    .all(|(_, _, desc_opt)| desc_opt.is_some_and(|desc| !desc.attrs.configurable))
            } else {
                let slot_count = vm.shapes.get(o.shape).map_or(0, |s| s.slot_count());
                (0..slot_count as u32).all(|slot| {
                    o.descriptors
                        .as_ref()
                        .and_then(|d| d.get(&slot))
                        .is_some_and(|desc| !desc.attrs.configurable)
                })
            }
        }
        _ => false,
    };
    Ok(JsValue::from_bool(sealed))
}

fn obj_is_frozen(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(th) = target.as_handle() else {
        return Ok(JsValue::from_bool(true));
    };
    if matches!(
        th.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(JsValue::from_bool(true));
    }
    if th.kind() == HeapKind::Proxy {
        return Ok(JsValue::from_bool(!crate::builtins::proxy_is_extensible(
            vm, th,
        )?));
    }
    let frozen = match existing_prop_bag(vm, th).and_then(|bag| vm.heap.get(bag)) {
        Some(HeapObject::Object(o)) => {
            if o.frozen {
                true
            } else if o.extensible {
                false
            } else if let Some(dict) = o.dict.as_ref() {
                dict.entries.iter().all(|(_, _, desc_opt)| {
                    desc_opt.is_some_and(|desc| {
                        !desc.attrs.configurable
                            && (!matches!(desc.kind, PropertyKind::Data) || !desc.attrs.writable)
                    })
                })
            } else {
                let slot_count = vm.shapes.get(o.shape).map_or(0, |s| s.slot_count());
                (0..slot_count as u32).all(|slot| {
                    o.descriptors
                        .as_ref()
                        .and_then(|d| d.get(&slot))
                        .is_some_and(|desc| {
                            !desc.attrs.configurable
                                && (!matches!(desc.kind, PropertyKind::Data)
                                    || !desc.attrs.writable)
                        })
                })
            }
        }
        _ => false,
    };
    Ok(JsValue::from_bool(frozen))
}

fn is_object_like_handle(h: Handle) -> bool {
    !matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    )
}

fn validate_proto_arg(proto_val: JsValue) -> EcmaResult<Option<Handle>> {
    if proto_val.is_null() {
        return Ok(None);
    }
    if let Some(h) = proto_val.as_handle().filter(|h| is_object_like_handle(*h)) {
        return Ok(Some(h));
    }
    Err(EcmaError::TypeError(
        "Object prototype may only be an Object or null".into(),
    ))
}

fn obj_create(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let proto_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let proto = validate_proto_arg(proto_val)?;
    if let Some(p) = proto {
        vm.heap.mark_as_prototype(p);
    }
    let obj = vm.heap.alloc_object(proto)?;
    if let Some(props) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        let Some(props_h) = props.as_handle().filter(|h| is_object_like_handle(*h)) else {
            return Err(EcmaError::TypeError(
                "Properties argument must be an object".into(),
            ));
        };
        let keys = vm.own_keys(props);
        for key in keys {
            let desc_val = if props_h.kind() == HeapKind::Object {
                vm.heap.get_own_property(props_h, &key, &vm.shapes)
            } else {
                Some(vm.get_property(props, &key)?)
            };
            if let Some(desc_val) = desc_val {
                apply_define_property(vm, obj, &key, desc_val)?;
            }
        }
    }
    Ok(JsValue::from_handle(obj))
}

fn obj_get_prototype_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let Some(h) = target.as_handle() else {
        return Ok(JsValue::null());
    };
    let proto = get_proto_handle(vm, h);
    Ok(proto.map_or_else(JsValue::null, JsValue::from_handle))
}

fn obj_set_prototype_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Object.setPrototypeOf called on null or undefined".into(),
        ));
    }
    let proto_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let proto = validate_proto_arg(proto_val)?;
    if let Some(th) = target.as_handle() {
        let current = match vm.heap.get(th) {
            Some(HeapObject::Object(o)) => Some((o.proto, o.frozen)),
            Some(HeapObject::Function(f)) => Some((f.proto, false)),
            Some(HeapObject::NativeFn(id)) => Some((vm.native_protos.get(&id.0).copied(), false)),
            _ => None,
        };
        if let Some((cur_proto, frozen)) = current {
            if cur_proto == proto {
                return Ok(target);
            }
            if frozen {
                return Err(EcmaError::TypeError(
                    "Cannot change prototype of frozen object".into(),
                ));
            }
            let mut walk = proto;
            let mut guard = 0usize;
            while let Some(p) = walk {
                if p == th {
                    return Err(EcmaError::TypeError("Cyclic __proto__ value".into()));
                }
                if guard > 64 {
                    break;
                }
                guard += 1;
                walk = match vm.heap.get(p) {
                    Some(HeapObject::Object(o)) => o.proto,
                    Some(HeapObject::Function(f)) => f.proto,
                    Some(HeapObject::NativeFn(id)) => vm.native_protos.get(&id.0).copied(),
                    _ => None,
                };
            }
            if let Some(p) = proto {
                vm.heap.mark_as_prototype(p);
            }
            vm.bump_proto_epoch();
            match vm.heap.get_mut(th) {
                Some(HeapObject::Object(o)) => {
                    o.proto = proto;
                }
                Some(HeapObject::Function(f)) => {
                    f.proto = proto;
                }
                Some(HeapObject::NativeFn(id)) => {
                    let nid = id.0;
                    if let Some(p) = proto {
                        vm.native_protos.insert(nid, p);
                    } else {
                        vm.native_protos.remove(&nid);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(target)
}

fn obj_freeze(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle() {
        match th.kind() {
            HeapKind::Proxy => {
                let ok = crate::builtins::proxy_prevent_extensions(vm, th)?;
                if !ok {
                    return Err(EcmaError::TypeError("Cannot freeze proxy".into()));
                }
            }
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn => {
                let bag = vm.resolve_prop_target(th)?;
                vm.heap.freeze_object(bag, &vm.shapes)?;
            }
            _ => {}
        }
    }
    Ok(target)
}

fn obj_has_own(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    has_own_impl(vm, target, key_val)
}

fn has_own_impl(vm: &mut Vm, target: JsValue, key_val: JsValue) -> EcmaResult<JsValue> {
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let key = vm.to_property_key(key_val);
    let Some(h) = target.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let has = match h.kind() {
        HeapKind::Object => vm.heap.get_own_property(h, &key, &vm.shapes).is_some(),
        HeapKind::Array => {
            if key == "length" {
                true
            } else if let Ok(idx) = key.parse::<usize>()
                && let Some(HeapObject::Array(a)) = vm.heap.get(h)
            {
                idx < a.len() && !a[idx].is_empty()
            } else {
                vm.array_props
                    .get(&h)
                    .copied()
                    .is_some_and(|entry| match entry {
                        crate::vm::ArrayPropBag::Obj(bag) => {
                            vm.heap.get_own_property(bag, &key, &vm.shapes).is_some()
                        }
                        crate::vm::ArrayPropBag::RegExpMatch { .. } => {
                            matches!(key.as_ref(), "index" | "input" | "groups")
                        }
                    })
            }
        }
        HeapKind::String => key == "length",
        HeapKind::TypedArray => {
            if key == "length" || key == "byteLength" || key == "buffer" {
                true
            } else if let Ok(idx) = key.parse::<usize>()
                && let Some(HeapObject::TypedArray(ta)) = vm.heap.get(h)
            {
                idx < ta.length
            } else {
                false
            }
        }
        HeapKind::RegExp => matches!(
            key.as_ref(),
            "source" | "flags" | "ignoreCase" | "multiline" | "dotAll" | "global" | "lastIndex"
        ),
        HeapKind::Symbol => key == "description",
        HeapKind::ArrayBuffer => key == "byteLength",
        HeapKind::Generator => false,
        HeapKind::Function => {
            key == "prototype"
                || match vm.heap.get(h) {
                    Some(HeapObject::Function(f)) => f
                        .props
                        .is_some_and(|p| vm.heap.get_own_property(p, &key, &vm.shapes).is_some()),
                    _ => false,
                }
        }
        HeapKind::NativeFn => match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => {
                (key == "prototype"
                    && matches!(
                        vm.natives.get(id.0 as usize),
                        Some(crate::vm::NativeCallable::HostCtor { .. })
                    ))
                    || vm.native_props.get(&id.0).is_some_and(|bag| {
                        vm.heap.get_own_property(*bag, &key, &vm.shapes).is_some()
                    })
            }
            _ => false,
        },
        HeapKind::Map | HeapKind::Set => key == "size",
        HeapKind::Proxy => {
            let key_owned = key.into_owned();
            let key_val = vm.heap.alloc_string(key_owned)?;
            let desc = crate::builtins::proxy_get_own_descriptor(vm, h, key_val)?;
            !desc.is_undefined()
        }
        HeapKind::Promise
        | HeapKind::WeakMap
        | HeapKind::WeakSet
        | HeapKind::WeakRef
        | HeapKind::FinalizationRegistry
        | HeapKind::BigInt
        | HeapKind::DataView
        | HeapKind::SharedArrayBuffer
        | HeapKind::Iterator => false,
    };
    Ok(JsValue::from_bool(has))
}

fn math_floor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.floor()))
}

fn math_ceil(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.ceil()))
}

fn math_round(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.round()))
}

fn math_abs(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.abs()))
}

fn math_sqrt(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.sqrt()))
}

fn math_pow(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    let b = args.get(1).map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(a.powf(b)))
}

fn math_min(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut best = f64::INFINITY;
    for a in args {
        let n = vm.to_number(*a);
        if n.is_nan() {
            return Ok(JsValue::from_f64(f64::NAN));
        }
        if n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative()) {
            best = n;
        }
    }
    Ok(Vm::number_to_value(best))
}

fn math_max(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut best = f64::NEG_INFINITY;
    for a in args {
        let n = vm.to_number(*a);
        if n.is_nan() {
            return Ok(JsValue::from_f64(f64::NAN));
        }
        if n > best || (n == 0.0 && best == 0.0 && best.is_sign_negative()) {
            best = n;
        }
    }
    Ok(Vm::number_to_value(best))
}

fn math_trunc(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.trunc()))
}

fn math_sign(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    let r = if n.is_nan() || n == 0.0 {
        n
    } else if n > 0.0 {
        1.0
    } else {
        -1.0
    };
    Ok(Vm::number_to_value(r))
}

fn math_cbrt(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.cbrt()))
}

fn math_exp(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.exp()))
}

fn math_expm1(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.exp_m1()))
}

fn math_log(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.ln()))
}

fn math_log2(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.log2()))
}

fn math_log10(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.log10()))
}

fn math_log1p(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.ln_1p()))
}

fn math_sin(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.sin()))
}

fn math_cos(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.cos()))
}

fn math_tan(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.tan()))
}

fn math_asin(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.asin()))
}

fn math_acos(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.acos()))
}

fn math_atan(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.atan()))
}

fn math_atan2(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let y = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    let x = args.get(1).map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(y.atan2(x)))
}

fn math_sinh(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.sinh()))
}

fn math_cosh(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.cosh()))
}

fn math_tanh(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(n.tanh()))
}

fn math_clz32(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let u = if !n.is_finite() || n == 0.0 {
        0u32
    } else {
        n.trunc().rem_euclid(4_294_967_296.0) as u32
    };
    Ok(JsValue::from_int(u.leading_zeros() as i32))
}

fn math_imul(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = args.first().map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let b = args.get(1).map(|v| vm.to_number(*v)).unwrap_or(0.0);
    let ia = if !a.is_finite() || a == 0.0 {
        0i32
    } else {
        (a.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
    };
    let ib = if !b.is_finite() || b == 0.0 {
        0i32
    } else {
        (b.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
    };
    Ok(JsValue::from_int(ia.wrapping_mul(ib)))
}

fn math_fround(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    Ok(Vm::number_to_value(f64::from(n as f32)))
}

fn math_f16round(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = args.first().map(|v| vm.to_number(*v)).unwrap_or(f64::NAN);
    let bits = crate::builtins::typed_array::f64_to_f16(n);
    Ok(Vm::number_to_value(
        crate::builtins::typed_array::f16_to_f64(bits),
    ))
}

fn math_hypot(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut sum = 0.0f64;
    let mut has_inf = false;
    let mut has_nan = false;
    for a in args {
        let n = vm.to_number(*a);
        if n.is_infinite() {
            has_inf = true;
        } else if n.is_nan() {
            has_nan = true;
        } else {
            sum = sum.hypot(n);
        }
    }
    if has_inf {
        Ok(JsValue::from_f64(f64::INFINITY))
    } else if has_nan {
        Ok(JsValue::from_f64(f64::NAN))
    } else {
        Ok(Vm::number_to_value(sum))
    }
}

fn math_random(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STATE: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);
    let prev = STATE.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    let mut z = prev;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z = z ^ (z >> 31);
    let frac = (z >> 11) as f64 / ((1u64 << 53) as f64);
    Ok(JsValue::from_f64(frac))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    #[test]
    fn object_get_own_property_names_includes_non_enumerable() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const o = { a: 1 };
                Object.defineProperty(o, "hidden", { value: 2, enumerable: false });
                const names = Object.getOwnPropertyNames(o);
                names.length === 2 && names.includes("a") && names.includes("hidden");
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn object_from_entries_and_define_properties_and_descriptors() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const obj = Object.fromEntries([["x", 10], ["y", 20]]);
                Object.defineProperties(obj, {
                    z: { value: 30, writable: false, enumerable: false, configurable: true }
                });
                const descs = Object.getOwnPropertyDescriptors(obj);
                obj.x === 10
                    && obj.y === 20
                    && obj.z === 30
                    && descs.x.value === 10
                    && descs.z.writable === false
                    && descs.z.enumerable === false
                    && descs.z.configurable === true;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn object_prototype_methods_and_constructor_prototypes() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                Object.prototype.hasOwnProperty.call({ a: 1 }, "a") === true
                    && Object.prototype.toString.call([]) === "[object Array]"
                    && Object.prototype.toString.call(null) === "[object Null]"
                    && typeof Function.prototype.call === "function"
                    && typeof Promise.prototype.then === "function"
                    && typeof RegExp.prototype.test === "function";
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn is_extensible_and_prevent_extensions_all_object_kinds() {
        let mut realm = Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                const a = [];
                const fnVal = () => {};
                const pArr = new Proxy([], {});
                const before =
                    Object.isExtensible({}) === true
                    && Object.isExtensible(a) === true
                    && Object.isExtensible(new Map()) === true
                    && Object.isExtensible(new Set()) === true
                    && Object.isExtensible(fnVal) === true
                    && Object.isExtensible(pArr) === true
                    && Reflect.isExtensible(a) === true
                    && Reflect.isExtensible(pArr) === true
                    && Object.isExtensible(42) === false
                    && Object.isExtensible("abc") === false
                    && Object.isExtensible(null) === false
                    && Object.isExtensible(undefined) === false;
                Object.preventExtensions(a);
                Object.preventExtensions(fnVal);
                const after =
                    Object.isExtensible(a) === false
                    && Reflect.isExtensible(a) === false
                    && Object.isExtensible(fnVal) === false
                    && Object.isExtensible(new Proxy(a, {})) === false;
                const f = [];
                Object.freeze(f);
                const frozenOk =
                    Object.isExtensible(f) === false
                    && Object.isFrozen(f) === true
                    && Object.isSealed(f) === true;
                before && after && frozenOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn dict_mode_handles_many_dynamic_objects_and_descriptors() {
        let mut realm = crate::Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                const objs = [];
                for (let i = 0; i < 200; i++) {
                    const o = {};
                    for (let j = 0; j < 200; j++) {
                        o["k_" + i + "_" + j] = { v: i * 1000 + j };
                    }
                    objs.push(o);
                }
                const sample = objs[42];
                const keys = Object.keys(sample);
                const orderOk =
                    keys.length === 200
                    && keys[0] === "k_42_0"
                    && keys[199] === "k_42_199"
                    && sample.k_42_150.v === 42150;

                const deleted = delete sample.k_42_10;
                const deleteOk =
                    deleted === true
                    && !("k_42_10" in sample)
                    && Object.keys(sample).length === 199
                    && Object.keys(sample)[9] === "k_42_9"
                    && Object.keys(sample)[10] === "k_42_11";

                const d0 = Object.getOwnPropertyDescriptor(sample, "k_42_0");
                const descOk =
                    d0.value.v === 42000
                    && d0.writable === true
                    && d0.enumerable === true
                    && d0.configurable === true;

                let backing = 7;
                Object.defineProperty(sample, "dyn", {
                    get() { return backing * 2; },
                    set(v) { backing = v; },
                    enumerable: true,
                    configurable: true,
                });
                sample.dyn = 21;
                const accOk = sample.dyn === 42;

                Object.freeze(sample);
                sample.k_42_0 = 999;
                sample.extra = 1;
                const freezeOk =
                    Object.isFrozen(sample) === true
                    && Object.isSealed(sample) === true
                    && sample.k_42_0.v === 42000
                    && !("extra" in sample);

                orderOk && deleteOk && descOk && accOk && freezeOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
        let _ = realm.collect_garbage();
        let after_gc = realm
            .eval("objs[42].k_42_150.v === 42150 && objs[199].k_199_199.v === 199199")
            .expect("eval after gc");
        assert_eq!(after_gc.as_bool(), Some(true));
    }

    #[test]
    fn proxy_enumerable_own_properties_uses_get_own_property_descriptor_trap() {
        let mut realm = crate::Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                const target = { a: 1, b: 2, c: 3 };
                const p = new Proxy(target, {
                    ownKeys() {
                        return ["a", "b", "c"];
                    },
                    getOwnPropertyDescriptor(_, k) {
                        if (k === "b") {
                            return { enumerable: false, configurable: true, value: 2 };
                        }
                        return { enumerable: true, configurable: true, value: target[k] };
                    },
                });
                const keys = Object.keys(p);
                const entries = Object.entries(p);
                const assigned = Object.assign({}, p);
                const descB = Object.getOwnPropertyDescriptor(p, "b");
                const forInKeys = [];
                for (const k in p) forInKeys.push(k);
                const spread = { ...p };

                keys.length === 2
                    && keys[0] === "a"
                    && keys[1] === "c"
                    && entries.length === 2
                    && entries[0][0] === "a" && entries[0][1] === 1
                    && entries[1][0] === "c" && entries[1][1] === 3
                    && assigned.a === 1 && !("b" in assigned) && assigned.c === 3
                    && descB.enumerable === false
                    && forInKeys.length === 2 && forInKeys[0] === "a" && forInKeys[1] === "c"
                    && spread.a === 1 && !("b" in spread) && spread.c === 3;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn object_assign_guards_setters_and_non_extensible() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                // Fast-path clone: Object.assign({}, src)
                const src = { a: 1, b: 2, c: 3 };
                const cloned = Object.assign({}, src);
                const cloneOk = cloned.a === 1 && cloned.b === 2 && cloned.c === 3 && cloned !== src;

                // Non-empty plain target fast path
                const dest = { x: 10, b: 99 };
                Object.assign(dest, src);
                const mergeOk = dest.x === 10 && dest.a === 1 && dest.b === 2 && dest.c === 3;

                // Setter on target must fire (not be bypassed)
                let setterVal = null;
                const withSetter = {
                    set a(v) { setterVal = v; }
                };
                Object.assign(withSetter, { a: 42 });
                const setterOk = setterVal === 42;

                // Setter on target prototype must fire
                let protoSetterVal = null;
                const proto = { set a(v) { protoSetterVal = v; } };
                const child = Object.create(proto);
                Object.assign(child, { a: 77 });
                const protoSetterOk = protoSetterVal === 77;

                // Non-extensible target must throw TypeError on new key
                const sealed = Object.preventExtensions({ existing: 1 });
                let threw = false;
                try {
                    Object.assign(sealed, { added: 2 });
                } catch (e) {
                    threw = e instanceof TypeError;
                }

                cloneOk && mergeOk && setterOk && protoSetterOk && threw;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }
}
