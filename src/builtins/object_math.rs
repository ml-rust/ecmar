//! `Object`, `Math`, and `console` built-in namespaces.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::property::{PropertyAttributes, PropertyDescriptor, PropertyKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{ConsoleEntry, ConsoleLevel, Vm};

pub(crate) fn install_object(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let obj = vm.heap.alloc_object(Some(proto))?;
    let methods: [(&str, crate::vm::BuiltinFn); 11] = [
        ("keys", obj_keys),
        ("values", obj_values),
        ("entries", obj_entries),
        ("assign", obj_assign),
        ("defineProperty", obj_define_property),
        ("getOwnPropertyDescriptor", obj_get_own_property_descriptor),
        ("create", obj_create),
        ("getPrototypeOf", obj_get_prototype_of),
        ("setPrototypeOf", obj_set_prototype_of),
        ("freeze", obj_freeze),
        ("hasOwn", obj_has_own),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(obj, name, val, &mut vm.shapes)?;
    }
    vm.globals
        .insert("Object".into(), JsValue::from_handle(obj));

    let proto_getter = vm.alloc_builtin(obj_proto_get)?;
    let proto_setter = vm.alloc_builtin(obj_proto_set)?;
    vm.define_accessor(
        proto,
        "__proto__",
        Some(proto_getter),
        Some(proto_setter),
        PropertyAttributes::new(false, false, true),
    )?;
    Ok(())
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
        HeapKind::ArrayBuffer | HeapKind::Function | HeapKind::NativeFn => vm.object_proto,
    }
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
    if let Some(HeapObject::Object(o)) = vm.heap.get_mut(h) {
        o.proto = target_proto;
    }
    Ok(JsValue::undefined())
}

pub(crate) fn install_math(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let math = vm.heap.alloc_object(Some(proto))?;
    let methods: [(&str, crate::vm::BuiltinFn); 8] = [
        ("floor", math_floor),
        ("ceil", math_ceil),
        ("round", math_round),
        ("abs", math_abs),
        ("min", math_min),
        ("max", math_max),
        ("sqrt", math_sqrt),
        ("pow", math_pow),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(math, name, val, &mut vm.shapes)?;
    }
    let _ = vm.heap.set_property(
        math,
        "PI",
        JsValue::from_f64(std::f64::consts::PI),
        &mut vm.shapes,
    )?;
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
    let keys = vm.own_keys(target);
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(vm.heap.alloc_string(k)?);
    }
    let h = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(h))
}

fn obj_values(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let keys = vm.own_keys(target);
    let mut vals = Vec::with_capacity(keys.len());
    if let Some(h) = target.as_handle() {
        for k in keys {
            let v = vm
                .heap
                .get_own_property(h, &k, &vm.shapes)
                .unwrap_or_else(JsValue::undefined);
            vals.push(v);
        }
    }
    let out = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(out))
}

fn obj_entries(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let keys = vm.own_keys(target);
    let mut pairs = Vec::with_capacity(keys.len());
    if let Some(h) = target.as_handle() {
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
    let out = vm.heap.alloc_array(pairs)?;
    Ok(JsValue::from_handle(out))
}

fn obj_assign(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(th) = target.as_handle() else {
        return Ok(target);
    };
    for src in args.iter().skip(1) {
        let Some(sh) = src.as_handle() else {
            continue;
        };
        let keys = vm.own_keys(*src);
        for k in keys {
            if let Some(v) = vm.heap.get_own_property(sh, &k, &vm.shapes) {
                let _ = vm.heap.set_property(th, &k, v, &mut vm.shapes)?;
            }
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
    Ok(())
}

fn obj_define_property(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = target.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Object.defineProperty called on non-object".into(),
        ));
    };
    let key = vm.format_value(args.get(1).copied().unwrap_or_else(JsValue::undefined));
    let desc = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    apply_define_property(vm, target_h, &key, desc)?;
    Ok(target)
}

fn obj_get_own_property_descriptor(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(target_h) = target.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Ok(JsValue::undefined());
    };
    let key = vm.format_value(args.get(1).copied().unwrap_or_else(JsValue::undefined));
    let Some((val, desc)) = vm.heap.get_property_descriptor(target_h, &key, &vm.shapes) else {
        return Ok(JsValue::undefined());
    };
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

fn obj_create(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let proto_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let proto = if proto_val.is_null() {
        None
    } else if let Some(h) = proto_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Object)
    {
        Some(h)
    } else {
        return Err(EcmaError::TypeError(
            "Object prototype may only be an Object or null".into(),
        ));
    };
    let obj = vm.heap.alloc_object(proto)?;
    if let Some(props) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        let Some(props_h) = props.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
            return Err(EcmaError::TypeError(
                "Properties argument must be an object".into(),
            ));
        };
        let keys = vm.own_keys(props);
        for key in keys {
            if let Some(desc_val) = vm.heap.get_own_property(props_h, &key, &vm.shapes) {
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
    let proto = if proto_val.is_null() {
        None
    } else if let Some(ph) = proto_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Object)
    {
        Some(ph)
    } else {
        return Err(EcmaError::TypeError(
            "Object prototype may only be an Object or null".into(),
        ));
    };
    if let Some(th) = target.as_handle() {
        let current = match vm.heap.get(th) {
            Some(HeapObject::Object(o)) => Some((o.proto, o.frozen)),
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
                    _ => None,
                };
            }
            if let Some(HeapObject::Object(o)) = vm.heap.get_mut(th) {
                o.proto = proto;
            }
        }
    }
    Ok(target)
}

fn obj_freeze(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(th) = target.as_handle().filter(|h| h.kind() == HeapKind::Object) {
        vm.heap.freeze_object(th, &vm.shapes)?;
    }
    Ok(target)
}

fn obj_has_own(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if target.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let key = vm.format_value(args.get(1).copied().unwrap_or_else(JsValue::undefined));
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
                idx < a.len()
            } else {
                false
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
            key.as_str(),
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
        HeapKind::NativeFn => {
            key == "prototype"
                && matches!(
                    vm.heap.get(h),
                    Some(HeapObject::NativeFn(id))
                        if matches!(
                            vm.natives.get(id.0 as usize),
                            Some(crate::vm::NativeCallable::HostCtor { .. })
                        )
                )
        }
        HeapKind::Map | HeapKind::Set => key == "size",
        HeapKind::Promise => false,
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
        if n < best {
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
        if n > best {
            best = n;
        }
    }
    Ok(Vm::number_to_value(best))
}
