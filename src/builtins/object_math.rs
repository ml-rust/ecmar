//! `Object`, `Math`, and `console` built-in namespaces.

use crate::error::EcmaResult;
use crate::value::{Handle, JsValue};
use crate::vm::{ConsoleEntry, ConsoleLevel, Vm};

pub(crate) fn install_object(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let obj = vm.heap.alloc_object(Some(proto))?;
    let methods: [(&str, crate::vm::BuiltinFn); 4] = [
        ("keys", obj_keys),
        ("values", obj_values),
        ("entries", obj_entries),
        ("assign", obj_assign),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(obj, name, val, &mut vm.shapes)?;
    }
    vm.globals
        .insert("Object".into(), JsValue::from_handle(obj));
    Ok(())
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
