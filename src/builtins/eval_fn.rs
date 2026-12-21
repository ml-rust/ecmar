//! Global `eval` and `Function` dynamic compilation builtins.

use crate::error::EcmaResult;
use crate::heap::HeapObject;
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::{HeapKind, JsValue};
use crate::vm::Vm;

/// Installs global `eval` and `Function` onto `vm`.
pub(crate) fn install(vm: &mut Vm) -> EcmaResult<()> {
    let eval_fn = vm.alloc_builtin(global_eval)?;
    vm.globals.insert("eval".into(), eval_fn);

    let func_ctor = vm.alloc_builtin(function_ctor)?;
    if let Some(fn_proto) = vm.function_proto {
        if let Some(nid) = func_ctor.as_handle().and_then(|h| match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => Some(id.0),
            _ => None,
        }) {
            vm.set_native_prop(nid, "prototype", JsValue::from_handle(fn_proto))?;
        }
        let non_enum = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ = vm.heap.define_property(
            fn_proto,
            "constructor",
            func_ctor,
            non_enum,
            &mut vm.shapes,
        )?;
    }
    vm.globals.insert("Function".into(), func_ctor);
    Ok(())
}

/// Implements global `eval(source)`.
///
/// Non-string arguments are returned unchanged per ECMAScript spec.
fn global_eval(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(first) = args.first().copied() else {
        return Ok(JsValue::undefined());
    };
    let Some(source) = vm.heap.as_str(first).map(str::to_owned) else {
        return Ok(first);
    };
    vm.eval_source(&source)
}

/// Coerces `val` to a string, calling a callable `toString()` method on non-string objects.
fn to_js_string(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    if let Some(h) = val.as_handle()
        && !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    {
        let to_str = vm.get_property(val, "toString")?;
        if let Some(fn_h) = to_str.as_handle()
            && matches!(
                vm.heap.get(fn_h),
                Some(HeapObject::Function(_) | HeapObject::NativeFn(_) | HeapObject::Proxy(_))
            )
        {
            let res = vm.call_value(to_str, val, &[])?;
            return Ok(vm.format_value(res));
        }
    }
    Ok(vm.format_value(val))
}

/// Implements `Function(...params, body)` and `new Function(...params, body)`.
fn function_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let last = args.len() - 1;
        let mut param_parts = Vec::with_capacity(last);
        for &arg in &args[..last] {
            param_parts.push(to_js_string(vm, arg)?);
        }
        let body_str = to_js_string(vm, args[last])?;
        (param_parts.join(","), body_str)
    };
    let source = format!("(function({params}) {{\n{body}\n}})");
    vm.eval_source(&source)
}
