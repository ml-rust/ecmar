//! Global `eval` and `Function` dynamic compilation builtins.

use crate::error::EcmaResult;
use crate::value::JsValue;
use crate::vm::Vm;

/// Installs global `eval` and `Function` onto `vm`.
pub(crate) fn install(vm: &mut Vm) -> EcmaResult<()> {
    let eval_fn = vm.alloc_builtin(global_eval)?;
    vm.globals.insert("eval".into(), eval_fn);

    let func_ctor = vm.alloc_builtin(function_ctor)?;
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

/// Implements `Function(...params, body)` and `new Function(...params, body)`.
fn function_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (params, body) = if args.is_empty() {
        (String::new(), String::new())
    } else {
        let last = args.len() - 1;
        let param_str = args[..last]
            .iter()
            .map(|v| vm.format_value(*v))
            .collect::<Vec<_>>()
            .join(",");
        let body_str = vm.format_value(args[last]);
        (param_str, body_str)
    };
    let source = format!("(function({params}) {{\n{body}\n}})");
    vm.eval_source(&source)
}
