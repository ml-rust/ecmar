//! Installs all built-in prototypes, constructors, and globals onto a [`Vm`].

use crate::builtins::{array, collections, json, object_math, string};
use crate::error::EcmaResult;
use crate::value::JsValue;
use crate::vm::Vm;

/// Installs `Object`, `Array`, `String`, `Math`, `JSON`, `Promise`, `Map`, `Set`,
/// and `console` globals onto `vm`.
pub fn install_builtins(vm: &mut Vm) -> EcmaResult<()> {
    let obj_proto = vm.heap.alloc_object(None)?;
    vm.object_proto = Some(obj_proto);

    let arr_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.array_proto = Some(arr_proto);
    array::install(vm, arr_proto)?;

    let str_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.string_proto = Some(str_proto);
    string::install(vm, str_proto)?;

    let promise_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.promise_proto = Some(promise_proto);
    collections::install_promise(vm, promise_proto)?;

    let map_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.map_proto = Some(map_proto);
    collections::install_map(vm, map_proto)?;

    let set_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.set_proto = Some(set_proto);
    collections::install_set(vm, set_proto)?;

    object_math::install_object(vm, obj_proto)?;
    object_math::install_math(vm, obj_proto)?;
    object_math::install_console(vm, obj_proto)?;
    json::install(vm, obj_proto)?;

    vm.globals.insert("NaN".into(), JsValue::from_f64(f64::NAN));
    vm.globals
        .insert("Infinity".into(), JsValue::from_f64(f64::INFINITY));
    vm.globals.insert("undefined".into(), JsValue::undefined());

    Ok(())
}
