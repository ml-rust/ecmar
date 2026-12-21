//! Installs all built-in prototypes, constructors, and globals onto a [`Vm`].

use crate::builtins::{
    array, bigint, collections, date, date_symbol_regex, error_builtins, eval_fn, generator, intl,
    iterator, json, number, object_math, proxy, string, typed_array, uri, weak,
};
use crate::error::EcmaResult;
use crate::heap::HeapObject;
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::JsValue;
use crate::vm::Vm;

/// Installs all standard ECMAScript built-ins onto `vm`.
pub fn install_builtins(vm: &mut Vm) -> EcmaResult<()> {
    let obj_proto = vm.heap.alloc_object(None)?;
    vm.heap.mark_as_prototype(obj_proto);
    vm.object_proto = Some(obj_proto);

    let iter_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(iter_proto);
    vm.iterator_proto = Some(iter_proto);
    iterator::install(vm, iter_proto)?;

    let arr_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(arr_proto);
    vm.array_proto = Some(arr_proto);
    array::install(vm, arr_proto)?;

    let str_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(str_proto);
    vm.string_proto = Some(str_proto);
    string::install(vm, str_proto)?;

    let number_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(number_proto);
    vm.number_proto = Some(number_proto);
    number::install(vm, number_proto)?;

    let promise_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(promise_proto);
    vm.promise_proto = Some(promise_proto);
    collections::install_promise(vm, promise_proto)?;

    let map_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(map_proto);
    vm.map_proto = Some(map_proto);
    collections::install_map(vm, map_proto)?;

    let set_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(set_proto);
    vm.set_proto = Some(set_proto);
    collections::install_set(vm, set_proto)?;

    let symbol_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(symbol_proto);
    vm.symbol_proto = Some(symbol_proto);
    date_symbol_regex::install_symbol(vm, symbol_proto)?;

    let bigint_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(bigint_proto);
    vm.bigint_proto = Some(bigint_proto);
    bigint::install(vm, bigint_proto)?;

    let typed_array_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(typed_array_proto);
    vm.typed_array_proto = Some(typed_array_proto);
    typed_array::install_array_buffer(vm)?;
    typed_array::install_typed_arrays(vm, typed_array_proto)?;
    typed_array::install_data_view_and_atomics(vm, obj_proto)?;

    install_symbol_iterators(vm)?;

    let regexp_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(regexp_proto);
    vm.regexp_proto = Some(regexp_proto);
    date_symbol_regex::install_regexp(vm, regexp_proto)?;

    date::install(vm, obj_proto)?;
    error_builtins::install_errors(vm, obj_proto)?;
    weak::install(vm, obj_proto)?;
    proxy::install(vm, obj_proto)?;

    let gen_proto = vm.heap.alloc_object(Some(iter_proto))?;
    let async_gen_proto = vm.heap.alloc_object(Some(iter_proto))?;
    vm.heap.mark_as_prototype(gen_proto);
    vm.heap.mark_as_prototype(async_gen_proto);
    vm.generator_proto = Some(gen_proto);
    vm.async_generator_proto = Some(async_gen_proto);
    generator::install(vm, gen_proto, async_gen_proto)?;
    if let Some(HeapObject::Object(o)) = vm.heap.get_mut(gen_proto) {
        o.proto = Some(iter_proto);
    }

    object_math::install_object(vm, obj_proto)?;
    object_math::install_function(vm, obj_proto)?;
    object_math::install_math(vm, obj_proto)?;
    object_math::install_console(vm, obj_proto)?;
    json::install(vm, obj_proto)?;
    intl::install_intl(vm, obj_proto)?;
    uri::install(vm)?;
    eval_fn::install(vm)?;

    vm.globals.insert("NaN".into(), JsValue::from_f64(f64::NAN));
    vm.globals
        .insert("Infinity".into(), JsValue::from_f64(f64::INFINITY));
    vm.globals.insert("undefined".into(), JsValue::undefined());

    Ok(())
}

fn symbol_iterator_this(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = iterator::make_iterator_handle(vm, this)?;
    Ok(JsValue::from_handle(h))
}

fn install_symbol_iterators(vm: &mut Vm) -> EcmaResult<()> {
    let Some(sym_ctor) = vm.globals.get("Symbol").copied() else {
        return Ok(());
    };
    let sym = vm.get_prop_ic(sym_ctor, "iterator", u32::MAX, 0)?;
    if sym.is_undefined() {
        return Ok(());
    }
    let iter_key = vm.to_property_key(sym).into_owned();
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));

    for (proto, alias) in [
        (vm.array_proto, Some("values")),
        (vm.map_proto, Some("entries")),
        (vm.set_proto, Some("values")),
        (vm.string_proto, None),
        (vm.typed_array_proto, None),
    ] {
        let Some(p) = proto else {
            continue;
        };
        let method = match alias.and_then(|name| vm.heap.get_own_property(p, name, &vm.shapes)) {
            Some(existing) => existing,
            None => vm.alloc_builtin(symbol_iterator_this)?,
        };
        let _ = vm
            .heap
            .define_property(p, &iter_key, method, desc, &mut vm.shapes)?;
    }

    Ok(())
}
