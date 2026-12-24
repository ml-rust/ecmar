//! Installs all built-in prototypes, constructors, and globals onto a [`Vm`].

use crate::builtins::{
    array, bigint, collections, date, date_symbol_regex, disposable, error_builtins, eval_fn,
    generator, intl, iterator, json, number, object_math, proxy, string, typed_array, uri, weak,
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
    vm.cur_realm.object_proto = Some(obj_proto);

    let symbol_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(symbol_proto);
    vm.cur_realm.symbol_proto = Some(symbol_proto);
    date_symbol_regex::install_symbol(vm, symbol_proto)?;

    let iter_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(iter_proto);
    vm.cur_realm.iterator_proto = Some(iter_proto);
    iterator::install(vm, iter_proto)?;

    let arr_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(arr_proto);
    vm.cur_realm.array_proto = Some(arr_proto);
    array::install(vm, arr_proto)?;

    let str_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(str_proto);
    vm.cur_realm.string_proto = Some(str_proto);
    string::install(vm, str_proto)?;

    let number_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(number_proto);
    vm.cur_realm.number_proto = Some(number_proto);
    number::install(vm, number_proto)?;

    let promise_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(promise_proto);
    vm.cur_realm.promise_proto = Some(promise_proto);
    collections::install_promise(vm, promise_proto)?;

    let map_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(map_proto);
    vm.cur_realm.map_proto = Some(map_proto);
    collections::install_map(vm, map_proto)?;

    let set_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(set_proto);
    vm.cur_realm.set_proto = Some(set_proto);
    collections::install_set(vm, set_proto)?;

    let bigint_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(bigint_proto);
    vm.cur_realm.bigint_proto = Some(bigint_proto);
    bigint::install(vm, bigint_proto)?;

    let typed_array_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(typed_array_proto);
    vm.cur_realm.typed_array_proto = Some(typed_array_proto);
    typed_array::install_array_buffer(vm)?;
    typed_array::install_typed_arrays(vm, typed_array_proto)?;
    typed_array::install_data_view_and_atomics(vm, obj_proto)?;

    install_symbol_iterators(vm)?;

    let regexp_proto = vm.heap.alloc_object(Some(obj_proto))?;
    vm.heap.mark_as_prototype(regexp_proto);
    vm.cur_realm.regexp_proto = Some(regexp_proto);
    date_symbol_regex::install_regexp(vm, regexp_proto)?;

    date::install(vm, obj_proto)?;
    error_builtins::install_errors(vm, obj_proto)?;
    disposable::install(vm, obj_proto)?;
    weak::install(vm, obj_proto)?;
    proxy::install(vm, obj_proto)?;

    object_math::install_object(vm, obj_proto)?;
    object_math::install_function(vm, obj_proto)?;
    if let Some(bool_ctor) = vm.cur_realm.globals.get("Boolean").copied() {
        let bool_proto = vm.get_prop_ic(bool_ctor, "prototype", u32::MAX, 0)?;
        if let Some(h) = bool_proto.as_handle() {
            vm.cur_realm.bool_proto = Some(h);
        }
    }

    let gen_proto = vm.heap.alloc_object(Some(iter_proto))?;
    let async_gen_proto = vm.heap.alloc_object(Some(iter_proto))?;
    vm.heap.mark_as_prototype(gen_proto);
    vm.heap.mark_as_prototype(async_gen_proto);
    vm.cur_realm.generator_proto = Some(gen_proto);
    vm.cur_realm.async_generator_proto = Some(async_gen_proto);
    generator::install(vm, gen_proto, async_gen_proto)?;
    disposable::install_async_iterator_dispose(vm, async_gen_proto)?;
    if let Some(mut o) = vm.heap.obj_mut(gen_proto) {
        o.set_proto(Some(iter_proto));
    }
    object_math::install_math(vm, obj_proto)?;
    object_math::install_console(vm, obj_proto)?;
    json::install(vm, obj_proto)?;
    intl::install_intl(vm, obj_proto)?;
    super::temporal::install(vm)?;
    uri::install(vm)?;
    eval_fn::install(vm)?;
    {
        let ro_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let async_fn_proto = vm.heap.alloc_object(vm.cur_realm.function_proto)?;
        vm.heap.mark_as_prototype(async_fn_proto);
        vm.cur_realm.async_fn_proto = Some(async_fn_proto);
        let async_fn_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
        vm.native_realms.push(vm.current_realm);
        vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
            ctor: eval_fn::async_fn_ctor,
            prototype: async_fn_proto,
        });
        vm.mark_native_dirty(async_fn_ctor_id.0);
        let async_fn_ctor =
            JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(async_fn_ctor_id))?);
        if let Some(ctor_h) = async_fn_ctor.as_handle() {
            let ctor_bag = vm.resolve_prop_target(ctor_h)?;
            let _ = vm.heap.define_property(
                ctor_bag,
                "prototype",
                JsValue::from_handle(async_fn_proto),
                crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(false, false, false),
                ),
                &mut vm.shapes,
            )?;
            let _ = vm.heap.define_property(
                ctor_bag,
                "length",
                JsValue::from_int(1),
                ro_desc,
                &mut vm.shapes,
            )?;
            let name_val = vm.heap.alloc_string("AsyncFunction")?;
            let _ = vm
                .heap
                .define_property(ctor_bag, "name", name_val, ro_desc, &mut vm.shapes)?;
        }
        let _ = vm.heap.define_property(
            async_fn_proto,
            "constructor",
            async_fn_ctor,
            ro_desc,
            &mut vm.shapes,
        )?;
        if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
            && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
        {
            let tag_key = vm.to_property_key(tag_sym).into_owned();
            let tag_val = vm.heap.alloc_string("AsyncFunction")?;
            let _ = vm.heap.define_property(
                async_fn_proto,
                &tag_key,
                tag_val,
                ro_desc,
                &mut vm.shapes,
            )?;
        }
    }
    if let Some(func_ctor_h) = vm
        .cur_realm.globals
        .get("Function")
        .copied()
        .and_then(JsValue::as_handle)
    {
        for fn_proto in [
            vm.cur_realm.generator_fn_proto,
            vm.cur_realm.async_generator_fn_proto,
            vm.cur_realm.async_fn_proto,
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(ctor_val) = vm.get_property(JsValue::from_handle(fn_proto), "constructor")
                && let Some(ctor_h) = ctor_val.as_handle()
                && let Some(id) = vm.heap.native_fn(ctor_h)
            {
                vm.native_protos.insert(id.0, func_ctor_h);
                vm.mark_native_proto_dirty(id.0);
            }
        }
    }

    vm.cur_realm.globals.insert("NaN".into(), JsValue::from_f64(f64::NAN));
    vm.cur_realm.globals
        .insert("Infinity".into(), JsValue::from_f64(f64::INFINITY));
    vm.cur_realm.globals.insert("undefined".into(), JsValue::undefined());

    for (ctor_name, len) in [
        ("ArrayBuffer", 1),
        ("SharedArrayBuffer", 1),
        ("DataView", 1),
        ("Object", 1),
        ("Function", 1),
        ("Number", 1),
        ("String", 1),
        ("Boolean", 1),
        ("Symbol", 0),
        ("BigInt", 1),
        ("Date", 7),
        ("RegExp", 2),
        ("Error", 1),
        ("TypeError", 1),
        ("RangeError", 1),
        ("ReferenceError", 1),
        ("SyntaxError", 1),
        ("URIError", 1),
        ("EvalError", 1),
        ("AggregateError", 2),
        ("Array", 1),
        ("Map", 0),
        ("Set", 0),
        ("WeakMap", 0),
        ("WeakSet", 0),
        ("Promise", 1),
        ("Proxy", 2),
    ] {
        ensure_builtin_fn_meta(vm, ctor_name, len)?;
    }

    super::regexp_fast::capture_intrinsics(vm);

    Ok(())
}

fn set_native_fn_meta(vm: &mut Vm, val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = val.as_handle() else {
        return Ok(());
    };
    let Some(id) = vm.heap.native_fn(h) else {
        return Ok(());
    };
    let nid = id.0;
    let bag = match vm.native_props.get(&nid).copied() {
        Some(b) => b,
        None => {
            let b = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.native_props.insert(nid, b);
            vm.mark_native_prop_dirty(nid);
            b
        }
    };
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
    Ok(())
}

fn ensure_builtin_fn_meta(vm: &mut Vm, name: &str, length: i32) -> EcmaResult<()> {
    let Some(val) = vm.cur_realm.globals.get(name).copied() else {
        return Ok(());
    };
    set_native_fn_meta(vm, val, name, length)
}

fn symbol_iterator_this(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = iterator::make_iterator_handle(vm, this)?;
    Ok(JsValue::from_handle(h))
}

pub(crate) fn string_symbol_iterator(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let str_val = string::require_string_this(vm, this)?;
    let text = vm
        .heap
        .as_str_key(str_val)
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default();
    let h = vm
        .heap
        .alloc(crate::HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::String { text, index: 0 },
        }))?;
    Ok(JsValue::from_handle(h))
}

fn install_symbol_iterators(vm: &mut Vm) -> EcmaResult<()> {
    let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() else {
        return Ok(());
    };
    let sym = vm.get_prop_ic(sym_ctor, "iterator", u32::MAX, 0)?;
    if sym.is_undefined() {
        return Ok(());
    }
    let iter_key = vm.to_property_key(sym).into_owned();
    vm.wk.symbol_iterator = Some(vm.shapes.atoms.key(&iter_key));
    let species = vm.get_prop_ic(sym_ctor, "species", u32::MAX, 0)?;
    if !species.is_undefined() {
        let species_key = vm.to_property_key(species).into_owned();
        vm.wk.symbol_species = Some(vm.shapes.atoms.key(&species_key));
    }
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));

    for (proto, alias) in [
        (vm.cur_realm.array_proto, Some("values")),
        (vm.cur_realm.map_proto, Some("entries")),
        (vm.cur_realm.set_proto, Some("values")),
        (vm.cur_realm.string_proto, None),
        (vm.cur_realm.typed_array_proto, Some("values")),
    ] {
        let Some(p) = proto else {
            continue;
        };
        let method = match alias.and_then(|name| vm.heap.get_own_property(p, name, &vm.shapes)) {
            Some(existing) => existing,
            None => {
                let func = if Some(p) == vm.cur_realm.string_proto {
                    vm.alloc_builtin(string_symbol_iterator)?
                } else {
                    vm.alloc_builtin(symbol_iterator_this)?
                };
                set_native_fn_meta(vm, func, "[Symbol.iterator]", 0)?;
                func
            }
        };
        let _ = vm
            .heap
            .define_property(p, &iter_key, method, desc, &mut vm.shapes)?;
    }

    Ok(())
}
