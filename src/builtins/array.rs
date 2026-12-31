//! `Array` constructor statics and `Array.prototype` methods.

use crate::builtins::iterator::{
    make_iterator_handle, next_iterator_value, read_iter_result_value,
};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{ArrayIterKind, CellRef, HeapObject, IteratorSource, JsIterator, PromiseState};
use crate::value::{Handle, HeapKind, JsValue};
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

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn, i32); 37] = [
        ("push", arr_push, 1),
        ("pop", arr_pop, 0),
        ("unshift", arr_unshift, 1),
        ("shift", arr_shift, 0),
        ("map", arr_map, 1),
        ("filter", arr_filter, 1),
        ("reduce", arr_reduce, 1),
        ("reduceRight", arr_reduce_right, 1),
        ("forEach", arr_for_each, 1),
        ("slice", arr_slice, 2),
        ("join", arr_join, 1),
        ("toString", arr_to_string, 0),
        ("toLocaleString", arr_to_locale_string, 0),
        ("includes", arr_includes, 1),
        ("indexOf", arr_index_of, 1),
        ("lastIndexOf", arr_last_index_of, 1),
        ("find", arr_find, 1),
        ("findIndex", arr_find_index, 1),
        ("findLast", arr_find_last, 1),
        ("findLastIndex", arr_find_last_index, 1),
        ("some", arr_some, 1),
        ("every", arr_every, 1),
        ("splice", arr_splice, 2),
        ("toSpliced", arr_to_spliced, 2),
        ("sort", arr_sort, 1),
        ("toSorted", arr_to_sorted, 1),
        ("reverse", arr_reverse, 0),
        ("toReversed", arr_to_reversed, 0),
        ("with", arr_with, 2),
        ("concat", arr_concat, 1),
        ("flat", arr_flat, 0),
        ("flatMap", arr_flat_map, 1),
        ("at", arr_at, 1),
        ("fill", arr_fill, 1),
        ("copyWithin", arr_copy_within, 2),
        ("entries", arr_entries, 0),
        ("keys", arr_keys, 0),
    ];
    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        match name {
            "push" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayPush),
            "pop" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayPop),
            "join" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayJoin),
            "slice" => vm.tag_builtin(val, crate::ic::BuiltinId::ArraySlice),
            "filter" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayFilter),
            "map" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayMap),
            "forEach" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayForEach),
            "reduce" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayReduce),
            "some" => vm.tag_builtin(val, crate::ic::BuiltinId::ArraySome),
            "every" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayEvery),
            "find" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayFind),
            "findIndex" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayFindIndex),
            _ => {}
        }
        let _ = vm
            .heap
            .define_property(proto, name, val, method_desc, &mut vm.shapes)?;
    }
    let values_fn = vm.alloc_builtin(arr_values)?;
    set_fn_meta(vm, values_fn, "values", 0)?;
    let _ = vm
        .heap
        .define_property(proto, "values", values_fn, method_desc, &mut vm.shapes)?;

    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: array_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    {
        let bits = ctor.to_bits();
        let idx = crate::ic::BuiltinId::ArrayCtor.index();
        vm.cur_realm.builtin_fn_bits[idx] = bits;
        #[cfg(feature = "jit")]
        if let Some(ctx) = vm.jit_ctx.as_deref_mut() {
            ctx.builtin_fn_bits[idx] = bits;
        }
    }
    set_fn_meta(vm, ctor, "Array", 1)?;
    if let Some(nid) = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        let from_fn = vm.alloc_builtin(array_from)?;
        set_fn_meta(vm, from_fn, "from", 1)?;
        let from_async_fn = vm.alloc_builtin(array_from_async)?;
        set_fn_meta(vm, from_async_fn, "fromAsync", 1)?;
        let is_arr_fn = vm.alloc_builtin(array_is_array)?;
        vm.tag_builtin(is_arr_fn, crate::ic::BuiltinId::ArrayIsArray);
        set_fn_meta(vm, is_arr_fn, "isArray", 1)?;
        let of_fn = vm.alloc_builtin(array_of)?;
        set_fn_meta(vm, of_fn, "of", 0)?;
        vm.set_native_prop(nid, "from", from_fn)?;
        vm.set_native_prop(nid, "fromAsync", from_async_fn)?;
        vm.set_native_prop(nid, "isArray", is_arr_fn)?;
        vm.set_native_prop(nid, "of", of_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
        if let Some(bag) = vm.native_props.get(&nid).copied() {
            let _ = vm.heap.define_property(
                bag,
                "prototype",
                JsValue::from_handle(proto),
                crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(false, false, false),
                ),
                &mut vm.shapes,
            )?;
        }
    }
    if let Some(ctor_h) = ctor.as_handle()
        && let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
        && species_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let species_key = vm.to_property_key(species_sym).into_owned();
        let species_getter = vm.alloc_builtin(array_get_species)?;
        if let Some(gh) = species_getter.as_handle() {
            let bag = vm.resolve_prop_target(gh)?;
            let meta_desc = crate::property::PropertyDescriptor::data(
                crate::property::PropertyAttributes::new(false, false, true),
            );
            let name_val = vm.heap.alloc_string("get [Symbol.species]")?;
            let _ = vm
                .heap
                .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
            let _ = vm.heap.define_property(
                bag,
                "length",
                JsValue::from_int(0),
                meta_desc,
                &mut vm.shapes,
            )?;
        }
        let attrs = crate::property::PropertyAttributes::new(false, false, true);
        vm.define_accessor(ctor_h, &species_key, Some(species_getter), None, attrs)?;
    }
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
        && let Ok(unscop_sym) = vm.get_property(sym_ctor, "unscopables")
        && unscop_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let unscop_key = vm.to_property_key(unscop_sym).into_owned();
        let unscop_h = vm.heap.alloc_object(None)?;
        let unscop_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        for name in [
            "at",
            "copyWithin",
            "entries",
            "fill",
            "find",
            "findIndex",
            "findLast",
            "findLastIndex",
            "flat",
            "flatMap",
            "includes",
            "keys",
            "toReversed",
            "toSorted",
            "toSpliced",
            "values",
        ] {
            let _ = vm.heap.define_property(
                unscop_h,
                name,
                JsValue::from_bool(true),
                unscop_desc,
                &mut vm.shapes,
            )?;
        }
        let prop_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = vm.heap.define_property(
            proto,
            &unscop_key,
            JsValue::from_handle(unscop_h),
            prop_desc,
            &mut vm.shapes,
        )?;
    }
    let len_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, false),
    );
    let _ = vm.heap.define_property(
        proto,
        "length",
        JsValue::from_int(0),
        len_desc,
        &mut vm.shapes,
    )?;
    let ctor_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, ctor_desc, &mut vm.shapes)?;
    vm.cur_realm.globals.insert("Array".into(), ctor);
    Ok(())
}

fn array_get_species(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

fn array_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let elems = if args.len() == 1 && args[0].is_number() {
        let n = vm.to_number(args[0]);
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 || n > u32::MAX as f64 {
            return Err(EcmaError::RangeError("Invalid array length".into()));
        }
        let len = n as usize;
        if len > crate::vm::MAX_DENSE_ARRAY_LEN {
            let h = vm.heap.alloc_array(Vec::new())?;
            vm.set_array_sparse_length(h, len)?;
            return Ok(JsValue::from_handle(h));
        }
        vm.heap.check_budget(len.saturating_mul(8))?;
        vec![JsValue::empty(); len]
    } else {
        args.to_vec()
    };
    let h = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(h))
}

const MAX_PROXY_UNWRAP_DEPTH: usize = 64;

/// Unwraps nested `Proxy` targets to an underlying `Array` handle (ECMA-262 §7.2.2).
///
/// Returns `TypeError` if any proxy along the chain is revoked, or `RangeError` if
/// proxy nesting exceeds [`MAX_PROXY_UNWRAP_DEPTH`].
pub(crate) fn unwrap_array_handle(vm: &Vm, mut val: JsValue) -> EcmaResult<Option<Handle>> {
    for _ in 0..MAX_PROXY_UNWRAP_DEPTH {
        let Some(h) = val.as_handle() else {
            return Ok(None);
        };
        match h.kind() {
            HeapKind::Array => return Ok(Some(h)),
            HeapKind::Proxy => match vm.heap.proxy(h) {
                Some(px) if !px.revoked => val = px.target,
                Some(_) => {
                    return Err(EcmaError::TypeError(
                        "Cannot perform 'IsArray' on a proxy that has been revoked".into(),
                    ));
                }
                _ => return Ok(None),
            },
            _ => return Ok(None),
        }
    }
    Err(EcmaError::RangeError("Proxy nesting depth exceeded".into()))
}

/// ECMA-262 §7.2.2 `IsArray(argument)` with `Proxy` target unwrapping.
pub(crate) fn is_array_value(vm: &Vm, val: JsValue) -> EcmaResult<bool> {
    unwrap_array_handle(vm, val).map(|h| h.is_some())
}

fn is_constructor_value(vm: &Vm, mut val: JsValue) -> bool {
    for _ in 0..MAX_PROXY_UNWRAP_DEPTH {
        let Some(h) = val.as_handle() else {
            return false;
        };
        match vm.heap.cell(h) {
            Some(CellRef::Function(f)) => {
                return vm
                    .protos
                    .get(f.proto_id() as usize)
                    .is_some_and(|p| !p.is_arrow && !p.is_async && !p.is_generator);
            }
            Some(CellRef::NativeFn(id)) => match vm.natives.get(id.0 as usize) {
                Some(
                    crate::vm::NativeCallable::HostCtor { .. }
                    | crate::vm::NativeCallable::BuiltinCtor { .. },
                ) => return true,
                Some(crate::vm::NativeCallable::Bound { target, .. }) => val = *target,
                _ => return false,
            },
            Some(CellRef::Proxy(px)) if !px.revoked => val = px.target,
            _ => return false,
        }
    }
    false
}

fn is_intrinsic_array_ctor(vm: &Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return false;
    };
    let Some(id) = vm.heap.native_fn(h) else {
        return false;
    };
    matches!(
        vm.natives.get(id.0 as usize),
        Some(crate::vm::NativeCallable::BuiltinCtor { ctor, .. })
            if std::ptr::fn_addr_eq(*ctor, array_ctor as crate::vm::BuiltinFn)
    )
}

pub(crate) fn array_is_array(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if is_array_value(vm, arg)? {
        return Ok(JsValue::from_bool(true));
    }
    let proto = vm.array_proto();
    Ok(JsValue::from_bool(
        proto.is_some() && arg.as_handle() == proto,
    ))
}

fn array_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if is_constructor_value(vm, this) && !is_intrinsic_array_ctor(vm, this) {
        let len = args.len();
        let len_val = Vm::number_to_value(len as f64);
        let out = vm.exec_new_with_target(this, &[len_val], None)?;
        let mark = vm.save_roots();
        vm.push_root(out);
        for (i, &val) in args.iter().enumerate() {
            create_data_property_or_throw(vm, out, i, val)?;
        }
        vm.set_property(out, "length", len_val)?;
        vm.restore_roots(mark);
        return Ok(out);
    }
    let h = vm.heap.alloc_array(args.to_vec())?;
    Ok(JsValue::from_handle(h))
}

fn take_error_value(vm: &mut Vm, err: &EcmaError) -> JsValue {
    vm.pending_exception
        .take()
        .or_else(|| vm.error_to_js_value(err).ok())
        .unwrap_or_else(JsValue::undefined)
}

fn push_array_value(vm: &mut Vm, arr_h: Handle, val: JsValue) -> EcmaResult<()> {
    vm.heap.check_budget(crate::heap::VALUE_BYTES)?;
    vm.heap.update_array_elems(arr_h, |elems| elems.push(val));
    Ok(())
}

fn close_raw_iterator_silent(vm: &mut Vm, iter_val: JsValue) {
    let target = match iter_val.as_handle() {
        Some(h) if h.kind() == HeapKind::Iterator => match vm.heap.iterator(h) {
            Some(it) => match it.source {
                IteratorSource::Wrapped(val) | IteratorSource::Record { iter: val, .. } => val,
                _ => return,
            },
            _ => return,
        },
        _ => iter_val,
    };
    let root_mark = vm.save_roots();
    vm.push_root(target);
    let saved_exc = vm.pending_exception.take();
    if let Some(exc) = saved_exc {
        vm.push_root(exc);
    }
    if let Ok(ret_fn) = vm.get_property(target, "return")
        && !ret_fn.is_nullish()
        && Vm::is_callable_value(ret_fn)
    {
        vm.push_root(ret_fn);
        let _ = vm.call_value(ret_fn, target, &[]);
    }
    vm.pending_exception = saved_exc;
    vm.restore_roots(root_mark);
}

fn iterator_close_silent(vm: &mut Vm, iter_h: Handle) {
    close_raw_iterator_silent(vm, JsValue::from_handle(iter_h));
}

fn array_from_iterable(
    vm: &mut Vm,
    this: JsValue,
    iterable: JsValue,
    map_fn: Option<JsValue>,
    this_arg: JsValue,
) -> EcmaResult<JsValue> {
    let outer_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(iterable);
    vm.push_root(this_arg);
    if let Some(mf) = map_fn {
        vm.push_root(mf);
    }
    let custom_ctor = is_constructor_value(vm, this) && !is_intrinsic_array_ctor(vm, this);
    let out = match if custom_ctor {
        vm.exec_new_with_target(this, &[], None)
    } else {
        vm.heap.alloc_array(Vec::new()).map(JsValue::from_handle)
    } {
        Ok(v) => v,
        Err(err) => {
            vm.restore_roots(outer_mark);
            return Err(err);
        }
    };
    vm.push_root(out);
    let iter_h = match make_iterator_handle(vm, iterable) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(outer_mark);
            return Err(err);
        }
    };
    vm.push_root(JsValue::from_handle(iter_h));
    let res = (|| -> EcmaResult<()> {
        let mut k = 0usize;
        loop {
            vm.consume_fuel()?;
            vm.check_stop_signal()?;
            let Some(v) = next_iterator_value(vm, iter_h)? else {
                break;
            };
            let inner_mark = vm.save_roots();
            vm.push_root(v);
            let mapped = if let Some(mf) = map_fn {
                match vm.call_value(mf, this_arg, &[v, Vm::number_to_value(k as f64)]) {
                    Ok(mv) => mv,
                    Err(err) => {
                        iterator_close_silent(vm, iter_h);
                        vm.restore_roots(inner_mark);
                        return Err(err);
                    }
                }
            } else {
                v
            };
            vm.push_root(mapped);
            if custom_ctor {
                if let Err(err) = create_data_property_or_throw(vm, out, k, mapped) {
                    iterator_close_silent(vm, iter_h);
                    vm.restore_roots(inner_mark);
                    return Err(err);
                }
            } else if let Some(out_h) = out.as_handle() {
                push_array_value(vm, out_h, mapped)?;
            }
            vm.restore_roots(inner_mark);
            k += 1;
        }
        if custom_ctor {
            let len_key = vm.heap.alloc_string("length")?;
            vm.set_index_strict(out, len_key, Vm::number_to_value(k as f64))?;
        }
        Ok(())
    })();
    vm.restore_roots(outer_mark);
    res?;
    Ok(out)
}

fn array_from(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    if let Some(mf) = map_fn
        && !Vm::is_callable_value(mf)
    {
        return Err(EcmaError::TypeError(
            "Array.from mapping function must be callable".into(),
        ));
    }
    if src.is_null() || src.is_undefined() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let this_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if let Some(iter) = vm.lookup_symbol_iterator(src, false)? {
        return array_from_iterable(vm, this, iter, map_fn, this_arg);
    }
    let str_units: Option<Vec<u16>> = vm.heap.string_to_utf16_units(src);
    let len = if let Some(units) = &str_units {
        units.len()
    } else {
        to_length(vm, src)?
    };
    if len > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    if is_constructor_value(vm, this) && !is_intrinsic_array_ctor(vm, this) {
        let len_val = Vm::number_to_value(len as f64);
        let out = vm.exec_new_with_target(this, &[len_val], None)?;
        let outer_mark = vm.save_roots();
        vm.push_root(src);
        vm.push_root(out);
        vm.push_root(this_arg);
        if let Some(mf) = map_fn {
            vm.push_root(mf);
        }
        let res = (|| -> EcmaResult<()> {
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.consume_fuel()?;
                    vm.check_stop_signal()?;
                }
                let v = if let Some(units) = &str_units {
                    JsValue::from_handle(vm.heap.alloc_utf16_string(&[units[i]])?)
                } else {
                    vm.get_property(src, &i.to_string())?
                };
                let inner_mark = vm.save_roots();
                vm.push_root(v);
                let mapped = if let Some(mf) = map_fn {
                    vm.call_value(mf, this_arg, &[v, Vm::number_to_value(i as f64)])?
                } else {
                    v
                };
                vm.push_root(mapped);
                create_data_property_or_throw(vm, out, i, mapped)?;
                vm.restore_roots(inner_mark);
            }
            let len_key = vm.heap.alloc_string("length")?;
            vm.set_index_strict(out, len_key, len_val)?;
            Ok(())
        })();
        vm.restore_roots(outer_mark);
        res?;
        return Ok(out);
    }
    let out_h = vm.heap.alloc_array(Vec::with_capacity(len.min(1024)))?;
    let outer_mark = vm.save_roots();
    vm.push_root(src);
    vm.push_root(JsValue::from_handle(out_h));
    vm.push_root(this_arg);
    if let Some(mf) = map_fn {
        vm.push_root(mf);
    }
    let res = (|| -> EcmaResult<()> {
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
            }
            let v = if let Some(units) = &str_units {
                JsValue::from_handle(vm.heap.alloc_utf16_string(&[units[i]])?)
            } else {
                vm.get_property(src, &i.to_string())?
            };
            let inner_mark = vm.save_roots();
            vm.push_root(v);
            let mapped = if let Some(mf) = map_fn {
                vm.call_value(mf, this_arg, &[v, Vm::number_to_value(i as f64)])?
            } else {
                v
            };
            vm.push_root(mapped);
            push_array_value(vm, out_h, mapped)?;
            vm.restore_roots(inner_mark);
        }
        Ok(())
    })();
    vm.restore_roots(outer_mark);
    res?;
    Ok(JsValue::from_handle(out_h))
}

#[derive(Clone, Copy)]
struct FromAsyncCtx {
    promise: Handle,
    out: JsValue,
    iter_val: JsValue,
    map_fn: Option<JsValue>,
    this_arg: JsValue,
    is_async_iter: bool,
    use_define: bool,
}

fn is_custom_array_ctor(vm: &Vm, this: JsValue) -> bool {
    Vm::is_callable_value(this) && !is_intrinsic_array_ctor(vm, this)
}

fn from_async_write_elem(
    vm: &mut Vm,
    out: JsValue,
    use_define: bool,
    idx: usize,
    val: JsValue,
) -> EcmaResult<()> {
    if use_define {
        create_data_property_or_throw(vm, out, idx, val)
    } else if let Some(h) = out.as_handle() {
        push_array_value(vm, h, val)
    } else {
        create_data_property_or_throw(vm, out, idx, val)
    }
}

fn from_async_finalize(
    vm: &mut Vm,
    promise: Handle,
    out: JsValue,
    use_define: bool,
    len: usize,
) -> EcmaResult<()> {
    if use_define {
        let mark = vm.save_roots();
        vm.push_root(out);
        let len_key = vm.heap.alloc_string("length")?;
        vm.push_root(len_key);
        let len_val = Vm::number_to_value(len as f64);
        let res = vm.set_index_strict(out, len_key, len_val);
        vm.restore_roots(mark);
        res?;
    }
    vm.fulfill_promise(promise, out);
    Ok(())
}

fn intrinsic_symbol_key(vm: &Vm, desc: &str) -> Option<String> {
    vm.symbol_descriptions
        .iter()
        .find(|(_, d)| d.as_deref() == Some(desc))
        .map(|(id, _)| format!("{}{id}", crate::vm::SYMBOL_KEY_PREFIX))
}

fn lookup_from_async_iterator(vm: &mut Vm, val: JsValue) -> EcmaResult<Option<(JsValue, bool)>> {
    for (desc, prop, is_async) in [
        ("Symbol.asyncIterator", "asyncIterator", true),
        ("Symbol.iterator", "iterator", false),
    ] {
        let Some(key) = intrinsic_symbol_key(vm, desc) else {
            continue;
        };
        let method = vm.get_prop_ic(val, &key, u32::MAX, 0)?;
        if method.is_nullish() {
            continue;
        }
        if !Vm::is_callable_value(method) {
            return Err(EcmaError::TypeError(format!(
                "Symbol.{prop} is not a function"
            )));
        }
        let iter = vm.call_value(method, val, &[])?;
        return Ok(Some((iter, is_async)));
    }
    Ok(None)
}

fn coerce_thenable_to_promise(vm: &mut Vm, val: JsValue) -> EcmaResult<Option<Handle>> {
    let Some(h) = val.as_handle() else {
        return Ok(None);
    };
    if h.kind() == HeapKind::Promise {
        return Ok(Some(h));
    }
    if matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    ) {
        return Ok(None);
    }
    let mark = vm.save_roots();
    vm.push_root(val);
    let res = (|| -> EcmaResult<Option<Handle>> {
        let then_fn = vm.get_property(val, "then")?;
        if !Vm::is_callable_value(then_fn) {
            return Ok(None);
        }
        vm.push_root(then_fn);
        let p = vm.heap.alloc_promise()?;
        vm.push_root(JsValue::from_handle(p));
        let resolve = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, args| {
                let v = args.first().copied().unwrap_or_else(JsValue::undefined);
                vm.fulfill_promise(p, v);
                Ok(JsValue::undefined())
            }),
            &[JsValue::from_handle(p)],
        )?;
        vm.push_root(resolve);
        let reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, args| {
                let r = args.first().copied().unwrap_or_else(JsValue::undefined);
                vm.reject_promise(p, r);
                Ok(JsValue::undefined())
            }),
            &[JsValue::from_handle(p)],
        )?;
        vm.push_root(reject);
        if let Err(err) = vm.call_value(then_fn, val, &[resolve, reject]) {
            let reason = take_error_value(vm, &err);
            vm.reject_promise(p, reason);
        }
        Ok(Some(p))
    })();
    vm.restore_roots(mark);
    res
}

impl FromAsyncCtx {
    #[inline]
    fn roots(self) -> [JsValue; 5] {
        [
            JsValue::from_handle(self.promise),
            self.out,
            self.iter_val,
            self.this_arg,
            self.map_fn.unwrap_or_else(JsValue::undefined),
        ]
    }
}

fn close_iter_and_reject(vm: &mut Vm, ctx: FromAsyncCtx, reason: JsValue) -> EcmaResult<()> {
    if !ctx.is_async_iter {
        let root_mark = vm.save_roots();
        vm.push_root(JsValue::from_handle(ctx.promise));
        vm.push_root(reason);
        close_raw_iterator_silent(vm, ctx.iter_val);
        vm.reject_promise(ctx.promise, reason);
        vm.restore_roots(root_mark);
        return Ok(());
    }
    let target = match ctx.iter_val.as_handle() {
        Some(h) if h.kind() == HeapKind::Iterator => match vm.heap.iterator(h) {
            Some(it) => match it.source {
                IteratorSource::Wrapped(val) | IteratorSource::Record { iter: val, .. } => val,
                IteratorSource::AsyncFromSync { .. } => ctx.iter_val,
                _ => {
                    vm.reject_promise(ctx.promise, reason);
                    return Ok(());
                }
            },
            _ => {
                vm.reject_promise(ctx.promise, reason);
                return Ok(());
            }
        },
        _ => ctx.iter_val,
    };
    let root_mark = vm.save_roots();
    vm.push_root(target);
    vm.push_root(JsValue::from_handle(ctx.promise));
    vm.push_root(reason);
    let saved_exc = vm.pending_exception.take();
    if let Some(exc) = saved_exc {
        vm.push_root(exc);
    }
    let ret_val = (|| -> Option<JsValue> {
        let ret_fn = vm.get_property(target, "return").ok()?;
        if ret_fn.is_nullish() || !Vm::is_callable_value(ret_fn) {
            return None;
        }
        vm.push_root(ret_fn);
        vm.call_value(ret_fn, target, &[]).ok()
    })();
    vm.pending_exception = saved_exc;
    let awaited_prom = ret_val.and_then(|rv| {
        let saved = vm.pending_exception.take();
        let inner_mark = vm.save_roots();
        vm.push_root(rv);
        if let Some(exc) = saved {
            vm.push_root(exc);
        }
        let p = coerce_thenable_to_promise(vm, rv).ok().flatten();
        vm.restore_roots(inner_mark);
        vm.pending_exception = saved;
        p
    });
    let res = if let Some(ph) = awaited_prom {
        let promise = ctx.promise;
        let settle = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, _args| {
                vm.reject_promise(promise, reason);
                Ok(JsValue::undefined())
            }),
            &[JsValue::from_handle(promise), reason],
        )?;
        let _ = vm.promise_then(ph, Some(settle), Some(settle))?;
        Ok(())
    } else {
        vm.reject_promise(ctx.promise, reason);
        Ok(())
    };
    vm.restore_roots(root_mark);
    res
}

fn from_async_apply_map_and_push(
    vm: &mut Vm,
    ctx: FromAsyncCtx,
    index: usize,
    val: JsValue,
) -> EcmaResult<bool> {
    let Some(mf) = ctx.map_fn else {
        if let Err(err) = from_async_write_elem(vm, ctx.out, ctx.use_define, index, val) {
            let reason = take_error_value(vm, &err);
            close_iter_and_reject(vm, ctx, reason)?;
            return Ok(false);
        }
        return Ok(true);
    };
    let mapped = match vm.call_value(mf, ctx.this_arg, &[val, Vm::number_to_value(index as f64)]) {
        Ok(v) => v,
        Err(err) => {
            let reason = take_error_value(vm, &err);
            close_iter_and_reject(vm, ctx, reason)?;
            return Ok(false);
        }
    };
    let mark = vm.save_roots();
    vm.push_root(mapped);
    let res = (|| -> EcmaResult<bool> {
        if let Some(ph) = match coerce_thenable_to_promise(vm, mapped) {
            Ok(opt) => opt,
            Err(err) => {
                let reason = take_error_value(vm, &err);
                close_iter_and_reject(vm, ctx, reason)?;
                return Ok(false);
            }
        } {
            vm.push_root(JsValue::from_handle(ph));
            let state = match vm.heap.promise(ph) {
                Some(p) => p.state.clone(),
                _ => PromiseState::Fulfilled(JsValue::undefined()),
            };
            match state {
                PromiseState::Pending => {
                    let on_ful = vm.alloc_host_method_rooted(
                        Box::new(move |vm, _this, args| {
                            let fv = args.first().copied().unwrap_or_else(JsValue::undefined);
                            if let Err(err) =
                                from_async_write_elem(vm, ctx.out, ctx.use_define, index, fv)
                            {
                                let reason = take_error_value(vm, &err);
                                close_iter_and_reject(vm, ctx, reason)?;
                                return Ok(JsValue::undefined());
                            }
                            from_async_step(vm, ctx, index + 1)?;
                            Ok(JsValue::undefined())
                        }),
                        &ctx.roots(),
                    )?;
                    vm.push_root(on_ful);
                    let on_rej = vm.alloc_host_method_rooted(
                        Box::new(move |vm, _this, args| {
                            let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                            close_iter_and_reject(vm, ctx, reason)?;
                            Ok(JsValue::undefined())
                        }),
                        &ctx.roots(),
                    )?;
                    vm.push_root(on_rej);
                    let _ = vm.promise_then(ph, Some(on_ful), Some(on_rej))?;
                    return Ok(false);
                }
                PromiseState::Rejected(r) => {
                    close_iter_and_reject(vm, ctx, r)?;
                    return Ok(false);
                }
                PromiseState::Fulfilled(fv) => {
                    vm.push_root(fv);
                    if let Err(err) = from_async_write_elem(vm, ctx.out, ctx.use_define, index, fv)
                    {
                        let reason = take_error_value(vm, &err);
                        close_iter_and_reject(vm, ctx, reason)?;
                        return Ok(false);
                    }
                    return Ok(true);
                }
            }
        }
        if let Err(err) = from_async_write_elem(vm, ctx.out, ctx.use_define, index, mapped) {
            let reason = take_error_value(vm, &err);
            close_iter_and_reject(vm, ctx, reason)?;
            return Ok(false);
        }
        Ok(true)
    })();
    vm.restore_roots(mark);
    res
}

fn from_async_process_value(
    vm: &mut Vm,
    ctx: FromAsyncCtx,
    index: usize,
    val: JsValue,
) -> EcmaResult<bool> {
    if ctx.is_async_iter {
        return from_async_apply_map_and_push(vm, ctx, index, val);
    }
    if let Some(ph) = match coerce_thenable_to_promise(vm, val) {
        Ok(opt) => opt,
        Err(err) => {
            close_raw_iterator_silent(vm, ctx.iter_val);
            let reason = take_error_value(vm, &err);
            vm.reject_promise(ctx.promise, reason);
            return Ok(false);
        }
    } {
        let state = match vm.heap.promise(ph) {
            Some(p) => p.state.clone(),
            _ => PromiseState::Fulfilled(JsValue::undefined()),
        };
        let mark = vm.save_roots();
        vm.push_root(JsValue::from_handle(ph));
        let res = match state {
            PromiseState::Pending => {
                let on_ful = vm.alloc_host_method_rooted(
                    Box::new(move |vm, _this, args| {
                        let fv = args.first().copied().unwrap_or_else(JsValue::undefined);
                        if from_async_apply_map_and_push(vm, ctx, index, fv)? {
                            from_async_step(vm, ctx, index + 1)?;
                        }
                        Ok(JsValue::undefined())
                    }),
                    &ctx.roots(),
                )?;
                vm.push_root(on_ful);
                let on_rej = vm.alloc_host_method_rooted(
                    Box::new(move |vm, _this, args| {
                        let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                        let rm = vm.save_roots();
                        vm.push_root(JsValue::from_handle(ctx.promise));
                        vm.push_root(reason);
                        close_raw_iterator_silent(vm, ctx.iter_val);
                        vm.reject_promise(ctx.promise, reason);
                        vm.restore_roots(rm);
                        Ok(JsValue::undefined())
                    }),
                    &ctx.roots(),
                )?;
                vm.push_root(on_rej);
                let _ = vm.promise_then(ph, Some(on_ful), Some(on_rej))?;
                Ok(false)
            }
            PromiseState::Rejected(r) => {
                let rm = vm.save_roots();
                vm.push_root(JsValue::from_handle(ctx.promise));
                vm.push_root(r);
                close_raw_iterator_silent(vm, ctx.iter_val);
                vm.reject_promise(ctx.promise, r);
                vm.restore_roots(rm);
                Ok(false)
            }
            PromiseState::Fulfilled(fv) => {
                vm.push_root(fv);
                from_async_apply_map_and_push(vm, ctx, index, fv)
            }
        };
        vm.restore_roots(mark);
        return res;
    }
    from_async_apply_map_and_push(vm, ctx, index, val)
}

fn from_async_handle_step_obj(
    vm: &mut Vm,
    ctx: FromAsyncCtx,
    index: usize,
    step_obj: JsValue,
) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    for r in ctx.roots() {
        vm.push_root(r);
    }
    vm.push_root(step_obj);
    let res = (|| -> EcmaResult<()> {
        match read_iter_result_value(vm, step_obj)? {
            None => {
                from_async_finalize(vm, ctx.promise, ctx.out, ctx.use_define, index)?;
            }
            Some(v) => {
                vm.push_root(v);
                if from_async_process_value(vm, ctx, index, v)? {
                    from_async_step(vm, ctx, index + 1)?;
                }
            }
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    if let Err(err) = res {
        let reason = take_error_value(vm, &err);
        vm.reject_promise(ctx.promise, reason);
    }
    Ok(())
}

fn from_async_step(vm: &mut Vm, ctx: FromAsyncCtx, mut index: usize) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    for r in ctx.roots() {
        vm.push_root(r);
    }
    let res = (|| -> EcmaResult<()> {
        loop {
            if let Err(err) = vm.consume_fuel().and_then(|()| vm.check_stop_signal()) {
                if matches!(err, EcmaError::Timeout) {
                    return Err(err);
                }
                let reason = take_error_value(vm, &err);
                vm.reject_promise(ctx.promise, reason);
                return Ok(());
            }
            let step_result = if let Some(ih) = ctx.iter_val.as_handle()
                && ih.kind() == HeapKind::Iterator
                && crate::builtins::async_from_sync_parts(vm, ih).is_none()
            {
                next_iterator_value(vm, ih)
            } else {
                let next_fn = vm.get_property(ctx.iter_val, "next")?;
                let raw = vm.call_value(next_fn, ctx.iter_val, &[])?;
                if let Some(ph) = raw.as_handle()
                    && ph.kind() == HeapKind::Promise
                {
                    let state = match vm.heap.promise(ph) {
                        Some(p) => p.state.clone(),
                        _ => PromiseState::Fulfilled(JsValue::undefined()),
                    };
                    match state {
                        PromiseState::Pending => {
                            vm.push_root(JsValue::from_handle(ph));
                            let on_ful = vm.alloc_host_method_rooted(
                                Box::new(move |vm, _this, args| {
                                    let step_obj =
                                        args.first().copied().unwrap_or_else(JsValue::undefined);
                                    from_async_handle_step_obj(vm, ctx, index, step_obj)?;
                                    Ok(JsValue::undefined())
                                }),
                                &ctx.roots(),
                            )?;
                            vm.push_root(on_ful);
                            let on_rej = vm.alloc_host_method_rooted(
                                Box::new(move |vm, _this, args| {
                                    let reason =
                                        args.first().copied().unwrap_or_else(JsValue::undefined);
                                    vm.reject_promise(ctx.promise, reason);
                                    Ok(JsValue::undefined())
                                }),
                                &ctx.roots(),
                            )?;
                            vm.push_root(on_rej);
                            let _ = vm.promise_then(ph, Some(on_ful), Some(on_rej))?;
                            return Ok(());
                        }
                        PromiseState::Rejected(r) => {
                            vm.reject_promise(ctx.promise, r);
                            return Ok(());
                        }
                        PromiseState::Fulfilled(step_obj) => read_iter_result_value(vm, step_obj),
                    }
                } else {
                    read_iter_result_value(vm, raw)
                }
            };
            let next_val = match step_result {
                Ok(Some(v)) => v,
                Ok(None) => {
                    from_async_finalize(vm, ctx.promise, ctx.out, ctx.use_define, index)?;
                    return Ok(());
                }
                Err(err) => {
                    let reason = take_error_value(vm, &err);
                    vm.reject_promise(ctx.promise, reason);
                    return Ok(());
                }
            };
            let inner_mark = vm.save_roots();
            vm.push_root(next_val);
            let cont = from_async_process_value(vm, ctx, index, next_val)?;
            vm.restore_roots(inner_mark);
            if !cont {
                return Ok(());
            }
            index += 1;
        }
    })();
    vm.restore_roots(root_mark);
    if let Err(err) = res {
        let reason = take_error_value(vm, &err);
        vm.reject_promise(ctx.promise, reason);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn from_async_array_like_step(
    vm: &mut Vm,
    promise: Handle,
    out: JsValue,
    use_define: bool,
    src: JsValue,
    map_fn: Option<JsValue>,
    this_arg: JsValue,
    mut index: usize,
    len: usize,
) -> EcmaResult<()> {
    let roots = [
        JsValue::from_handle(promise),
        out,
        src,
        this_arg,
        map_fn.unwrap_or_else(JsValue::undefined),
    ];
    let root_mark = vm.save_roots();
    for r in roots {
        vm.push_root(r);
    }
    let res = (|| -> EcmaResult<()> {
        while index < len {
            if index & 0x3FF == 0
                && let Err(err) = vm.consume_fuel().and_then(|()| vm.check_stop_signal())
            {
                if matches!(err, EcmaError::Timeout) {
                    return Err(err);
                }
                let reason = take_error_value(vm, &err);
                vm.reject_promise(promise, reason);
                return Ok(());
            }
            let item = vm.get_property(src, &index.to_string())?;
            let inner_mark = vm.save_roots();
            vm.push_root(item);
            let awaited_prom = match coerce_thenable_to_promise(vm, item) {
                Ok(p) => p,
                Err(err) => {
                    let reason = take_error_value(vm, &err);
                    vm.reject_promise(promise, reason);
                    vm.restore_roots(inner_mark);
                    return Ok(());
                }
            };
            let awaited = if let Some(ph) = awaited_prom {
                vm.push_root(JsValue::from_handle(ph));
                let state = match vm.heap.promise(ph) {
                    Some(p) => p.state.clone(),
                    _ => PromiseState::Fulfilled(JsValue::undefined()),
                };
                match state {
                    PromiseState::Pending => {
                        let on_ful = vm.alloc_host_method_rooted(
                            Box::new(move |vm, _this, args| {
                                let fv = args.first().copied().unwrap_or_else(JsValue::undefined);
                                let final_v = if let Some(mf) = map_fn {
                                    match vm.call_value(
                                        mf,
                                        this_arg,
                                        &[fv, Vm::number_to_value(index as f64)],
                                    ) {
                                        Ok(v) => v,
                                        Err(err) => {
                                            let reason = take_error_value(vm, &err);
                                            vm.reject_promise(promise, reason);
                                            return Ok(JsValue::undefined());
                                        }
                                    }
                                } else {
                                    fv
                                };
                                if let Err(err) =
                                    from_async_write_elem(vm, out, use_define, index, final_v)
                                {
                                    let reason = take_error_value(vm, &err);
                                    vm.reject_promise(promise, reason);
                                    return Ok(JsValue::undefined());
                                }
                                from_async_array_like_step(
                                    vm,
                                    promise,
                                    out,
                                    use_define,
                                    src,
                                    map_fn,
                                    this_arg,
                                    index + 1,
                                    len,
                                )?;
                                Ok(JsValue::undefined())
                            }),
                            &roots,
                        )?;
                        vm.push_root(on_ful);
                        let on_rej = vm.alloc_host_method_rooted(
                            Box::new(move |vm, _this, args| {
                                let reason =
                                    args.first().copied().unwrap_or_else(JsValue::undefined);
                                vm.reject_promise(promise, reason);
                                Ok(JsValue::undefined())
                            }),
                            &roots,
                        )?;
                        vm.push_root(on_rej);
                        let _ = vm.promise_then(ph, Some(on_ful), Some(on_rej))?;
                        vm.restore_roots(inner_mark);
                        return Ok(());
                    }
                    PromiseState::Rejected(r) => {
                        vm.reject_promise(promise, r);
                        vm.restore_roots(inner_mark);
                        return Ok(());
                    }
                    PromiseState::Fulfilled(fv) => {
                        vm.push_root(fv);
                        fv
                    }
                }
            } else {
                item
            };
            let mapped = if let Some(mf) = map_fn {
                match vm.call_value(mf, this_arg, &[awaited, Vm::number_to_value(index as f64)]) {
                    Ok(v) => v,
                    Err(err) => {
                        let reason = take_error_value(vm, &err);
                        vm.reject_promise(promise, reason);
                        vm.restore_roots(inner_mark);
                        return Ok(());
                    }
                }
            } else {
                awaited
            };
            vm.push_root(mapped);
            let mapped_prom = match coerce_thenable_to_promise(vm, mapped) {
                Ok(p) => p,
                Err(err) => {
                    let reason = take_error_value(vm, &err);
                    vm.reject_promise(promise, reason);
                    vm.restore_roots(inner_mark);
                    return Ok(());
                }
            };
            if let Some(ph) = mapped_prom {
                vm.push_root(JsValue::from_handle(ph));
                let state = match vm.heap.promise(ph) {
                    Some(p) => p.state.clone(),
                    _ => PromiseState::Fulfilled(JsValue::undefined()),
                };
                match state {
                    PromiseState::Pending => {
                        let on_ful = vm.alloc_host_method_rooted(
                            Box::new(move |vm, _this, args| {
                                let fv = args.first().copied().unwrap_or_else(JsValue::undefined);
                                if let Err(err) =
                                    from_async_write_elem(vm, out, use_define, index, fv)
                                {
                                    let reason = take_error_value(vm, &err);
                                    vm.reject_promise(promise, reason);
                                    return Ok(JsValue::undefined());
                                }
                                from_async_array_like_step(
                                    vm,
                                    promise,
                                    out,
                                    use_define,
                                    src,
                                    map_fn,
                                    this_arg,
                                    index + 1,
                                    len,
                                )?;
                                Ok(JsValue::undefined())
                            }),
                            &roots,
                        )?;
                        vm.push_root(on_ful);
                        let on_rej = vm.alloc_host_method_rooted(
                            Box::new(move |vm, _this, args| {
                                let reason =
                                    args.first().copied().unwrap_or_else(JsValue::undefined);
                                vm.reject_promise(promise, reason);
                                Ok(JsValue::undefined())
                            }),
                            &roots,
                        )?;
                        vm.push_root(on_rej);
                        let _ = vm.promise_then(ph, Some(on_ful), Some(on_rej))?;
                        vm.restore_roots(inner_mark);
                        return Ok(());
                    }
                    PromiseState::Rejected(r) => {
                        vm.reject_promise(promise, r);
                        vm.restore_roots(inner_mark);
                        return Ok(());
                    }
                    PromiseState::Fulfilled(fv) => {
                        vm.push_root(fv);
                        from_async_write_elem(vm, out, use_define, index, fv)?;
                    }
                }
            } else {
                from_async_write_elem(vm, out, use_define, index, mapped)?;
            }
            vm.restore_roots(inner_mark);
            index += 1;
        }
        from_async_finalize(vm, promise, out, use_define, len)?;
        Ok(())
    })();
    vm.restore_roots(root_mark);
    if let Err(err) = res {
        let reason = take_error_value(vm, &err);
        vm.reject_promise(promise, reason);
    }
    Ok(())
}

fn array_from_async(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let promise = vm.heap.alloc_promise()?;
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    let this_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);

    if let Some(mf) = map_fn
        && !Vm::is_callable_value(mf)
    {
        let err = EcmaError::TypeError("Array.fromAsync mapping function must be callable".into());
        let reason = take_error_value(vm, &err);
        vm.reject_promise(promise, reason);
        return Ok(JsValue::from_handle(promise));
    }
    if src.is_null() || src.is_undefined() {
        let err = EcmaError::TypeError("Cannot convert undefined or null to object".into());
        let reason = take_error_value(vm, &err);
        vm.reject_promise(promise, reason);
        return Ok(JsValue::from_handle(promise));
    }

    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(promise));
    vm.push_root(this);
    vm.push_root(src);
    vm.push_root(this_arg);
    if let Some(mf) = map_fn {
        vm.push_root(mf);
    }
    let res = (|| -> EcmaResult<JsValue> {
        let custom_ctor = is_custom_array_ctor(vm, this);
        let iter_opt = match lookup_from_async_iterator(vm, src) {
            Ok(opt) => opt,
            Err(err) => {
                let reason = take_error_value(vm, &err);
                vm.reject_promise(promise, reason);
                return Ok(JsValue::from_handle(promise));
            }
        };
        let iter_pair = if let Some(pair) = iter_opt {
            Some(pair)
        } else {
            match src.as_handle().map(Handle::kind) {
                Some(HeapKind::Generator | HeapKind::Iterator) => Some((src, false)),
                Some(
                    HeapKind::Array
                    | HeapKind::TypedArray
                    | HeapKind::String
                    | HeapKind::Map
                    | HeapKind::Set,
                ) => match make_iterator_handle(vm, src) {
                    Ok(ih) => Some((JsValue::from_handle(ih), false)),
                    Err(err) => {
                        let reason = take_error_value(vm, &err);
                        vm.reject_promise(promise, reason);
                        return Ok(JsValue::from_handle(promise));
                    }
                },
                _ => None,
            }
        };

        if let Some((iv, is_async_iter)) = iter_pair {
            vm.push_root(iv);
            let out = if custom_ctor {
                match vm.exec_new_with_target(this, &[], None) {
                    Ok(v) => v,
                    Err(err) => {
                        close_raw_iterator_silent(vm, iv);
                        let reason = take_error_value(vm, &err);
                        vm.reject_promise(promise, reason);
                        return Ok(JsValue::from_handle(promise));
                    }
                }
            } else {
                JsValue::from_handle(vm.heap.alloc_array(Vec::new())?)
            };
            vm.push_root(out);
            let (iv, is_async_iter) = if is_async_iter {
                (iv, true)
            } else {
                match vm.make_async_from_sync(iv) {
                    Ok(wrapped) => (wrapped, true),
                    Err(err) => {
                        let reason = take_error_value(vm, &err);
                        vm.reject_promise(promise, reason);
                        return Ok(JsValue::from_handle(promise));
                    }
                }
            };
            vm.push_root(iv);
            let ctx = FromAsyncCtx {
                promise,
                out,
                iter_val: iv,
                map_fn,
                this_arg,
                is_async_iter,
                use_define: custom_ctor,
            };
            if let Err(err) = from_async_step(vm, ctx, 0) {
                let reason = take_error_value(vm, &err);
                vm.reject_promise(promise, reason);
            }
        } else {
            let len = match to_length(vm, src) {
                Ok(l) => l,
                Err(err) => {
                    let reason = take_error_value(vm, &err);
                    vm.reject_promise(promise, reason);
                    return Ok(JsValue::from_handle(promise));
                }
            };
            if len > u32::MAX as usize {
                let err = EcmaError::RangeError("Invalid array length".into());
                let reason = take_error_value(vm, &err);
                vm.reject_promise(promise, reason);
                return Ok(JsValue::from_handle(promise));
            }
            let out = if custom_ctor {
                match vm.exec_new_with_target(this, &[Vm::number_to_value(len as f64)], None) {
                    Ok(v) => v,
                    Err(err) => {
                        let reason = take_error_value(vm, &err);
                        vm.reject_promise(promise, reason);
                        return Ok(JsValue::from_handle(promise));
                    }
                }
            } else {
                JsValue::from_handle(vm.heap.alloc_array(Vec::new())?)
            };
            vm.push_root(out);
            if let Err(err) = from_async_array_like_step(
                vm,
                promise,
                out,
                custom_ctor,
                src,
                map_fn,
                this_arg,
                0,
                len,
            ) {
                let reason = take_error_value(vm, &err);
                vm.reject_promise(promise, reason);
            }
        }
        Ok(JsValue::from_handle(promise))
    })();
    vm.restore_roots(mark);
    res
}

fn array_handle(vm: &Vm, this: JsValue) -> Option<Handle> {
    let h = this.as_handle()?;
    match vm.heap.array(h) {
        Some(_) => Some(h),
        _ => None,
    }
}

#[inline]
fn dense_array_handle(vm: &Vm, this: JsValue) -> Option<Handle> {
    let h = array_handle(vm, this)?;
    if vm.array_props.contains_key(&h) {
        None
    } else {
        Some(h)
    }
}

#[inline]
fn dense_array_len(vm: &Vm, h: Handle) -> Option<usize> {
    vm.heap.array_len(h)
}

#[inline]
fn dense_array_slot(vm: &Vm, h: Handle, idx: usize) -> Option<JsValue> {
    vm.heap.array(h).and_then(|a| a.at(idx))
}

#[inline]
fn read_array_hole(vm: &mut Vm, this: JsValue, idx: usize) -> EcmaResult<Option<JsValue>> {
    let idx_val = JsValue::from_int(idx as i32);
    if !has_property_mop(vm, this, idx_val)? {
        return Ok(None);
    }
    vm.get_index(this, idx_val).map(Some)
}

fn require_object_like(this: JsValue) -> EcmaResult<()> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    Ok(())
}

fn require_mutable_object_like(this: JsValue) -> EcmaResult<()> {
    require_object_like(this)?;
    if this
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::String)
    {
        return Err(EcmaError::TypeError(
            "Cannot assign to read only property 'length' of string".into(),
        ));
    }
    Ok(())
}

fn array_proto_has_index_in_range(vm: &Vm, start: usize, end: usize) -> bool {
    let Some(proto_h) = vm.array_proto() else {
        return false;
    };
    if start >= end || end.saturating_sub(start) > 256 {
        return false;
    }
    (start..end).any(|idx| {
        if let Ok(i) = u32::try_from(idx)
            && i <= crate::atom::MAX_ARRAY_INDEX
        {
            vm.has_property_index_unified(proto_h, i)
        } else {
            vm.has_property(
                JsValue::from_handle(proto_h),
                Vm::number_to_value(idx as f64),
            )
        }
    })
}

const MAX_SAFE_LENGTH: f64 = 9_007_199_254_740_991.0;

fn parse_js_radix(digits: &str, radix: u32) -> f64 {
    if digits.is_empty() {
        return f64::NAN;
    }
    let mut acc = 0.0_f64;
    for ch in digits.chars() {
        let Some(d) = ch.to_digit(radix) else {
            return f64::NAN;
        };
        acc = acc * f64::from(radix) + f64::from(d);
    }
    acc
}

fn parse_js_number(s: &str) -> f64 {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return 0.0;
    }
    if let Some(rest) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return parse_js_radix(rest, 16);
    }
    if let Some(rest) = trimmed
        .strip_prefix("0b")
        .or_else(|| trimmed.strip_prefix("0B"))
    {
        return parse_js_radix(rest, 2);
    }
    if let Some(rest) = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
    {
        return parse_js_radix(rest, 8);
    }
    if trimmed == "Infinity" || trimmed == "+Infinity" {
        return f64::INFINITY;
    }
    if trimmed == "-Infinity" {
        return f64::NEG_INFINITY;
    }
    let bare = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    if bare
        .as_bytes()
        .get(..3)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"inf"))
    {
        return f64::NAN;
    }
    trimmed.parse::<f64>().unwrap_or(f64::NAN)
}

fn is_primitive_value(val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return true;
    };
    matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    )
}

fn to_number_primitive(vm: &Vm, val: JsValue) -> EcmaResult<f64> {
    if let Some(s) = vm.heap.as_str(val) {
        return Ok(parse_js_number(&s));
    }
    if let Some(h) = val.as_handle() {
        match h.kind() {
            HeapKind::Symbol => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a number".into(),
                ));
            }
            HeapKind::BigInt => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a BigInt value to a number".into(),
                ));
            }
            _ => {}
        }
    }
    Ok(vm.to_number(val))
}

fn to_number_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    if is_primitive_value(val) {
        return to_number_primitive(vm, val);
    }
    let mark = vm.save_roots();
    vm.push_root(val);
    let res = (|| -> EcmaResult<f64> {
        if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
            && let Ok(to_prim_sym) = vm.get_property(sym_ctor, "toPrimitive")
            && to_prim_sym
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            let key = vm.to_property_key(to_prim_sym).into_owned();
            let method = vm.get_property(val, &key)?;
            if !method.is_undefined() && !method.is_null() {
                if !Vm::is_callable_value(method) {
                    return Err(EcmaError::TypeError(
                        "Symbol.toPrimitive is not a function".into(),
                    ));
                }
                let hint = vm.heap.alloc_string("number")?;
                let res = vm.call_value(method, val, &[hint])?;
                if !is_primitive_value(res) {
                    return Err(EcmaError::TypeError(
                        "Cannot convert object to primitive value".into(),
                    ));
                }
                return to_number_primitive(vm, res);
            }
        }
        for method_name in ["valueOf", "toString"] {
            let method = vm.get_property(val, method_name)?;
            if Vm::is_callable_value(method) {
                let res = vm.call_value(method, val, &[])?;
                if is_primitive_value(res) {
                    return to_number_primitive(vm, res);
                }
            }
        }
        Err(EcmaError::TypeError(
            "Cannot convert object to primitive value".into(),
        ))
    })();
    vm.restore_roots(mark);
    res
}

fn to_integer_or_infinity(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    let n = to_number_checked(vm, val)?;
    if n.is_nan() || n == 0.0 {
        return Ok(0.0);
    }
    if n.is_infinite() {
        return Ok(n);
    }
    Ok(n.trunc())
}

fn to_length(vm: &mut Vm, this: JsValue) -> EcmaResult<usize> {
    let len_val = vm.get_property(this, "length")?;
    let raw = to_number_checked(vm, len_val)?;
    if raw.is_nan() || raw <= 0.0 {
        Ok(0)
    } else if raw >= MAX_SAFE_LENGTH {
        Ok(MAX_SAFE_LENGTH as usize)
    } else {
        Ok(raw.trunc() as usize)
    }
}

fn has_array_like_index_checked(vm: &mut Vm, this: JsValue, idx: usize) -> EcmaResult<bool> {
    if let Some(s) = vm.heap.as_str(this) {
        return Ok(idx < s.encode_utf16().count());
    }
    if let Some(h) = this.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let mut buf = [0u8; 20];
            let key_str = format_usize_stack(idx, &mut buf);
            let key_val = vm.heap.alloc_string(key_str)?;
            return crate::builtins::proxy::proxy_has(vm, h, key_val);
        }
        if h.kind() == HeapKind::Array
            && vm
                .heap
                .array(h)
                .is_some_and(|a| idx < a.len() && !a[idx].is_empty())
        {
            return Ok(true);
        }
        if let Some(ta) = vm.heap.typed_array(h) {
            let detached = vm.heap.array_buffer(ta.buffer).is_some_and(|b| b.detached);
            if detached || (!ta.auto_length && idx >= ta.length) {
                return Ok(false);
            }
            let width = ta.kind.byte_width();
            let Some(bytes) = vm.heap.buffer_bytes(ta.buffer) else {
                return Ok(false);
            };
            if !ta.auto_length {
                let Some(ta_end) = ta.byte_offset.checked_add(ta.length.saturating_mul(width))
                else {
                    return Ok(false);
                };
                if ta_end > bytes.len() {
                    return Ok(false);
                }
            }
            let Some(end) = ta
                .byte_offset
                .checked_add(idx.saturating_mul(width))
                .and_then(|s| s.checked_add(width))
            else {
                return Ok(false);
            };
            return Ok(end <= bytes.len());
        }
        let mut buf = [0u8; 20];
        let key_str = format_usize_stack(idx, &mut buf);
        if vm.array_props_len > 0
            && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            && vm
                .heap
                .get_property_descriptor(bag, key_str, &vm.shapes)
                .is_some()
        {
            return Ok(true);
        }
        if let Some(proxy_h) = vm.find_proto_proxy_for_has(h, key_str) {
            let key_val = vm.heap.alloc_string(key_str)?;
            return crate::builtins::proxy::proxy_has(vm, proxy_h, key_val);
        }
    }
    vm.has_property_checked(this, Vm::number_to_value(idx as f64))
}

#[inline]
fn format_usize_stack(mut n: usize, buf: &mut [u8; 20]) -> &str {
    if n == 0 {
        buf[19] = b'0';
        return std::str::from_utf8(&buf[19..]).unwrap_or("0");
    }
    let mut i = 20;
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    std::str::from_utf8(&buf[i..]).unwrap_or("0")
}

fn write_array_like_slot(vm: &mut Vm, obj: JsValue, idx: usize, val: JsValue) -> EcmaResult<()> {
    let key = JsValue::from_int(idx as i32);
    if val.is_empty() {
        if !vm.delete_property(obj, key)? {
            return Err(EcmaError::TypeError(format!(
                "Cannot delete property '{idx}' of object"
            )));
        }
    } else {
        vm.set_index_strict(obj, key, val)?;
    }
    Ok(())
}

#[inline]
fn is_default_array_species_fast(vm: &Vm, h: Handle) -> bool {
    if h.kind() != HeapKind::Array
        || vm.array_props.contains_key(&h)
        || (!vm.instance_protos.is_empty() && vm.instance_protos.contains_key(&h))
    {
        return false;
    }
    let Some(proto_h) = vm.array_proto() else {
        return false;
    };
    let proto_idx = vm.heap.cell_proto_index(h);
    if proto_idx != 0 && proto_idx != proto_h.index() {
        return false;
    }
    let Some(default_ctor_h) = vm
        .cur_realm
        .globals
        .get("Array")
        .and_then(|v| v.as_handle())
    else {
        return false;
    };
    let Some(proto_obj) = vm.heap.obj(proto_h) else {
        return false;
    };
    if proto_obj.is_dict() {
        return false;
    }
    let Some(ctor_slot) = vm.shapes.lookup_key(proto_obj.shape(), vm.wk.constructor) else {
        return false;
    };
    if vm
        .shapes
        .slot_attrs(proto_obj.shape(), ctor_slot)
        .is_accessor()
    {
        return false;
    }
    if vm
        .heap
        .get_object_slot(proto_h, ctor_slot)
        .and_then(|v| v.as_handle())
        != Some(default_ctor_h)
    {
        return false;
    }
    let Some(species_key) = vm.wk.symbol_species else {
        return true;
    };
    let Some(bag) = vm
        .heap
        .native_fn(default_ctor_h)
        .and_then(|id| vm.native_props.get(&id.0).copied())
    else {
        return false;
    };
    let Some(bag_obj) = vm.heap.obj(bag) else {
        return false;
    };
    if bag_obj.is_dict() {
        return false;
    }
    let Some(spec_slot) = vm.shapes.lookup_key(bag_obj.shape(), species_key) else {
        return false;
    };
    if vm
        .shapes
        .slot_attrs(bag_obj.shape(), spec_slot)
        .is_accessor()
    {
        return vm
            .heap
            .accessor_pair(bag, species_key, &vm.shapes)
            .and_then(|p| p.getter)
            .is_some_and(|g| vm.is_builtin_fn_addr(g, array_get_species));
    }
    match vm.heap.get_object_slot(bag, spec_slot) {
        Some(v) => v.is_nullish() || v.as_handle() == Some(default_ctor_h),
        None => false,
    }
}

/// Returns `true` when neither `Array.prototype` nor `Object.prototype` has an own
/// `Symbol.isConcatSpreadable` property (or the symbol key has never been interned).
#[inline]
fn proto_has_no_concat_spreadable(vm: &Vm) -> bool {
    let Some((id, _)) = vm
        .symbol_descriptions
        .iter()
        .find(|(_, d)| d.as_deref() == Some("Symbol.isConcatSpreadable"))
    else {
        return true;
    };
    let prefix = crate::vm::SYMBOL_KEY_PREFIX.as_bytes();
    let mut buf = [0u8; 40];
    if prefix.len() >= buf.len() {
        return false;
    }
    buf[..prefix.len()].copy_from_slice(prefix);
    let mut tmp = [0u8; 20];
    let mut pos = tmp.len();
    let mut n = *id;
    if n == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        while n > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    let digits = &tmp[pos..];
    let total = prefix.len() + digits.len();
    if total > buf.len() {
        return false;
    }
    buf[prefix.len()..total].copy_from_slice(digits);
    let Ok(key_str) = std::str::from_utf8(&buf[..total]) else {
        return false;
    };
    let Some(atom) = vm.shapes.atoms.lookup(key_str) else {
        return true;
    };
    let key = crate::atom::PropertyKey::String(atom);
    let Some(arr_proto) = vm.array_proto() else {
        return false;
    };
    let Some(arr_proto_obj) = vm.heap.obj(arr_proto) else {
        return false;
    };
    if arr_proto_obj.is_dict()
        || vm
            .heap
            .get_own_property_key(arr_proto, key, &vm.shapes)
            .is_some()
    {
        return false;
    }
    let Some(obj_proto) = arr_proto_obj.proto() else {
        return true;
    };
    let Some(obj_proto_obj) = vm.heap.obj(obj_proto) else {
        return false;
    };
    !obj_proto_obj.is_dict()
        && obj_proto_obj.proto().is_none()
        && vm
            .heap
            .get_own_property_key(obj_proto, key, &vm.shapes)
            .is_none()
}

#[inline(never)]
fn array_species_create(
    vm: &mut Vm,
    original_array: JsValue,
    length: usize,
) -> EcmaResult<Option<JsValue>> {
    if let Some(h) = original_array.as_handle()
        && is_default_array_species_fast(vm, h)
    {
        return Ok(None);
    }
    if !is_array_value(vm, original_array)? {
        return Ok(None);
    }
    let mark = vm.save_roots();
    vm.push_root(original_array);
    let res = (|| -> EcmaResult<Option<JsValue>> {
        let default_ctor = vm
            .cur_realm
            .globals
            .get("Array")
            .copied()
            .unwrap_or_else(JsValue::undefined);
        let mut ctor = vm.get_property(original_array, "constructor")?;
        vm.push_root(ctor);
        if Vm::is_callable_value(ctor) {
            let ctor_realm = vm.get_function_realm(ctor)?;
            if ctor_realm != vm.current_realm
                && let Some(realm_array) = vm
                    .realm_state(ctor_realm)
                    .and_then(|s| s.globals.get("Array").copied())
                && realm_array.as_handle().is_some()
                && ctor.as_handle() == realm_array.as_handle()
            {
                ctor = JsValue::undefined();
            }
        }
        if !is_primitive_value(ctor)
            && let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
            && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
            && species_sym
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            let species_key = vm.to_property_key(species_sym).into_owned();
            ctor = vm.get_property(ctor, &species_key)?;
            vm.push_root(ctor);
            if ctor.is_null() {
                ctor = JsValue::undefined();
            }
        }
        if ctor.is_undefined() {
            return Ok(None);
        }
        if !Vm::is_callable_value(ctor) {
            return Err(EcmaError::TypeError(
                "Array species constructor is not a constructor".into(),
            ));
        }
        if default_ctor.as_handle().is_some() && ctor.as_handle() == default_ctor.as_handle() {
            return Ok(None);
        }
        let len_val = Vm::number_to_value(length as f64);
        let created = vm.exec_new_with_target(ctor, &[len_val], None)?;
        Ok(Some(created))
    })();
    vm.restore_roots(mark);
    res
}

fn create_data_property_or_throw(
    vm: &mut Vm,
    target: JsValue,
    idx: usize,
    val: JsValue,
) -> EcmaResult<()> {
    let key = idx.to_string();
    let Some(h) = target.as_handle() else {
        return Err(EcmaError::TypeError(
            "Cannot define property on non-object".into(),
        ));
    };
    let attrs = crate::property::PropertyAttributes::new(true, true, true);
    if h.kind() == HeapKind::Proxy {
        let mark = vm.save_roots();
        vm.push_root(target);
        vm.push_root(val);
        let res = (|| -> EcmaResult<()> {
            let desc_h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.push_root(JsValue::from_handle(desc_h));
            vm.define_property(desc_h, "value", val, attrs)?;
            vm.define_property(desc_h, "writable", JsValue::from_bool(true), attrs)?;
            vm.define_property(desc_h, "enumerable", JsValue::from_bool(true), attrs)?;
            vm.define_property(desc_h, "configurable", JsValue::from_bool(true), attrs)?;
            let key_val = vm.heap.alloc_string(&key)?;
            vm.push_root(key_val);
            if !crate::builtins::proxy::proxy_define_property(
                vm,
                h,
                key_val,
                JsValue::from_handle(desc_h),
            )? {
                return Err(EcmaError::TypeError(format!(
                    "Cannot define property {key}"
                )));
            }
            Ok(())
        })();
        vm.restore_roots(mark);
        return res;
    }
    if h.kind() == HeapKind::Array {
        if vm.array_props_len > 0
            && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            && let Some((_, existing)) = vm.heap.get_property_descriptor(bag, &key, &vm.shapes)
        {
            if !existing.attrs.configurable {
                return Err(EcmaError::TypeError(format!(
                    "Cannot redefine property: {key}"
                )));
            }
            vm.define_property(bag, &key, val, attrs)?;
        }
        let grow_len = vm
            .heap
            .update_array_elems(h, |a| {
                let mut grew = false;
                if idx >= a.len() {
                    if idx > 1_000_000 {
                        return Err(EcmaError::RangeError("Invalid array length".into()));
                    }
                    a.resize(idx + 1, JsValue::empty());
                    grew = true;
                }
                a[idx] = val;
                Ok(grew)
            })
            .transpose()?
            .unwrap_or(false);
        if grow_len {
            vm.heap.refresh_fast_meta(h);
        }
        return Ok(());
    }
    vm.define_property(h, &key, val, attrs)
}

fn finish_species_array(
    vm: &mut Vm,
    target: JsValue,
    elems: Vec<JsValue>,
    set_length: bool,
) -> EcmaResult<JsValue> {
    let len = elems.len();
    vm.with_temp_roots(&[target], |vm| {
        for &v in &elems {
            if v.as_handle().is_some() {
                vm.push_root(v);
            }
        }
        for (i, val) in elems.into_iter().enumerate() {
            if !val.is_empty() {
                create_data_property_or_throw(vm, target, i, val)?;
            }
        }
        if set_length {
            vm.set_property(target, "length", Vm::number_to_value(len as f64))?;
        }
        Ok(target)
    })
}

fn resolve_idx(n: f64, len: usize) -> usize {
    if n.is_nan() || n == 0.0 {
        return 0;
    }
    if n.is_infinite() {
        return if n.is_sign_positive() { len } else { 0 };
    }
    let t = n.trunc();
    if t < 0.0 {
        let rem = (len as f64) + t;
        if rem <= 0.0 { 0 } else { rem as usize }
    } else if t >= len as f64 {
        len
    } else {
        t as usize
    }
}

fn is_array_frozen(vm: &Vm, h: Handle) -> bool {
    matches!(
        vm.array_props.get(&h),
        Some(&crate::vm::ArrayPropBag::Obj(bag))
            if vm.heap.obj(bag).is_some_and(|o| o.frozen())
    )
}

fn is_array_non_extensible_or_frozen(vm: &Vm, h: Handle) -> bool {
    matches!(
        vm.array_props.get(&h),
        Some(&crate::vm::ArrayPropBag::Obj(bag))
            if vm.heap.obj(bag).is_some_and(|o| o.frozen() || !o.extensible())
    )
}

fn is_array_length_non_writable(vm: &Vm, h: Handle) -> bool {
    matches!(
        vm.array_props.get(&h),
        Some(&crate::vm::ArrayPropBag::Obj(bag))
            if vm
                .heap
                .get_property_descriptor(bag, "length", &vm.shapes)
                .is_some_and(|(_, d)| !d.attrs.writable)
    )
}

fn is_array_frozen_or_length_non_writable(vm: &Vm, h: Handle) -> bool {
    is_array_frozen(vm, h) || is_array_length_non_writable(vm, h)
}

fn arr_push(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        let cur_len = dense_array_len(vm, h).unwrap_or(0);
        let proto_has_idx = !args.is_empty()
            && array_proto_has_index_in_range(vm, cur_len, cur_len.saturating_add(args.len()));
        if is_array_frozen_or_length_non_writable(vm, h)
            || (!args.is_empty() && !proto_has_idx && is_array_non_extensible_or_frozen(vm, h))
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        if !vm.array_props.contains_key(&h) && !proto_has_idx {
            vm.heap
                .check_budget(args.len().saturating_mul(crate::heap::VALUE_BYTES))?;
            let len = vm
                .heap
                .update_array_elems(h, |elems| {
                    elems.extend_from_slice(args);
                    elems.len()
                })
                .unwrap_or(0);
            return Ok(JsValue::from_int(len as i32));
        }
    }
    require_mutable_object_like(this)?;
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let mut len = to_length(vm, this)?;
    if len.saturating_add(args.len()) > MAX_SAFE_LENGTH as usize {
        return Err(EcmaError::TypeError("Invalid array length".into()));
    }
    for arg in args {
        let mut handled_by_proto = false;
        if let Some(h) = array_handle(vm, this) {
            let mut idx_buf = [0u8; 64];
            let idx_str = crate::vm::format_u64_stack(len as u64, &mut idx_buf);
            let idx_key = u32::try_from(len)
                .ok()
                .filter(|&i| i <= crate::atom::MAX_ARRAY_INDEX)
                .map(crate::atom::PropertyKey::Index);
            let has_own = match vm.heap.array(h) {
                Some(a) => a.get(len).is_some_and(|v| !v.is_empty()),
                _ => false,
            } || matches!(
                vm.array_props.get(&h),
                Some(&crate::vm::ArrayPropBag::Obj(bag))
                    if idx_key.is_some_and(|k| vm.heap.get_own_property_key(bag, k, &vm.shapes).is_some())
            );
            if !has_own {
                let mut cur = vm.array_proto();
                while let Some(proto_h) = cur {
                    if let Some((_, desc)) = vm
                        .heap
                        .get_property_descriptor(proto_h, idx_str, &vm.shapes)
                    {
                        match desc.kind {
                            crate::property::PropertyKind::Accessor { setter, .. } => {
                                if let Some(setter) = setter {
                                    let _ = vm.call_value(setter, this, &[*arg])?;
                                    handled_by_proto = true;
                                    break;
                                }
                                return Err(EcmaError::TypeError(format!(
                                    "Cannot set property '{idx_str}' which has only a getter"
                                )));
                            }
                            crate::property::PropertyKind::Data => {
                                if !desc.attrs.writable {
                                    return Err(EcmaError::TypeError(format!(
                                        "Cannot assign to read only property '{idx_str}'"
                                    )));
                                }
                                break;
                            }
                        }
                    }
                    cur = match vm.heap.obj(proto_h) {
                        Some(o) => o.proto(),
                        _ => None,
                    };
                }
            }
        }
        if !handled_by_proto {
            vm.set_index_strict(this, Vm::number_to_value(len as f64), *arg)?;
        }
        len += 1;
    }
    if let Some(h) = array_handle(vm, this)
        && is_array_frozen_or_length_non_writable(vm, h)
    {
        return Err(EcmaError::TypeError(
            "Cannot modify a non-extensible or frozen array".into(),
        ));
    }
    let new_len = Vm::number_to_value(len as f64);
    vm.set_property(this, "length", new_len)?;
    Ok(new_len)
}

fn arr_pop(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let last_is_hole = vm
            .heap
            .array(h)
            .is_some_and(|elems| elems.last().is_some_and(|v| v.is_empty()));
        if !last_is_hole {
            if is_array_frozen_or_length_non_writable(vm, h) {
                return Err(EcmaError::TypeError(
                    "Cannot modify a non-extensible or frozen array".into(),
                ));
            }
            let popped = vm.heap.update_array_elems(h, |elems| elems.pop()).flatten();
            return Ok(popped.map_or_else(JsValue::undefined, JsValue::or_undefined));
        }
    }
    require_mutable_object_like(this)?;
    let this = to_object_value(vm, this)?;
    let mark = vm.save_roots();
    vm.push_root(this);
    let res = (|| -> EcmaResult<JsValue> {
        let len = to_length(vm, this)?;
        if len == 0 {
            if let Some(h) = array_handle(vm, this)
                && is_array_frozen_or_length_non_writable(vm, h)
            {
                return Err(EcmaError::TypeError(
                    "Cannot modify a non-extensible or frozen array".into(),
                ));
            }
            vm.set_property(this, "length", JsValue::from_int(0))?;
            return Ok(JsValue::undefined());
        }
        let new_len = len - 1;
        let key = Vm::number_to_value(new_len as f64);
        let val = vm.get_index(this, key)?;
        vm.push_root(val);
        if !vm.delete_property(this, key)? {
            return Err(EcmaError::TypeError(
                "Cannot delete non-configurable property".into(),
            ));
        }
        if let Some(h) = array_handle(vm, this)
            && is_array_frozen_or_length_non_writable(vm, h)
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        vm.set_property(this, "length", key)?;
        Ok(val.or_undefined())
    })();
    vm.restore_roots(mark);
    res
}

fn has_property_mop(vm: &mut Vm, this: JsValue, key: JsValue) -> EcmaResult<bool> {
    if let Some(h) = this.as_handle() {
        if h.kind() == HeapKind::Proxy {
            return crate::builtins::proxy_has(vm, h, key);
        }
        let key_str = vm.to_property_key(key).into_owned();
        if let Some(proxy_h) = vm.find_proto_proxy_for_has(h, &key_str) {
            return crate::builtins::proxy_has(vm, proxy_h, key);
        }
    }
    Ok(vm.has_property(this, key))
}

fn arr_unshift(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        if is_array_frozen_or_length_non_writable(vm, h)
            || (!args.is_empty() && is_array_non_extensible_or_frozen(vm, h))
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        let cur_len = dense_array_len(vm, h).unwrap_or(0);
        if args.is_empty()
            || !array_proto_has_index_in_range(vm, 0, cur_len.saturating_add(args.len()))
        {
            vm.heap
                .check_budget(args.len().saturating_mul(crate::heap::VALUE_BYTES))?;
            let len = vm
                .heap
                .update_array_elems(h, |elems| {
                    if !args.is_empty() {
                        elems.splice(0..0, args.iter().copied());
                    }
                    elems.len()
                })
                .unwrap_or(0);
            return Ok(JsValue::from_int(len as i32));
        }
    }
    require_mutable_object_like(this)?;
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    let arg_count = args.len();
    if len.saturating_add(arg_count) > 9_007_199_254_740_991 {
        return Err(EcmaError::TypeError("Invalid array length".into()));
    }
    if arg_count > 0 {
        for (i, k) in (0..len).rev().enumerate() {
            if i & 0x3FF == 0 {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
            }
            let from = Vm::number_to_value(k as f64);
            let to = Vm::number_to_value((k + arg_count) as f64);
            if has_property_mop(vm, this, from)? {
                let val = vm.get_index(this, from)?;
                vm.set_index_strict(this, to, val)?;
            } else if !vm.delete_property(this, to)? {
                return Err(EcmaError::TypeError(format!(
                    "Cannot delete property '{}' of object",
                    k + arg_count
                )));
            }
        }
        for (j, arg) in args.iter().enumerate() {
            vm.set_index_strict(this, Vm::number_to_value(j as f64), *arg)?;
        }
    }
    if let Some(h) = array_handle(vm, this)
        && is_array_frozen_or_length_non_writable(vm, h)
    {
        return Err(EcmaError::TypeError(
            "Cannot modify a non-extensible or frozen array".into(),
        ));
    }
    let new_len = Vm::number_to_value((len + arg_count) as f64);
    vm.set_property(this, "length", new_len)?;
    Ok(new_len)
}

fn arr_shift(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let needs_slow = match vm.heap.array(h) {
            Some(elems) => {
                elems.first().is_some_and(|v| v.is_empty())
                    || (elems.iter().any(|v| v.is_empty())
                        && array_proto_has_index_in_range(vm, 0, elems.len()))
            }
            _ => false,
        };
        if !needs_slow {
            if is_array_frozen_or_length_non_writable(vm, h) {
                return Err(EcmaError::TypeError(
                    "Cannot modify a non-extensible or frozen array".into(),
                ));
            }
            let shifted = vm
                .heap
                .update_array_elems(h, |elems| elems.remove(0))
                .flatten();
            return Ok(shifted.map_or_else(JsValue::undefined, JsValue::or_undefined));
        }
    }
    require_mutable_object_like(this)?;
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    if len == 0 {
        if let Some(h) = array_handle(vm, this)
            && is_array_frozen_or_length_non_writable(vm, h)
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        let len_key = vm.heap.alloc_string("length")?;
        vm.set_index_strict(this, len_key, JsValue::from_int(0))?;
        return Ok(JsValue::undefined());
    }
    let _mark = vm.save_roots();
    vm.push_root(this);
    let first = vm.get_index(this, JsValue::from_int(0))?;
    vm.push_root(first);
    for k in 1..len {
        if k & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        let from = Vm::number_to_value(k as f64);
        let to = Vm::number_to_value((k - 1) as f64);
        if has_property_mop(vm, this, from)? {
            let val = vm.get_index(this, from)?;
            vm.set_index_strict(this, to, val)?;
        } else if !vm.delete_property(this, to)? {
            return Err(EcmaError::TypeError(format!(
                "Cannot delete property '{}' of object",
                k - 1
            )));
        }
    }
    let new_len = Vm::number_to_value((len - 1) as f64);
    if !vm.delete_property(this, new_len)? {
        return Err(EcmaError::TypeError(format!(
            "Cannot delete property '{}' of object",
            len - 1
        )));
    }
    if let Some(h) = array_handle(vm, this)
        && is_array_frozen_or_length_non_writable(vm, h)
    {
        return Err(EcmaError::TypeError(
            "Cannot modify a non-extensible or frozen array".into(),
        ));
    }
    let len_key = vm.heap.alloc_string("length")?;
    vm.set_index_strict(this, len_key, new_len)?;
    Ok(first.or_undefined())
}

#[inline(always)]
fn call_arr_cb(
    vm: &mut Vm,
    cb: JsValue,
    this_arg: JsValue,
    #[cfg(feature = "jit")] fast_cb: &mut Option<Box<crate::vm::FastJsComparator>>,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    #[cfg(feature = "jit")]
    if let Some(fast) = fast_cb.as_deref_mut() {
        return vm.call_fast_callback(fast, cb, args);
    }
    vm.call_compiled_direct(cb, this_arg, args)
}

fn arr_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    let Some(h) = dense_array_handle(vm, this) else {
        return arr_map_slow(vm, this, args, this_arg);
    };
    let len = dense_array_len(vm, h).unwrap_or(0);
    let cb = match args.first().copied() {
        Some(v) if Vm::is_callable_value(v) => v,
        _ => return arr_map_bad_cb(!args.is_empty()),
    };
    if let Some(target) = array_species_create(vm, this, len)? {
        return arr_map_species(vm, this, cb, this_arg, h, len, target);
    }
    if len == 1
        && let Some(raw) = dense_array_slot(vm, h, 0)
        && !raw.is_empty()
    {
        let mapped = vm.call_value(cb, this_arg, &[raw, JsValue::from_int(0), this])?;
        return arr_map_alloc_one(vm, mapped);
    }
    #[cfg(feature = "jit")]
    if len >= 8 {
        return arr_map_dense_jit(vm, this, cb, this_arg, h, len);
    }
    arr_map_dense_multi(vm, this, cb, this_arg, h, len)
}

#[inline(never)]
fn arr_map_alloc_one(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    vm.heap.alloc_array(vec![val]).map(JsValue::from_handle)
}

#[inline(never)]
fn arr_map_dense_multi(
    vm: &mut Vm,
    this: JsValue,
    cb: JsValue,
    this_arg: JsValue,
    h: Handle,
    len: usize,
) -> EcmaResult<JsValue> {
    let mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(this_arg);
    let mut out = vec![JsValue::empty(); len];
    let mut i = 0usize;
    let res = loop {
        if i >= len {
            break vm.heap.alloc_array(out).map(JsValue::from_handle);
        }
        if i & 0x3FF == 0
            && let Err(e) = vm.check_stop_signal()
        {
            break Err(e);
        }
        let elem = match dense_array_slot(vm, h, i) {
            None => break vm.heap.alloc_array(out).map(JsValue::from_handle),
            Some(raw) if raw.is_empty() => match read_array_hole(vm, this, i) {
                Ok(Some(v)) => v,
                Ok(None) => {
                    i += 1;
                    continue;
                }
                Err(e) => break Err(e),
            },
            Some(raw) => raw,
        };
        let mapped = match vm.call_value(cb, this_arg, &[elem, JsValue::from_int(i as i32), this]) {
            Ok(v) => v,
            Err(e) => break Err(e),
        };
        vm.push_root(mapped);
        out[i] = mapped;
        i += 1;
    };
    vm.restore_roots(mark);
    res
}

#[cold]
#[inline(never)]
fn arr_map_bad_cb(has_arg: bool) -> EcmaResult<JsValue> {
    if has_arg {
        Err(EcmaError::TypeError(
            "Array.map callback is not a function".into(),
        ))
    } else {
        Err(EcmaError::TypeError("Array.map requires a callback".into()))
    }
}

#[cfg(feature = "jit")]
#[inline(never)]
fn arr_map_dense_jit(
    vm: &mut Vm,
    this: JsValue,
    cb: JsValue,
    this_arg: JsValue,
    h: crate::value::Handle,
    len: usize,
) -> EcmaResult<JsValue> {
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        let mut out = vec![JsValue::empty(); len];
        let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
        let res = (|| -> EcmaResult<JsValue> {
            for (i, slot) in out.iter_mut().enumerate().take(len) {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                let mapped = call_arr_cb(
                    vm,
                    cb,
                    this_arg,
                    &mut fast_cb,
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                vm.push_root(mapped);
                *slot = mapped;
            }
            let ah = vm.heap.alloc_array(out)?;
            Ok(JsValue::from_handle(ah))
        })();
        if let Some(fast) = fast_cb {
            vm.finish_fast_callback(fast);
        }
        res
    })
}

#[inline(never)]
fn arr_map_species(
    vm: &mut Vm,
    this: JsValue,
    cb: JsValue,
    this_arg: JsValue,
    h: crate::value::Handle,
    len: usize,
    target: JsValue,
) -> EcmaResult<JsValue> {
    vm.with_temp_roots(&[this, cb, this_arg, target], |vm| {
        #[cfg(feature = "jit")]
        let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
        let res = (|| -> EcmaResult<JsValue> {
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                let mapped = call_arr_cb(
                    vm,
                    cb,
                    this_arg,
                    #[cfg(feature = "jit")]
                    &mut fast_cb,
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                vm.push_root(mapped);
                create_data_property_or_throw(vm, target, i, mapped)?;
            }
            Ok(target)
        })();
        #[cfg(feature = "jit")]
        if let Some(fast) = fast_cb {
            vm.finish_fast_callback(fast);
        }
        res
    })
}

#[inline(never)]
fn arr_map_slow(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    this_arg: JsValue,
) -> EcmaResult<JsValue> {
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    let cb = match args.first().copied() {
        Some(v) if Vm::is_callable_value(v) => v,
        _ => return arr_map_bad_cb(!args.is_empty()),
    };
    let species = array_species_create(vm, this, len)?;
    if let Some(target) = species {
        return vm.with_temp_roots(&[this, cb, this_arg, target], |vm| {
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                if !has_array_like_index_checked(vm, this, i)? {
                    continue;
                }
                let key = Vm::number_to_value(i as f64);
                let elem = vm.get_index(this, key)?;
                let mapped = vm.call_value(cb, this_arg, &[elem, key, this])?;
                vm.push_root(mapped);
                create_data_property_or_throw(vm, target, i, mapped)?;
            }
            Ok(target)
        });
    }
    if len > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    vm.heap.check_budget(len.saturating_mul(8))?;
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        let mut out = vec![JsValue::empty(); len];
        for (i, slot) in out.iter_mut().enumerate().take(len) {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            let mapped = vm.call_value(cb, this_arg, &[elem, key, this])?;
            vm.push_root(mapped);
            *slot = mapped;
        }
        let ah = vm.heap.alloc_array(out)?;
        Ok(JsValue::from_handle(ah))
    })
}

fn arr_filter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.filter requires a callback".into()))?;
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.filter callback is not a function".into(),
            ));
        }
        let species = array_species_create(vm, this, 0)?;
        if let Some(target) = species {
            return vm.with_temp_roots(&[this, cb, this_arg, target], |vm| {
                let mut to = 0usize;
                #[cfg(feature = "jit")]
                let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
                let res = (|| -> EcmaResult<JsValue> {
                    for i in 0..len {
                        if i & 0x3FF == 0 {
                            vm.check_stop_signal()?;
                        }
                        let elem = match dense_array_slot(vm, h, i) {
                            None => break,
                            Some(raw) if raw.is_empty() => {
                                let Some(v) = read_array_hole(vm, this, i)? else {
                                    continue;
                                };
                                v
                            }
                            Some(raw) => raw,
                        };
                        vm.push_root(elem);
                        let keep = call_arr_cb(
                            vm,
                            cb,
                            this_arg,
                            #[cfg(feature = "jit")]
                            &mut fast_cb,
                            &[elem, JsValue::from_int(i as i32), this],
                        )?;
                        if vm.is_truthy(keep) {
                            create_data_property_or_throw(vm, target, to, elem)?;
                            to += 1;
                        }
                    }
                    Ok(target)
                })();
                #[cfg(feature = "jit")]
                if let Some(fast) = fast_cb {
                    vm.finish_fast_callback(fast);
                }
                res
            });
        }
        return vm.with_temp_roots(&[this, cb, this_arg], |vm| {
            let mut out = Vec::new();
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
            let res = (|| -> EcmaResult<JsValue> {
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            let Some(v) = read_array_hole(vm, this, i)? else {
                                continue;
                            };
                            v
                        }
                        Some(raw) => raw,
                    };
                    vm.push_root(elem);
                    let keep = call_arr_cb(
                        vm,
                        cb,
                        this_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[elem, JsValue::from_int(i as i32), this],
                    )?;
                    if vm.is_truthy(keep) {
                        out.push(elem);
                    }
                }
                let ah = vm.heap.alloc_array(out)?;
                Ok(JsValue::from_handle(ah))
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.filter requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.filter callback is not a function".into(),
        ));
    }
    let species = array_species_create(vm, this, 0)?;
    if let Some(target) = species {
        return vm.with_temp_roots(&[this, cb, this_arg, target], |vm| {
            let mut to = 0usize;
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                if !has_array_like_index_checked(vm, this, i)? {
                    continue;
                }
                let key = Vm::number_to_value(i as f64);
                let elem = vm.get_index(this, key)?;
                vm.push_root(elem);
                let keep = vm.call_value(cb, this_arg, &[elem, key, this])?;
                if vm.is_truthy(keep) {
                    create_data_property_or_throw(vm, target, to, elem)?;
                    to += 1;
                }
            }
            Ok(target)
        });
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        let mut out = Vec::new();
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            vm.push_root(elem);
            let keep = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if vm.is_truthy(keep) {
                out.push(elem);
            }
        }
        let ah = vm.heap.alloc_array(out)?;
        Ok(JsValue::from_handle(ah))
    })
}

fn arr_reduce(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    if let Some(h) = dense_array_handle(vm, this) {
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.reduce requires a callback".into()))?;
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            let (mut acc, start) = if let Some(init) = args.get(1).copied() {
                (init, 0)
            } else {
                let mut found = None;
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            if let Some(v) = read_array_hole(vm, this, i)? {
                                found = Some((i, v));
                                break;
                            }
                        }
                        Some(raw) => {
                            found = Some((i, raw));
                            break;
                        }
                    }
                }
                if let Some((idx, first)) = found {
                    (first, idx + 1)
                } else {
                    return Err(EcmaError::TypeError(
                        "Reduce of empty array with no initial value".into(),
                    ));
                }
            };
            vm.push_root(acc);
            #[cfg(feature = "jit")]
            let mut fast_cb =
                vm.prepare_fast_callback(cb, JsValue::undefined(), 4, len.saturating_sub(start));
            let res = (|| -> EcmaResult<JsValue> {
                for i in start..len {
                    if (i - start) & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            let Some(v) = read_array_hole(vm, this, i)? else {
                                continue;
                            };
                            v
                        }
                        Some(raw) => raw,
                    };
                    acc = call_arr_cb(
                        vm,
                        cb,
                        JsValue::undefined(),
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[acc, elem, JsValue::from_int(i as i32), this],
                    )?;
                    vm.push_root(acc);
                }
                Ok(acc)
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .filter(|v| Vm::is_callable_value(*v))
        .ok_or_else(|| EcmaError::TypeError("Array.reduce requires a callback".into()))?;
    let init_opt = args.get(1).copied();
    vm.with_temp_roots(&[this, cb], |vm| {
        let (mut acc, start) = if let Some(init) = init_opt {
            (init, 0)
        } else {
            let mut found = None;
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                if has_array_like_index_checked(vm, this, i)? {
                    let key = Vm::number_to_value(i as f64);
                    let first = vm.get_index(this, key)?;
                    found = Some((i, first));
                    break;
                }
            }
            if let Some((idx, first)) = found {
                (first, idx + 1)
            } else {
                return Err(EcmaError::TypeError(
                    "Reduce of empty array with no initial value".into(),
                ));
            }
        };
        vm.push_root(acc);
        for i in start..len {
            if (i - start) & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            acc = vm.call_value(cb, JsValue::undefined(), &[acc, elem, key, this])?;
            vm.push_root(acc);
        }
        Ok(acc)
    })
}

fn arr_reduce_right(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = dense_array_handle(vm, this) {
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.reduceRight callback is not a function".into(),
            ));
        }
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            let (mut acc, start_exclusive) = if let Some(init) = args.get(1).copied() {
                (init, len)
            } else {
                let mut found = None;
                for (iters, i) in (0..len).rev().enumerate() {
                    if iters & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    match dense_array_slot(vm, h, i) {
                        None => continue,
                        Some(raw) if raw.is_empty() => {
                            if let Some(v) = read_array_hole(vm, this, i)? {
                                found = Some((i, v));
                                break;
                            }
                        }
                        Some(raw) => {
                            found = Some((i, raw));
                            break;
                        }
                    }
                }
                if let Some((idx, last)) = found {
                    (last, idx)
                } else {
                    return Err(EcmaError::TypeError(
                        "Reduce of empty array with no initial value".into(),
                    ));
                }
            };
            vm.push_root(acc);
            for (iters, i) in (0..start_exclusive).rev().enumerate() {
                if iters & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let elem = match dense_array_slot(vm, h, i) {
                    None => continue,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                acc = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[acc, elem, JsValue::from_int(i as i32), this],
                )?;
                vm.push_root(acc);
            }
            Ok(acc)
        });
    }
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.reduceRight callback is not a function".into(),
        ));
    }
    let init_opt = args.get(1).copied();
    vm.with_temp_roots(&[this, cb], |vm| {
        let (mut acc, start_exclusive) = if let Some(init) = init_opt {
            (init, len)
        } else {
            let mut found = None;
            for (iters, i) in (0..len).rev().enumerate() {
                if iters & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                if has_array_like_index_checked(vm, this, i)? {
                    let key = Vm::number_to_value(i as f64);
                    let last = vm.get_index(this, key)?;
                    found = Some((i, last));
                    break;
                }
            }
            if let Some((idx, last)) = found {
                (last, idx)
            } else {
                return Err(EcmaError::TypeError(
                    "Reduce of empty array with no initial value".into(),
                ));
            }
        };
        vm.push_root(acc);
        for (iters, i) in (0..start_exclusive).rev().enumerate() {
            if iters & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            acc = vm.call_value(cb, JsValue::undefined(), &[acc, elem, key, this])?;
            vm.push_root(acc);
        }
        Ok(acc)
    })
}

fn arr_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    if let Some(h) = dense_array_handle(vm, this) {
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.forEach requires a callback".into()))?;
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.forEach callback is not a function".into(),
            ));
        }
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb, this_arg], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
            let res = (|| -> EcmaResult<JsValue> {
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            let Some(v) = read_array_hole(vm, this, i)? else {
                                continue;
                            };
                            v
                        }
                        Some(raw) => raw,
                    };
                    let _ = call_arr_cb(
                        vm,
                        cb,
                        this_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[elem, JsValue::from_int(i as i32), this],
                    )?;
                }
                Ok(JsValue::undefined())
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.forEach requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.forEach callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            let _ = vm.call_value(cb, this_arg, &[elem, key, this])?;
        }
        Ok(JsValue::undefined())
    })
}

pub(crate) fn arr_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        let start = match args.first() {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => 0,
        };
        let end = match args.get(1) {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => len,
        };
        let count = end.saturating_sub(start);
        let species = array_species_create(vm, this, count)?;
        let p = vm.heap.cell_proto_index(h);
        let has_custom_proto = (!vm.instance_protos.is_empty()
            && vm.instance_protos.contains_key(&h))
            || (p != 0 && Some(p) != vm.array_proto().map(Handle::index));
        if species.is_none() && count <= crate::heap::INLINE_ARRAY_CAP {
            let mut buf = [JsValue::empty().to_bits(); crate::heap::INLINE_ARRAY_CAP];
            let mut has_hole = false;
            if start < end
                && let Some(elems) = vm.heap.array(h)
            {
                for (i, &v) in elems[start..end].iter().enumerate() {
                    if v.is_empty() {
                        has_hole = true;
                        break;
                    }
                    buf[i] = v.to_bits();
                }
            }
            if has_hole && (has_custom_proto || array_proto_has_index_in_range(vm, start, end)) {
                let mark = vm.save_roots();
                vm.push_root(this);
                let res = (|| -> EcmaResult<JsValue> {
                    let mut live = [JsValue::empty().to_bits(); crate::heap::INLINE_ARRAY_CAP];
                    for (offset, slot) in live[..count].iter_mut().enumerate() {
                        if let Some(v) = read_array_hole(vm, this, start + offset)? {
                            vm.push_root(v);
                            *slot = v.to_bits();
                        }
                    }
                    vm.heap
                        .alloc_inline_array_bits(&live[..count])
                        .map(JsValue::from_handle)
                })();
                vm.restore_roots(mark);
                return res;
            }
            if has_hole
                && start < end
                && let Some(elems) = vm.heap.array(h)
            {
                for (i, &v) in elems[start..end].iter().enumerate() {
                    buf[i] = v.to_bits();
                }
            }
            return vm
                .heap
                .alloc_inline_array_bits(&buf[..count])
                .map(JsValue::from_handle);
        }
        let has_hole = start < end
            && vm
                .heap
                .array(h)
                .is_some_and(|elems| elems[start..end].iter().any(|v| v.is_empty()));
        if has_hole && (has_custom_proto || array_proto_has_index_in_range(vm, start, end)) {
            let mark = vm.save_roots();
            vm.push_root(this);
            if let Some(target) = species {
                vm.push_root(target);
            }
            let res = (|| -> EcmaResult<JsValue> {
                let mut live = Vec::with_capacity(count.min(1024));
                for offset in 0..count {
                    if offset & 0x3FF == 0 {
                        vm.consume_fuel()?;
                        vm.check_stop_signal()?;
                    }
                    if let Some(v) = read_array_hole(vm, this, start + offset)? {
                        vm.push_root(v);
                        live.push(v);
                    } else {
                        live.push(JsValue::empty());
                    }
                }
                if let Some(target) = species {
                    return finish_species_array(vm, target, live, true);
                }
                let out = vm.heap.alloc_array(live)?;
                Ok(JsValue::from_handle(out))
            })();
            vm.restore_roots(mark);
            return res;
        }
        let sliced = if start < end {
            match vm.heap.array(h) {
                Some(elems) => elems[start..end].to_vec(),
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        if let Some(target) = species {
            return finish_species_array(vm, target, sliced, true);
        }
        let out = vm.heap.alloc_array(sliced)?;
        return Ok(JsValue::from_handle(out));
    }

    require_object_like(this)?;
    if let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object)
        && !vm.heap.is_host_collection(h)
        && vm
            .heap
            .host_data::<crate::builtins::ArgumentsData>(h)
            .is_none_or(|d| d.is_unmapped())
        && let Some(len_atom) = vm.shapes.atoms.lookup("length")
        && let Some((shape, len)) = vm.heap.obj(h).and_then(|o| {
            if o.is_dict() {
                return None;
            }
            let shape = o.shape();
            let len_key = crate::atom::PropertyKey::String(len_atom);
            let len_slot = vm.shapes.lookup_key(shape, len_key)?;
            if vm.shapes.slot_attrs(shape, len_slot).is_accessor() {
                return None;
            }
            let len_val = vm.heap.get_object_slot(h, len_slot)?;
            let len = if let Some(n) = len_val.as_int() {
                if n < 0 { 0 } else { n as usize }
            } else {
                let f = len_val.as_f64()?;
                if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= u32::MAX as f64 {
                    f as usize
                } else {
                    return None;
                }
            };
            Some((shape, len))
        })
    {
        let (start, end, same_shape) = if args.is_empty() {
            (0, len, true)
        } else {
            let s = match args.first() {
                Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
                _ => 0,
            };
            let e = match args.get(1) {
                Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
                _ => len,
            };
            let ok = vm
                .heap
                .obj(h)
                .is_some_and(|o| !o.is_dict() && o.shape() == shape);
            (s, e, ok)
        };
        if same_shape {
            let count = end.saturating_sub(start);
            if count == 0 {
                return vm
                    .heap
                    .alloc_inline_array_bits(&[])
                    .map(JsValue::from_handle);
            }
            let keys = vm.shapes.keys(shape);
            let mut all_dense = end <= keys.len();
            if all_dense {
                for (i, &k) in keys[..end].iter().enumerate().skip(start) {
                    if k != crate::atom::PropertyKey::Index(i as u32)
                        || vm.shapes.slot_attrs(shape, i as u32).is_accessor()
                    {
                        all_dense = false;
                        break;
                    }
                }
            }
            if all_dense {
                if count <= crate::heap::INLINE_ARRAY_CAP {
                    let mut buf = [0u64; crate::heap::INLINE_ARRAY_CAP];
                    for (offset, i) in (start..end).enumerate() {
                        buf[offset] = vm
                            .heap
                            .get_object_slot(h, i as u32)
                            .unwrap_or_else(JsValue::undefined)
                            .to_bits();
                    }
                    return vm
                        .heap
                        .alloc_inline_array_bits(&buf[..count])
                        .map(JsValue::from_handle);
                }
                let mut sliced = Vec::with_capacity(count);
                for i in start..end {
                    let val = vm
                        .heap
                        .get_object_slot(h, i as u32)
                        .unwrap_or_else(JsValue::undefined);
                    sliced.push(val);
                }
                return vm.heap.alloc_array(sliced).map(JsValue::from_handle);
            }
        }
    }
    let len = to_length(vm, this)?;
    let start = match args.first() {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => 0,
    };
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => len,
    };
    let count = end.saturating_sub(start);
    if count > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    let species = array_species_create(vm, this, count)?;
    if let Some(target) = species {
        return vm.with_temp_roots(&[this, target], |vm| {
            for i in start..end {
                if (i - start) & 0x3FF == 0 {
                    vm.consume_fuel()?;
                    vm.check_stop_signal()?;
                }
                let elem = vm.get_index(this, Vm::number_to_value(i as f64))?;
                vm.push_root(elem);
                create_data_property_or_throw(vm, target, i - start, elem)?;
            }
            vm.set_property(target, "length", Vm::number_to_value(count as f64))?;
            Ok(target)
        });
    }
    vm.heap.check_budget(count.saturating_mul(8))?;
    let mark = vm.save_roots();
    vm.push_root(this);
    let res = (|| -> EcmaResult<JsValue> {
        let mut sliced = Vec::with_capacity(count.min(1024));
        for i in start..end {
            if (i - start) & 0x3FF == 0 {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
            }
            let elem = vm.get_index(this, Vm::number_to_value(i as f64))?;
            vm.push_root(elem);
            sliced.push(elem);
        }
        let out = vm.heap.alloc_array(sliced)?;
        Ok(JsValue::from_handle(out))
    })();
    vm.restore_roots(mark);
    res
}

std::thread_local! {
    static ACTIVE_JOIN_STACK: std::cell::RefCell<Vec<Handle>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct JoinGuard;

impl Drop for JoinGuard {
    fn drop(&mut self) {
        ACTIVE_JOIN_STACK.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

#[inline]
fn i32_decimal_len(n: i32) -> usize {
    let neg = usize::from(n < 0);
    let mut mag = n.unsigned_abs();
    let mut digits = 1usize;
    while mag >= 10 {
        mag /= 10;
        digits += 1;
    }
    neg + digits
}

#[inline]
fn write_i32_ascii(n: i32, out: &mut [u8]) -> usize {
    let mut tmp = [0u8; 12];
    let mut pos = tmp.len();
    let neg = n < 0;
    let mut mag = n.unsigned_abs();
    if mag == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        while mag > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (mag % 10) as u8;
            mag /= 10;
        }
        if neg {
            pos -= 1;
            tmp[pos] = b'-';
        }
    }
    let slice = &tmp[pos..];
    out[..slice.len()].copy_from_slice(slice);
    slice.len()
}

fn try_arr_join_ascii_fast(
    vm: &mut Vm,
    this: JsValue,
    len: usize,
    args: &[JsValue],
) -> Option<EcmaResult<JsValue>> {
    let arr_h = dense_array_handle(vm, this)?;
    if len == 0 {
        let sep_is_pure = match args.first() {
            None => true,
            Some(v) => {
                v.is_undefined() || v.as_handle().is_some_and(|h| h.kind() == HeapKind::String)
            }
        };
        if sep_is_pure {
            return Some(vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle));
        }
        return None;
    }
    // Fast single-pass path for short ASCII joins (avoids double string lookups and 1 KiB zeroing).
    let mut small_buf = [0u8; 128];
    let short_filled = {
        let sep_bytes: &[u8] = match args.first() {
            None => b",",
            Some(v) if v.is_undefined() => b",",
            Some(v) => {
                let sh = v.as_handle()?;
                if sh.kind() != HeapKind::String || !vm.heap.string_is_ascii(sh) {
                    return None;
                }
                vm.heap.string_as_flat_str(sh)?.as_bytes()
            }
        };
        let elems = vm.heap.array(arr_h)?;
        let mut pos = 0usize;
        let mut overflow = false;
        for i in 0..len {
            if i > 0 && !sep_bytes.is_empty() {
                let end = pos.checked_add(sep_bytes.len())?;
                if end > small_buf.len() {
                    overflow = true;
                    break;
                }
                small_buf[pos..end].copy_from_slice(sep_bytes);
                pos = end;
            }
            let elem = elems.at(i)?;
            if elem.is_empty() {
                return None;
            }
            if elem.is_null() || elem.is_undefined() {
                continue;
            }
            if let Some(n) = elem.as_int() {
                let nlen = i32_decimal_len(n);
                let end = pos.checked_add(nlen)?;
                if end > small_buf.len() {
                    overflow = true;
                    break;
                }
                pos += write_i32_ascii(n, &mut small_buf[pos..]);
                continue;
            }
            if let Some(eh) = elem.as_handle()
                && eh.kind() == HeapKind::String
                && vm.heap.string_is_ascii(eh)
                && let Some(s) = vm.heap.string_as_flat_str(eh)
            {
                let bytes = s.as_bytes();
                let end = pos.checked_add(bytes.len())?;
                if end > small_buf.len() {
                    overflow = true;
                    break;
                }
                small_buf[pos..end].copy_from_slice(bytes);
                pos = end;
                continue;
            }
            return None;
        }
        (!overflow).then_some(pos)
    };
    if let Some(n) = short_filled {
        return Some(
            vm.heap
                .alloc_inline_ascii(&small_buf[..n])
                .map(JsValue::from_handle),
        );
    }
    // Check dense backing and compute exact ASCII byte length in pass 1.
    let mut stack_buf = [0u8; 1024];
    enum FastBuf {
        Stack(usize),
        Heap(Vec<u8>),
    }
    let filled = {
        let sep_bytes: &[u8] = match args.first() {
            None => b",",
            Some(v) if v.is_undefined() => b",",
            Some(v) => {
                let sh = v.as_handle()?;
                if sh.kind() != HeapKind::String || !vm.heap.string_is_ascii(sh) {
                    return None;
                }
                vm.heap.string_as_flat_str(sh)?.as_bytes()
            }
        };
        let elems = vm.heap.array(arr_h)?;
        let mut total_len = 0usize;
        for i in 0..len {
            if i > 0 {
                total_len = total_len.checked_add(sep_bytes.len())?;
            }
            let elem = elems.at(i)?;
            if elem.is_empty() {
                return None;
            }
            if elem.is_null() || elem.is_undefined() {
                continue;
            }
            if let Some(n) = elem.as_int() {
                total_len = total_len.checked_add(i32_decimal_len(n))?;
                continue;
            }
            if let Some(eh) = elem.as_handle()
                && eh.kind() == HeapKind::String
                && vm.heap.string_is_ascii(eh)
                && let Some(s) = vm.heap.string_as_flat_str(eh)
            {
                total_len = total_len.checked_add(s.len())?;
                continue;
            }
            return None;
        }
        if total_len <= stack_buf.len() {
            let mut pos = 0usize;
            for i in 0..len {
                if i > 0 && !sep_bytes.is_empty() {
                    let end = pos + sep_bytes.len();
                    stack_buf[pos..end].copy_from_slice(sep_bytes);
                    pos = end;
                }
                let elem = elems.at(i)?;
                if elem.is_null() || elem.is_undefined() {
                    continue;
                }
                if let Some(n) = elem.as_int() {
                    pos += write_i32_ascii(n, &mut stack_buf[pos..]);
                    continue;
                }
                if let Some(eh) = elem.as_handle()
                    && let Some(s) = vm.heap.string_as_flat_str(eh)
                {
                    let bytes = s.as_bytes();
                    let end = pos + bytes.len();
                    stack_buf[pos..end].copy_from_slice(bytes);
                    pos = end;
                }
            }
            FastBuf::Stack(pos)
        } else {
            let mut out = Vec::new();
            out.try_reserve_exact(total_len).ok()?;
            for i in 0..len {
                if i > 0 && !sep_bytes.is_empty() {
                    out.extend_from_slice(sep_bytes);
                }
                let elem = elems.at(i)?;
                if elem.is_null() || elem.is_undefined() {
                    continue;
                }
                if let Some(n) = elem.as_int() {
                    let mut num_buf = [0u8; 12];
                    let nlen = write_i32_ascii(n, &mut num_buf);
                    out.extend_from_slice(&num_buf[..nlen]);
                    continue;
                }
                if let Some(eh) = elem.as_handle()
                    && let Some(s) = vm.heap.string_as_flat_str(eh)
                {
                    out.extend_from_slice(s.as_bytes());
                }
            }
            FastBuf::Heap(out)
        }
    };
    match filled {
        FastBuf::Stack(n) => Some(
            vm.heap
                .alloc_inline_ascii(&stack_buf[..n])
                .map(JsValue::from_handle),
        ),
        FastBuf::Heap(buf) => Some(vm.heap.alloc_inline_ascii(&buf).map(JsValue::from_handle)),
    }
}

pub(crate) fn arr_join(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    if let Some(res) = try_arr_join_ascii_fast(vm, this, len, args) {
        return res;
    }
    let (sep_str, sep_u16): (String, Option<Vec<u16>>) =
        match args.first().filter(|v| !v.is_undefined()) {
            Some(v) => {
                let sv = vm.to_js_string_value(*v)?;
                if let Some(h) = sv.as_handle()
                    && vm.heap.string_has_lone_surrogate(h)
                {
                    (String::new(), Some(vm.heap.collect_utf16_units(h)))
                } else {
                    (vm.format_value(sv), None)
                }
            }
            None => (",".into(), None),
        };
    let this_handle = this.as_handle();
    if let Some(h) = this_handle {
        let already_active = ACTIVE_JOIN_STACK.with(|stack| {
            let mut s = stack.borrow_mut();
            if s.contains(&h) {
                true
            } else {
                s.push(h);
                false
            }
        });
        if already_active {
            return vm.heap.alloc_string(String::new());
        }
    }
    let _guard = this_handle.map(|_| JoinGuard);
    let mut out_utf8 = String::new();
    let mut out_u16: Option<Vec<u16>> = if sep_u16.is_some() {
        Some(Vec::new())
    } else {
        None
    };
    let sep_units_ref: Vec<u16>;
    let sep_units = match &sep_u16 {
        Some(u) => u.as_slice(),
        None => {
            sep_units_ref = sep_str.encode_utf16().collect();
            sep_units_ref.as_slice()
        }
    };
    for i in 0..len {
        if i & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        if i > 0 {
            if let Some(buf) = out_u16.as_mut() {
                buf.extend_from_slice(sep_units);
            } else {
                out_utf8.push_str(&sep_str);
            }
        }
        let val = if let Some(h) = dense_array_handle(vm, this) {
            match dense_array_slot(vm, h, i) {
                Some(v) if !v.is_empty() => v,
                _ => read_array_hole(vm, this, i)?.unwrap_or_else(JsValue::undefined),
            }
        } else {
            let key = Vm::number_to_value(i as f64);
            vm.get_index(this, key)?
        };
        if val.is_nullish() || val.is_empty() {
            continue;
        }
        if let Some(h) = val.as_handle().filter(|h| h.kind() == HeapKind::String) {
            if vm.heap.string_has_lone_surrogate(h) {
                let buf = out_u16.get_or_insert_with(|| out_utf8.encode_utf16().collect());
                vm.heap.append_utf16_to(h, buf);
                continue;
            }
            if let Some(buf) = out_u16.as_mut() {
                vm.heap.append_utf16_to(h, buf);
                continue;
            }
        }
        let sv = vm.to_js_string_value(val)?;
        if let Some(h) = sv.as_handle() {
            if vm.heap.string_has_lone_surrogate(h) {
                let buf = out_u16.get_or_insert_with(|| out_utf8.encode_utf16().collect());
                vm.heap.append_utf16_to(h, buf);
                continue;
            }
            if let Some(buf) = out_u16.as_mut() {
                vm.heap.append_utf16_to(h, buf);
                continue;
            }
            if let Some(s) = vm.heap.as_str(sv) {
                out_utf8.push_str(&s);
                continue;
            }
        }
        let s = vm.format_value(sv);
        if let Some(buf) = out_u16.as_mut() {
            buf.extend(s.encode_utf16());
        } else {
            out_utf8.push_str(&s);
        }
    }
    if let Some(units) = out_u16 {
        vm.heap
            .alloc_utf16_string_vec(units)
            .map(JsValue::from_handle)
    } else {
        vm.heap.alloc_string(out_utf8)
    }
}

fn arr_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let array = to_object_value(vm, this)?;
    let func = vm.get_property(array, "join")?;
    if Vm::is_callable_value(func) {
        return vm.call_value(func, array, &[]);
    }
    super::object_math::obj_proto_to_string(vm, array, &[])
}

fn arr_to_locale_string(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    if len == 0 {
        return vm.heap.alloc_string(String::new());
    }
    let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
    let options = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(locales);
    vm.push_root(options);
    let res = (|| -> EcmaResult<JsValue> {
        let mut parts = Vec::with_capacity(len.min(1024));
        for i in 0..len {
            let elem = vm.get_index(this, Vm::number_to_value(i as f64))?;
            if elem.is_undefined() || elem.is_null() {
                parts.push(String::new());
            } else {
                let inner_mark = vm.save_roots();
                vm.push_root(elem);
                let step = (|| -> EcmaResult<String> {
                    let method = vm.get_property(elem, "toLocaleString")?;
                    let res = vm.call_value(method, elem, &[locales, options])?;
                    Ok(vm.format_value(res))
                })();
                vm.restore_roots(inner_mark);
                parts.push(step?);
            }
        }
        vm.heap.alloc_string(parts.join(","))
    })();
    vm.restore_roots(mark);
    res
}

fn arr_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (dense, len) = if let Some(h) = dense_array_handle(vm, this) {
        (Some(h), dense_array_len(vm, h).unwrap_or(0))
    } else {
        require_object_like(this)?;
        (None, to_length(vm, this)?)
    };
    if len == 0 {
        return Ok(JsValue::from_bool(false));
    }
    let start = if let Some(from) = args.get(1).copied() {
        let n = to_integer_or_infinity(vm, from)?;
        if n >= len as f64 {
            return Ok(JsValue::from_bool(false));
        }
        let k = if n >= 0.0 { n } else { len as f64 + n };
        k.max(0.0) as usize
    } else {
        0
    };
    if let Some(h) = dense
        && dense_array_handle(vm, this) == Some(h)
    {
        for i in start..len {
            if (i - start) & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let Some(e) = dense_array_slot(vm, h, i) else {
                break;
            };
            if vm.same_value_zero(e.or_undefined(), needle) {
                return Ok(JsValue::from_bool(true));
            }
        }
        return Ok(JsValue::from_bool(false));
    }
    for i in start..len {
        if (i - start) & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        let key = Vm::number_to_value(i as f64);
        let elem = vm.get_index(this, key)?;
        if vm.same_value_zero(elem, needle) {
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn arr_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        if len == 0 {
            return Ok(JsValue::from_int(-1));
        }
        let start = if let Some(from) = args.get(1).copied() {
            let n = to_integer_or_infinity(vm, from)?;
            if n >= len as f64 {
                return Ok(JsValue::from_int(-1));
            }
            let k = if n >= 0.0 { n } else { len as f64 + n };
            k.max(0.0) as usize
        } else {
            0
        };
        let mut scan_from = start;
        if let Some(view) = vm.heap.array(h) {
            let slice = view.as_slice();
            let end = len.min(slice.len());
            let simple_bits = needle.is_undefined()
                || needle.is_null()
                || needle.as_bool().is_some()
                || needle
                    .as_handle()
                    .is_some_and(|nh| !matches!(nh.kind(), HeapKind::String | HeapKind::BigInt));
            if simple_bits && start < end {
                let needle_bits = needle.to_bits();
                let mut found_hole = None;
                for (offset, &e) in slice[start..end].iter().enumerate() {
                    if e.to_bits() == needle_bits {
                        return Ok(JsValue::from_int((start + offset) as i32));
                    }
                    if e.is_empty() {
                        found_hole = Some(start + offset);
                        break;
                    }
                }
                scan_from = match found_hole {
                    Some(idx) => idx,
                    None => end,
                };
            } else if needle.as_int().is_some() && start < end {
                let needle_bits = needle.to_bits();
                let mut fallback_at = None;
                for (offset, &e) in slice[start..end].iter().enumerate() {
                    if e.to_bits() == needle_bits {
                        return Ok(JsValue::from_int((start + offset) as i32));
                    }
                    if e.is_empty() || e.as_f64().is_some() {
                        fallback_at = Some(start + offset);
                        break;
                    }
                }
                scan_from = match fallback_at {
                    Some(idx) => idx,
                    None => end,
                };
            }
        }
        for i in scan_from..len {
            if (i - scan_from) & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let Some(e) = dense_array_slot(vm, h, i) else {
                let key = Vm::number_to_value(i as f64);
                if has_property_mop(vm, this, key)? {
                    let elem = vm.get_index(this, key)?;
                    if vm.strict_eq(elem, needle) {
                        return Ok(key);
                    }
                }
                continue;
            };
            if !e.is_empty() {
                if vm.strict_eq(e, needle) {
                    return Ok(JsValue::from_int(i as i32));
                }
            } else if let Some(v) = read_array_hole(vm, this, i)?
                && vm.strict_eq(v, needle)
            {
                return Ok(JsValue::from_int(i as i32));
            }
        }
        return Ok(JsValue::from_int(-1));
    }
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    if len == 0 {
        return Ok(JsValue::from_int(-1));
    }
    let start = if let Some(from) = args.get(1).copied() {
        let n = to_integer_or_infinity(vm, from)?;
        if n >= len as f64 {
            return Ok(JsValue::from_int(-1));
        }
        let k = if n >= 0.0 { n } else { len as f64 + n };
        k.max(0.0) as usize
    } else {
        0
    };
    for i in start..len {
        if (i - start) & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        if has_array_like_index_checked(vm, this, i)? {
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            if vm.strict_eq(elem, needle) {
                return Ok(Vm::number_to_value(i as f64));
            }
        }
    }
    Ok(JsValue::from_int(-1))
}

fn arr_last_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = dense_array_handle(vm, this) {
        let len_usize = dense_array_len(vm, h).unwrap_or(0);
        if len_usize == 0 {
            return Ok(JsValue::from_int(-1));
        }
        let len = len_usize as isize;
        let start = if let Some(from) = args.get(1).copied() {
            let n = to_integer_or_infinity(vm, from)?;
            if n >= 0.0 {
                if n.is_infinite() {
                    len - 1
                } else {
                    (n as isize).min(len - 1)
                }
            } else if n.is_infinite() {
                -1
            } else {
                len + n as isize
            }
        } else {
            len - 1
        };
        if start < 0 {
            return Ok(JsValue::from_int(-1));
        }
        for (iters, i) in (0..=start as usize).rev().enumerate() {
            if iters & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let Some(e) = dense_array_slot(vm, h, i) else {
                let key = Vm::number_to_value(i as f64);
                if has_property_mop(vm, this, key)? {
                    let elem = vm.get_index(this, key)?;
                    if vm.strict_eq(elem, needle) {
                        return Ok(key);
                    }
                }
                continue;
            };
            if !e.is_empty() {
                if vm.strict_eq(e, needle) {
                    return Ok(JsValue::from_int(i as i32));
                }
            } else if let Some(v) = read_array_hole(vm, this, i)?
                && vm.strict_eq(v, needle)
            {
                return Ok(JsValue::from_int(i as i32));
            }
        }
        return Ok(JsValue::from_int(-1));
    }
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    if len == 0 {
        return Ok(JsValue::from_int(-1));
    }
    let k = if let Some(from) = args.get(1).copied() {
        let n = to_integer_or_infinity(vm, from)?;
        if n >= 0.0 {
            n.min((len - 1) as f64)
        } else {
            len as f64 + n
        }
    } else {
        (len - 1) as f64
    };
    if k < 0.0 {
        return Ok(JsValue::from_int(-1));
    }
    for (iters, i) in (0..=k as usize).rev().enumerate() {
        if iters & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        if has_array_like_index_checked(vm, this, i)? {
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            if vm.strict_eq(elem, needle) {
                return Ok(Vm::number_to_value(i as f64));
            }
        }
    }
    Ok(JsValue::from_int(-1))
}

fn arr_find(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    if let Some(h) = dense_array_handle(vm, this) {
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.find requires a callback".into()))?;
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.find callback is not a function".into(),
            ));
        }
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb, this_arg], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
            let res = (|| -> EcmaResult<JsValue> {
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => JsValue::undefined(),
                        Some(raw) if raw.is_empty() => {
                            read_array_hole(vm, this, i)?.unwrap_or_else(JsValue::undefined)
                        }
                        Some(raw) => raw,
                    };
                    vm.push_root(elem);
                    let ok = call_arr_cb(
                        vm,
                        cb,
                        this_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[elem, JsValue::from_int(i as i32), this],
                    )?;
                    if vm.is_truthy(ok) {
                        return Ok(elem);
                    }
                }
                Ok(JsValue::undefined())
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.find requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.find callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            vm.push_root(elem);
            let ok = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if vm.is_truthy(ok) {
                return Ok(elem);
            }
        }
        Ok(JsValue::undefined())
    })
}

fn arr_find_index(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    if let Some(h) = dense_array_handle(vm, this) {
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.findIndex requires a callback".into()))?;
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.findIndex callback is not a function".into(),
            ));
        }
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb, this_arg], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
            let res = (|| -> EcmaResult<JsValue> {
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => JsValue::undefined(),
                        Some(raw) if raw.is_empty() => {
                            read_array_hole(vm, this, i)?.unwrap_or_else(JsValue::undefined)
                        }
                        Some(raw) => raw,
                    };
                    let ok = call_arr_cb(
                        vm,
                        cb,
                        this_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[elem, JsValue::from_int(i as i32), this],
                    )?;
                    if vm.is_truthy(ok) {
                        return Ok(JsValue::from_int(i as i32));
                    }
                }
                Ok(JsValue::from_int(-1))
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.findIndex requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.findIndex callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            let ok = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if vm.is_truthy(ok) {
                return Ok(key);
            }
        }
        Ok(JsValue::from_int(-1))
    })
}

fn arr_find_last(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.findLast requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.findLast callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for (iters, i) in (0..len).rev().enumerate() {
            if iters & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            vm.push_root(elem);
            let ok = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if vm.is_truthy(ok) {
                return Ok(elem);
            }
        }
        Ok(JsValue::undefined())
    })
}

fn arr_find_last_index(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.findLastIndex requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.findLastIndex callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for (iters, i) in (0..len).rev().enumerate() {
            if iters & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            let ok = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if vm.is_truthy(ok) {
                return Ok(key);
            }
        }
        Ok(JsValue::from_int(-1))
    })
}

fn arr_some(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    if let Some(h) = dense_array_handle(vm, this) {
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.some requires a callback".into()))?;
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.some callback is not a function".into(),
            ));
        }
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb, this_arg], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
            let res = (|| -> EcmaResult<JsValue> {
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            let Some(v) = read_array_hole(vm, this, i)? else {
                                continue;
                            };
                            v
                        }
                        Some(raw) => raw,
                    };
                    let ok = call_arr_cb(
                        vm,
                        cb,
                        this_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[elem, JsValue::from_int(i as i32), this],
                    )?;
                    if vm.is_truthy(ok) {
                        return Ok(JsValue::from_bool(true));
                    }
                }
                Ok(JsValue::from_bool(false))
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.some requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.some callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            let ok = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if vm.is_truthy(ok) {
                return Ok(JsValue::from_bool(true));
            }
        }
        Ok(JsValue::from_bool(false))
    })
}

fn arr_every(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    if let Some(h) = dense_array_handle(vm, this) {
        let cb = args
            .first()
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Array.every requires a callback".into()))?;
        if !Vm::is_callable_value(cb) {
            return Err(EcmaError::TypeError(
                "Array.every callback is not a function".into(),
            ));
        }
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb, this_arg], |vm| {
            #[cfg(feature = "jit")]
            let mut fast_cb = vm.prepare_fast_callback(cb, this_arg, 3, len);
            let res = (|| -> EcmaResult<JsValue> {
                for i in 0..len {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let elem = match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            let Some(v) = read_array_hole(vm, this, i)? else {
                                continue;
                            };
                            v
                        }
                        Some(raw) => raw,
                    };
                    let ok = call_arr_cb(
                        vm,
                        cb,
                        this_arg,
                        #[cfg(feature = "jit")]
                        &mut fast_cb,
                        &[elem, JsValue::from_int(i as i32), this],
                    )?;
                    if !vm.is_truthy(ok) {
                        return Ok(JsValue::from_bool(false));
                    }
                }
                Ok(JsValue::from_bool(true))
            })();
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cb {
                vm.finish_fast_callback(fast);
            }
            res
        });
    }
    let this = to_object_value(vm, this)?;
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.every requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.every callback is not a function".into(),
        ));
    }
    vm.with_temp_roots(&[this, cb, this_arg], |vm| {
        for i in 0..len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            if !has_array_like_index_checked(vm, this, i)? {
                continue;
            }
            let key = Vm::number_to_value(i as f64);
            let elem = vm.get_index(this, key)?;
            let ok = vm.call_value(cb, this_arg, &[elem, key, this])?;
            if !vm.is_truthy(ok) {
                return Ok(JsValue::from_bool(false));
            }
        }
        Ok(JsValue::from_bool(true))
    })
}

fn splice_array_in_place(
    vm: &mut Vm,
    this: JsValue,
    species: Option<JsValue>,
    len: usize,
    start: usize,
    del_count: usize,
    items: &[JsValue],
) -> EcmaResult<JsValue> {
    let insert_count = items.len();
    let mark = vm.save_roots();
    vm.push_root(this);
    if let Some(target) = species {
        vm.push_root(target);
    }
    for &item in items {
        vm.push_root(item);
    }
    let res = (|| -> EcmaResult<JsValue> {
        let removed = if let Some(target) = species {
            for k in 0..del_count {
                if k & 0x3FF == 0 {
                    vm.consume_fuel()?;
                    vm.check_stop_signal()?;
                }
                let idx = start + k;
                let key = Vm::number_to_value(idx as f64);
                if has_array_like_index_checked(vm, this, idx)? {
                    let val = vm.get_index(this, key)?;
                    create_data_property_or_throw(vm, target, k, val)?;
                }
            }
            let len_key = vm.heap.alloc_string("length")?;
            vm.set_index_strict(target, len_key, Vm::number_to_value(del_count as f64))?;
            None
        } else {
            let mut buf = Vec::with_capacity(del_count.min(1024));
            for k in 0..del_count {
                if k & 0x3FF == 0 {
                    vm.consume_fuel()?;
                    vm.check_stop_signal()?;
                }
                let idx = start + k;
                let key = Vm::number_to_value(idx as f64);
                if has_array_like_index_checked(vm, this, idx)? {
                    let val = vm.get_index(this, key)?;
                    vm.push_root(val);
                    buf.push(val);
                } else {
                    buf.push(JsValue::empty());
                }
            }
            Some(buf)
        };
        let new_len = len - del_count + insert_count;
        if insert_count < del_count {
            for k in start..(len - del_count) {
                if (k - start) & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let from_idx = k + del_count;
                let to_idx = k + insert_count;
                let from_key = Vm::number_to_value(from_idx as f64);
                let to_key = Vm::number_to_value(to_idx as f64);
                if has_array_like_index_checked(vm, this, from_idx)? {
                    let val = vm.get_index(this, from_key)?;
                    vm.set_index_strict(this, to_key, val)?;
                } else if !vm.delete_property(this, to_key)? {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot delete property '{to_idx}' of object"
                    )));
                }
            }
            let mut k = len;
            let mut iters = 0usize;
            while k > new_len {
                if iters & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                iters += 1;
                let del_idx = k - 1;
                let del_key = Vm::number_to_value(del_idx as f64);
                if !vm.delete_property(this, del_key)? {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot delete property '{del_idx}' of object"
                    )));
                }
                k -= 1;
            }
        } else if insert_count > del_count {
            let mut k = len - del_count;
            let mut iters = 0usize;
            while k > start {
                if iters & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                iters += 1;
                let from_idx = k + del_count - 1;
                let to_idx = k + insert_count - 1;
                let from_key = Vm::number_to_value(from_idx as f64);
                let to_key = Vm::number_to_value(to_idx as f64);
                if has_array_like_index_checked(vm, this, from_idx)? {
                    let val = vm.get_index(this, from_key)?;
                    vm.set_index_strict(this, to_key, val)?;
                } else if !vm.delete_property(this, to_key)? {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot delete property '{to_idx}' of object"
                    )));
                }
                k -= 1;
            }
        }
        for (i, item) in items.iter().enumerate() {
            let to_key = Vm::number_to_value((start + i) as f64);
            vm.set_index_strict(this, to_key, *item)?;
        }
        let len_key = vm.heap.alloc_string("length")?;
        vm.set_index_strict(this, len_key, Vm::number_to_value(new_len as f64))?;
        if let Some(target) = species {
            Ok(target)
        } else {
            let out = vm.heap.alloc_array(removed.unwrap_or_default())?;
            Ok(JsValue::from_handle(out))
        }
    })();
    vm.restore_roots(mark);
    res
}

fn arr_splice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        let start = match args.first() {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => 0,
        };
        let del_count = match args.get(1) {
            None => len.saturating_sub(start),
            Some(v) => {
                let n = to_integer_or_infinity(vm, *v)?;
                if n <= 0.0 || n.is_nan() {
                    0
                } else {
                    (n.trunc() as usize).min(len.saturating_sub(start))
                }
            }
        };
        let species = array_species_create(vm, this, del_count)?;
        let items = if args.len() > 2 { &args[2..] } else { &[] };
        let range_end = len.max(len.saturating_sub(del_count).saturating_add(items.len()));
        let has_holes_in_tail = vm.heap.array(h).is_some_and(|a| {
            a.as_slice()
                .get(start..len)
                .is_some_and(|s| s.iter().any(|v| v.is_empty()))
        });
        if dense_array_len(vm, h) != Some(len)
            || ((has_holes_in_tail || items.len() > del_count)
                && array_proto_has_index_in_range(vm, start, range_end))
        {
            return splice_array_in_place(vm, this, species, len, start, del_count, items);
        }
        if (del_count > 0 || !items.is_empty()) && is_array_frozen(vm, h) {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        if items.len() != del_count && is_array_length_non_writable(vm, h) {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        if items.len() > del_count && is_array_non_extensible_or_frozen(vm, h) {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        let removed: Vec<JsValue> = if del_count == 1 && items.is_empty() {
            vm.heap
                .update_array_elems(h, |a| match a.remove(start) {
                    Some(v) => vec![v],
                    None => Vec::new(),
                })
                .unwrap_or_default()
        } else {
            vm.heap
                .update_array_elems(h, |a| {
                    a.splice(start..start + del_count, items.iter().copied())
                })
                .unwrap_or_default()
        };
        if let Some(target) = species {
            return finish_species_array(vm, target, removed, true);
        }
        let out = vm.heap.alloc_array(removed)?;
        return Ok(JsValue::from_handle(out));
    }
    let (this, opt_h, len) = if let Some(h) = array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        (this, Some(h), len)
    } else {
        let this = to_object_value(vm, this)?;
        vm.push_root(this);
        let len = to_length(vm, this)?;
        (this, None, len)
    };
    let start = match args.first() {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => 0,
    };
    let (insert_count, del_count) = match args.len() {
        0 => (0, 0),
        1 => (0, len.saturating_sub(start)),
        _ => {
            let n = to_integer_or_infinity(vm, args[1])?;
            let dc = if n <= 0.0 || n.is_nan() {
                0
            } else {
                (n.trunc() as usize).min(len.saturating_sub(start))
            };
            (args.len() - 2, dc)
        }
    };
    if (len as u128) + (insert_count as u128) - (del_count as u128) > MAX_SAFE_LENGTH as u128 {
        return Err(EcmaError::TypeError("Invalid array length".into()));
    }
    let species = array_species_create(vm, this, del_count)?;
    if species.is_none() && del_count > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    let items = if args.len() > 2 { &args[2..] } else { &[] };
    if let Some(h) = opt_h {
        let range_end = len.max(len.saturating_sub(del_count).saturating_add(items.len()));
        if vm.array_props.contains_key(&h)
            || dense_array_len(vm, h) != Some(len)
            || array_proto_has_index_in_range(vm, start, range_end)
        {
            return splice_array_in_place(vm, this, species, len, start, del_count, items);
        }
        if (items.len() != del_count && is_array_length_non_writable(vm, h))
            || ((del_count > 0 || !items.is_empty()) && is_array_frozen(vm, h))
            || (items.len() > del_count && is_array_non_extensible_or_frozen(vm, h))
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        let mut elems = match vm.heap.array(h) {
            Some(a) => a.to_vec(),
            _ => Vec::new(),
        };
        let clamped_len = elems.len();
        let clamped_start = start.min(clamped_len);
        let clamped_del = del_count.min(clamped_len.saturating_sub(clamped_start));
        let removed: Vec<JsValue> = elems
            .splice(
                clamped_start..clamped_start + clamped_del,
                items.iter().copied(),
            )
            .collect();
        vm.heap.update_array_elems(h, |a| a.replace_all(elems));
        if let Some(target) = species {
            return finish_species_array(vm, target, removed, true);
        }
        let out = vm.heap.alloc_array(removed)?;
        return Ok(JsValue::from_handle(out));
    }
    splice_array_in_place(vm, this, species, len, start, del_count, items)
}

fn arr_to_spliced(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let actual_start = match args.first() {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => 0,
    };
    let (insert_count, actual_delete_count) = if args.is_empty() {
        (0, 0)
    } else if args.len() == 1 {
        (0, len.saturating_sub(actual_start))
    } else {
        let n = to_integer_or_infinity(vm, args[1])?;
        let dc = if n <= 0.0 || n.is_nan() {
            0
        } else {
            (n.trunc() as usize).min(len.saturating_sub(actual_start))
        };
        (args.len() - 2, dc)
    };
    let new_len_u128 = (len as u128) + (insert_count as u128) - (actual_delete_count as u128);
    if new_len_u128 > MAX_SAFE_LENGTH as u128 {
        return Err(EcmaError::TypeError("Invalid array length".into()));
    }
    if new_len_u128 > u32::MAX as u128 {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    let new_len = new_len_u128 as usize;
    let items = if args.len() > 2 { &args[2..] } else { &[] };
    let r_start = actual_start.saturating_add(actual_delete_count);

    // Fast path: dense array with no own prop overrides and no holes.
    let fast_elems = dense_array_handle(vm, this).and_then(|h| {
        let a = vm.heap.array(h)?;
        if a.len() != len || a.iter().any(|v| v.is_empty()) {
            return None;
        }
        let mut out_elems = Vec::with_capacity(new_len.min(1024));
        out_elems.extend_from_slice(&a[..actual_start]);
        out_elems.extend_from_slice(items);
        if r_start < len {
            out_elems.extend_from_slice(&a[r_start..len]);
        }
        Some(out_elems)
    });
    if let Some(out_elems) = fast_elems {
        let out = vm.heap.alloc_array(out_elems)?;
        return Ok(JsValue::from_handle(out));
    }

    vm.heap.check_budget(new_len.saturating_mul(8))?;
    let out_h = vm.heap.alloc_array(Vec::with_capacity(new_len.min(1024)))?;
    let out_val = JsValue::from_handle(out_h);
    vm.with_temp_roots(&[this, out_val], |vm| {
        let mut i = 0usize;
        let mut r = r_start;
        while i < actual_start {
            if i & 0x3FF == 0 {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
            }
            let val = vm.get_index(this, Vm::number_to_value(i as f64))?;
            vm.heap.update_array_elems(out_h, |a| a.push(val));
            i += 1;
        }
        for &e in items {
            vm.heap.update_array_elems(out_h, |a| a.push(e));
            i += 1;
        }
        while i < new_len {
            if i & 0x3FF == 0 {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
            }
            let val = vm.get_index(this, Vm::number_to_value(r as f64))?;
            vm.heap.update_array_elems(out_h, |a| a.push(val));
            i += 1;
            r += 1;
        }
        Ok(out_val)
    })
}

#[inline(always)]
fn sort_cmp_is_gt(vm: &mut Vm, res: JsValue) -> EcmaResult<bool> {
    if let Some(i) = res.as_int() {
        Ok(i > 0)
    } else if let Some(n) = res.as_f64() {
        Ok(n > 0.0)
    } else {
        Ok(to_number_checked(vm, res)? > 0.0)
    }
}

#[inline(always)]
fn call_sort_cmp(
    vm: &mut Vm,
    cmp_fn: JsValue,
    #[cfg(feature = "jit")] fast_cmp: &mut Option<Box<crate::vm::FastJsComparator>>,
    a: JsValue,
    b: JsValue,
) -> EcmaResult<JsValue> {
    #[cfg(feature = "jit")]
    if let Some(fast) = fast_cmp.as_deref_mut() {
        return vm.call_fast_cmp(fast, cmp_fn, a, b);
    }
    vm.call_compiled_direct(cmp_fn, JsValue::undefined(), &[a, b])
}

fn merge_sort_with_cmp(
    vm: &mut Vm,
    slice: &mut [JsValue],
    scratch: &mut [JsValue],
    cmp_fn: JsValue,
    #[cfg(feature = "jit")] fast_cmp: &mut Option<Box<crate::vm::FastJsComparator>>,
) -> EcmaResult<()> {
    let len = slice.len();
    if len <= 16 {
        // Stable binary insertion sort minimizes JS comparator invocations on small runs.
        for i in 1..len {
            let key = slice[i];
            let mut lo = 0usize;
            let mut hi = i;
            while lo < hi {
                vm.check_stop_signal()?;
                let mid = lo + (hi - lo) / 2;
                let res = call_sort_cmp(
                    vm,
                    cmp_fn,
                    #[cfg(feature = "jit")]
                    fast_cmp,
                    slice[mid],
                    key,
                )?;
                if sort_cmp_is_gt(vm, res)? {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if lo < i {
                slice.copy_within(lo..i, lo + 1);
                slice[lo] = key;
            }
        }
        return Ok(());
    }
    let mid = len / 2;
    merge_sort_with_cmp(
        vm,
        &mut slice[..mid],
        &mut scratch[..mid],
        cmp_fn,
        #[cfg(feature = "jit")]
        fast_cmp,
    )?;
    merge_sort_with_cmp(
        vm,
        &mut slice[mid..],
        &mut scratch[mid..],
        cmp_fn,
        #[cfg(feature = "jit")]
        fast_cmp,
    )?;
    let mut i = 0usize;
    let mut j = mid;
    let mut k = 0usize;
    while i < mid && j < len {
        let res = call_sort_cmp(
            vm,
            cmp_fn,
            #[cfg(feature = "jit")]
            fast_cmp,
            slice[i],
            slice[j],
        )?;
        if sort_cmp_is_gt(vm, res)? {
            scratch[k] = slice[j];
            j += 1;
        } else {
            scratch[k] = slice[i];
            i += 1;
        }
        k += 1;
    }
    if i < mid {
        slice.copy_within(i..mid, k);
    }
    slice[..k].copy_from_slice(&scratch[..k]);
    Ok(())
}

fn sort_elements(vm: &mut Vm, elems: &mut [JsValue], cmp: Option<JsValue>) -> EcmaResult<()> {
    let mut def_len = 0usize;
    let mut undef_count = 0usize;
    let mut hole_count = 0usize;
    for i in 0..elems.len() {
        let v = elems[i];
        if v.is_empty() {
            hole_count += 1;
        } else if v.is_undefined() {
            undef_count += 1;
        } else {
            if def_len != i {
                elems[def_len] = v;
            }
            def_len += 1;
        }
    }
    if def_len > 1 {
        if let Some(cmp_fn) = cmp {
            let mark = vm.save_roots();
            vm.push_root(cmp_fn);
            for &v in &elems[..def_len] {
                vm.push_root(v);
            }
            let mut scratch = if def_len > 16 {
                vec![JsValue::undefined(); def_len]
            } else {
                Vec::new()
            };
            #[cfg(feature = "jit")]
            let mut fast_cmp = vm.prepare_fast_cmp(cmp_fn, def_len);
            let res = merge_sort_with_cmp(
                vm,
                &mut elems[..def_len],
                &mut scratch,
                cmp_fn,
                #[cfg(feature = "jit")]
                &mut fast_cmp,
            );
            #[cfg(feature = "jit")]
            if let Some(fast) = fast_cmp {
                vm.finish_fast_cmp(fast);
            }
            vm.restore_roots(mark);
            res?;
        } else {
            let mark = vm.save_roots();
            for &v in &elems[..def_len] {
                vm.push_root(v);
            }
            enum SortKey {
                Utf8(String),
                Utf16(Vec<u16>),
            }
            impl SortKey {
                fn cmp_utf16(&self, other: &Self) -> std::cmp::Ordering {
                    match (self, other) {
                        (Self::Utf8(a), Self::Utf8(b)) => a.encode_utf16().cmp(b.encode_utf16()),
                        (Self::Utf16(a), Self::Utf16(b)) => a.cmp(b),
                        (Self::Utf8(a), Self::Utf16(b)) => a.encode_utf16().cmp(b.iter().copied()),
                        (Self::Utf16(a), Self::Utf8(b)) => a.iter().copied().cmp(b.encode_utf16()),
                    }
                }
            }
            let mut keyed: Vec<(SortKey, JsValue)> = Vec::with_capacity(def_len);
            let res = (|| -> EcmaResult<()> {
                for (i, &v) in elems[..def_len].iter().enumerate() {
                    if i & 0x3FF == 0 {
                        vm.check_stop_signal()?;
                    }
                    let sv = vm.to_js_string_value(v)?;
                    let key = if let Some(h) = sv.as_handle()
                        && vm.heap.string_has_lone_surrogate(h)
                    {
                        SortKey::Utf16(vm.heap.collect_utf16_units(h))
                    } else {
                        SortKey::Utf8(vm.format_value(sv))
                    };
                    keyed.push((key, v));
                }
                Ok(())
            })();
            vm.restore_roots(mark);
            res?;
            keyed.sort_by(|a, b| a.0.cmp_utf16(&b.0));
            for (slot, (_, v)) in elems[..def_len].iter_mut().zip(keyed) {
                *slot = v;
            }
        }
    }
    elems[def_len..def_len + undef_count].fill(JsValue::undefined());
    elems[def_len + undef_count..def_len + undef_count + hole_count].fill(JsValue::empty());
    Ok(())
}

fn arr_sort(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cmp_fn) = cmp
        && !Vm::is_callable_value(cmp_fn)
    {
        return Err(EcmaError::TypeError(
            "Array.prototype.sort comparator must be a function or undefined".into(),
        ));
    }
    let (this, opt_h, mut elems, write_via_ops) = if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        if len <= 1 {
            return Ok(this);
        }
        let mut elems = match vm.heap.array(h) {
            Some(a) => a.to_vec(),
            _ => Vec::new(),
        };
        let mut had_proto_hole = false;
        if elems.iter().any(|v| v.is_empty()) {
            let mark = vm.save_roots();
            vm.push_root(this);
            if let Some(cmp_fn) = cmp {
                vm.push_root(cmp_fn);
            }
            for &v in &elems {
                vm.push_root(v);
            }
            let res = (|| -> EcmaResult<()> {
                for (i, slot) in elems.iter_mut().enumerate() {
                    if slot.is_empty()
                        && let Some(val) = read_array_hole(vm, this, i)?
                    {
                        had_proto_hole = true;
                        vm.push_root(val);
                        *slot = val;
                    }
                }
                Ok(())
            })();
            vm.restore_roots(mark);
            res?;
        }
        let has_holes = elems.iter().any(|v| v.is_empty());
        let write_via_ops = had_proto_hole
            || (has_holes && (cmp.is_some() || array_proto_has_index_in_range(vm, 0, elems.len())));
        (this, Some(h), elems, write_via_ops)
    } else {
        let this = to_object_value(vm, this)?;
        let mark = vm.save_roots();
        vm.push_root(this);
        if let Some(cmp_fn) = cmp {
            vm.push_root(cmp_fn);
        }
        let res = (|| -> EcmaResult<(usize, Vec<JsValue>)> {
            let len = to_length(vm, this)?;
            if len <= 1 {
                return Ok((len, Vec::new()));
            }
            let len = len.min(65_535);
            let mut elems = Vec::with_capacity(len.min(1024));
            for i in 0..len {
                if i & 0x3FF == 0 {
                    vm.check_stop_signal()?;
                }
                let key = Vm::number_to_value(i as f64);
                if has_property_mop(vm, this, key)? {
                    let v = vm.get_index(this, key)?;
                    vm.push_root(v);
                    elems.push(v);
                } else {
                    elems.push(JsValue::empty());
                }
            }
            Ok((len, elems))
        })();
        let (len, elems) = match res {
            Ok(pair) => pair,
            Err(err) => {
                vm.restore_roots(mark);
                return Err(err);
            }
        };
        if len <= 1 {
            vm.restore_roots(mark);
            return Ok(this);
        }
        (this, None, elems, true)
    };
    let mark = vm.save_roots();
    vm.push_root(this);
    if let Some(cmp_fn) = cmp {
        vm.push_root(cmp_fn);
    }
    for &v in &elems {
        if !v.is_empty() {
            vm.push_root(v);
        }
    }
    let res = (|| -> EcmaResult<JsValue> {
        sort_elements(vm, &mut elems, cmp)?;
        if !write_via_ops && let Some(h) = opt_h {
            vm.heap.update_array_elems(h, |a| {
                if a.len() == elems.len() {
                    a.replace_all(elems);
                } else {
                    if a.len() < elems.len() {
                        a.resize(elems.len(), JsValue::empty());
                    }
                    for (i, val) in elems.into_iter().enumerate() {
                        a.set(i, val);
                    }
                }
            });
        } else {
            for (i, val) in elems.iter().enumerate() {
                write_array_like_slot(vm, this, i, *val)?;
            }
        }
        Ok(this)
    })();
    vm.restore_roots(mark);
    res
}

fn arr_to_sorted(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cmp_fn) = cmp
        && !Vm::is_callable_value(cmp_fn)
    {
        return Err(EcmaError::TypeError(
            "Array.prototype.toSorted comparator must be a function or undefined".into(),
        ));
    }
    let this = to_object_value(vm, this)?;
    let raw_len = to_length(vm, this)?;
    if raw_len > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    let len = raw_len.min(65_535);
    let mut elems = Vec::with_capacity(len.min(1024));
    let mark = vm.save_roots();
    vm.push_root(this);
    if let Some(cmp_fn) = cmp {
        vm.push_root(cmp_fn);
    }
    for i in 0..len {
        if i & 0x3FF == 0
            && let Err(err) = vm.check_stop_signal()
        {
            vm.restore_roots(mark);
            return Err(err);
        }
        let key = Vm::number_to_value(i as f64);
        match vm.get_index(this, key) {
            Ok(v) => {
                vm.push_root(v);
                elems.push(v);
            }
            Err(err) => {
                vm.restore_roots(mark);
                return Err(err);
            }
        }
    }
    vm.restore_roots(mark);
    sort_elements(vm, &mut elems, cmp)?;
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

fn arr_reverse(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let (len, has_holes) = match vm.heap.array(h) {
            Some(a) => (a.len(), a.iter().any(|v| v.is_empty())),
            _ => (0, false),
        };
        if !has_holes || !array_proto_has_index_in_range(vm, 0, len) {
            if let Some(mut a) = vm.heap.array_mut(h) {
                a.reverse();
            }
            return Ok(this);
        }
    }
    let this = to_object_value(vm, this)?;
    let mark = vm.save_roots();
    vm.push_root(this);
    let res = (|| -> EcmaResult<JsValue> {
        let len = to_length(vm, this)?;
        let middle = len / 2;
        for lower in 0..middle {
            if lower & 0x3FF == 0 {
                vm.consume_fuel()?;
                vm.check_stop_signal()?;
            }
            let inner_mark = vm.save_roots();
            let upper = len - lower - 1;
            let lower_key = Vm::number_to_value(lower as f64);
            let upper_key = Vm::number_to_value(upper as f64);
            let step = (|| -> EcmaResult<()> {
                let lower_exists = has_property_mop(vm, this, lower_key)?;
                let lower_val = if lower_exists {
                    let v = vm.get_index(this, lower_key)?;
                    vm.push_root(v);
                    v
                } else {
                    JsValue::empty()
                };
                let upper_exists = has_property_mop(vm, this, upper_key)?;
                let upper_val = if upper_exists {
                    let v = vm.get_index(this, upper_key)?;
                    vm.push_root(v);
                    v
                } else {
                    JsValue::empty()
                };
                match (lower_exists, upper_exists) {
                    (true, true) => {
                        vm.set_index_strict(this, lower_key, upper_val)?;
                        vm.set_index_strict(this, upper_key, lower_val)?;
                    }
                    (false, true) => {
                        vm.set_index_strict(this, lower_key, upper_val)?;
                        if !vm.delete_property(this, upper_key)? {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot delete property '{upper}' of object"
                            )));
                        }
                    }
                    (true, false) => {
                        if !vm.delete_property(this, lower_key)? {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot delete property '{lower}' of object"
                            )));
                        }
                        vm.set_index_strict(this, upper_key, lower_val)?;
                    }
                    (false, false) => {}
                }
                Ok(())
            })();
            vm.restore_roots(inner_mark);
            step?;
        }
        Ok(this)
    })();
    vm.restore_roots(mark);
    res
}

fn arr_to_reversed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this)
        && let Some(elems) = vm.heap.array(h)
        && !elems.iter().any(|v| v.is_empty())
    {
        let mut rev = elems.to_vec();
        rev.reverse();
        let out = vm.heap.alloc_array(rev)?;
        return Ok(JsValue::from_handle(out));
    }
    require_object_like(this)?;
    let raw_len = to_length(vm, this)?;
    if raw_len > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    let len = raw_len.min(65_535);
    let mut elems = Vec::with_capacity(len.min(1024));
    let mark = vm.save_roots();
    vm.push_root(this);
    let res = (|| -> EcmaResult<()> {
        for k in 0..len {
            if k & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let from = len - k - 1;
            let key = Vm::number_to_value(from as f64);
            let val = vm.get_index(this, key)?;
            vm.push_root(val);
            elems.push(val);
        }
        Ok(())
    })();
    vm.restore_roots(mark);
    res?;
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

fn arr_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = to_object_value(vm, this)?;
    let raw_len = to_length(vm, this)?;
    if raw_len > u32::MAX as usize {
        return Err(EcmaError::RangeError("Invalid array length".into()));
    }
    let len = raw_len.min(65_535);
    let raw = to_integer_or_infinity(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let ilen = len as isize;
    let i = raw.trunc() as isize;
    let idx = if i < 0 { ilen + i } else { i };
    if idx < 0 || idx >= ilen {
        return Err(EcmaError::RangeError("Invalid index for Array.with".into()));
    }
    let idx = idx as usize;
    let value = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let mut elems = Vec::with_capacity(len.min(1024));
    let mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(value);
    for k in 0..len {
        if k & 0x3FF == 0
            && let Err(err) = vm.check_stop_signal()
        {
            vm.restore_roots(mark);
            return Err(err);
        }
        if k == idx {
            elems.push(value);
        } else {
            let key = Vm::number_to_value(k as f64);
            match vm.get_index(this, key) {
                Ok(v) => {
                    vm.push_root(v);
                    elems.push(v);
                }
                Err(err) => {
                    vm.restore_roots(mark);
                    return Err(err);
                }
            }
        }
    }
    vm.restore_roots(mark);
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

fn to_object_value(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    require_object_like(val)?;
    let ctor_name = if val.is_number() {
        Some("Number")
    } else if val.as_bool().is_some() {
        Some("Boolean")
    } else if vm.heap.as_str(val).is_some() {
        Some("String")
    } else {
        None
    };
    if let Some(name) = ctor_name
        && let Some(ctor) = vm.cur_realm.globals.get(name).copied()
    {
        return vm.exec_new_with_target(ctor, &[val], None);
    }
    if val
        .as_handle()
        .is_some_and(|h| matches!(h.kind(), HeapKind::Symbol | HeapKind::BigInt))
        && let Some(obj_ctor) = vm.cur_realm.globals.get("Object").copied()
    {
        return vm.call_value(obj_ctor, JsValue::undefined(), &[val]);
    }
    Ok(val)
}

fn is_concat_spreadable(vm: &mut Vm, val: JsValue) -> EcmaResult<bool> {
    if is_primitive_value(val) {
        return Ok(false);
    }
    if let Some(key) = intrinsic_symbol_key(vm, "Symbol.isConcatSpreadable") {
        let spreadable = vm.get_property(val, &key)?;
        if !spreadable.is_undefined() {
            return Ok(vm.is_truthy(spreadable));
        }
    }
    is_array_value(vm, val)
}

fn arr_concat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(this_h) = dense_array_handle(vm, this)
        && is_default_array_species_fast(vm, this_h)
        && proto_has_no_concat_spreadable(vm)
    {
        let mut all_dense = true;
        let mut total_len = vm.heap.array_len(this_h).unwrap_or(0);
        if vm
            .heap
            .array(this_h)
            .is_none_or(|a| a.as_slice().iter().any(|v| v.is_empty()))
        {
            all_dense = false;
        }
        if all_dense {
            let default_proto_idx = vm.array_proto().map(Handle::index);
            for &arg in args {
                let Some(ah) = dense_array_handle(vm, arg) else {
                    all_dense = false;
                    break;
                };
                let p = vm.heap.cell_proto_index(ah);
                if (p != 0 && Some(p) != default_proto_idx)
                    || (!vm.instance_protos.is_empty() && vm.instance_protos.contains_key(&ah))
                {
                    all_dense = false;
                    break;
                }
                let Some(view) = vm.heap.array(ah) else {
                    all_dense = false;
                    break;
                };
                let slice = view.as_slice();
                if slice.iter().any(|v| v.is_empty()) {
                    all_dense = false;
                    break;
                }
                match total_len.checked_add(slice.len()) {
                    Some(n) if (n as f64) <= MAX_SAFE_LENGTH => total_len = n,
                    _ => {
                        all_dense = false;
                        break;
                    }
                }
            }
        }
        if all_dense {
            if total_len <= crate::heap::INLINE_ARRAY_CAP {
                let mut buf = [0u64; crate::heap::INLINE_ARRAY_CAP];
                let mut pos = 0usize;
                if let Some(view) = vm.heap.array(this_h) {
                    for &v in view.as_slice() {
                        buf[pos] = v.to_bits();
                        pos += 1;
                    }
                }
                for &arg in args {
                    if let Some(ah) = arg.as_handle()
                        && let Some(view) = vm.heap.array(ah)
                    {
                        for &v in view.as_slice() {
                            buf[pos] = v.to_bits();
                            pos += 1;
                        }
                    }
                }
                return vm
                    .heap
                    .alloc_inline_array_bits(&buf[..pos])
                    .map(JsValue::from_handle);
            }
            let mut out = Vec::with_capacity(total_len);
            if let Some(view) = vm.heap.array(this_h) {
                out.extend_from_slice(view.as_slice());
            }
            for &arg in args {
                if let Some(ah) = arg.as_handle()
                    && let Some(view) = vm.heap.array(ah)
                {
                    out.extend_from_slice(view.as_slice());
                }
            }
            return vm.heap.alloc_array(out).map(JsValue::from_handle);
        }
    }
    let this_obj = to_object_value(vm, this)?;
    let species = array_species_create(vm, this_obj, 0)?;
    let mark = vm.save_roots();
    vm.push_root(this_obj);
    if let Some(target) = species {
        vm.push_root(target);
    }
    for &arg in args {
        vm.push_root(arg);
    }
    let res = (|| -> EcmaResult<JsValue> {
        if let Some(target) = species {
            let mut n = 0usize;
            for item in std::iter::once(this_obj).chain(args.iter().copied()) {
                if is_concat_spreadable(vm, item)? {
                    let len = to_length(vm, item)?;
                    if (n.saturating_add(len) as f64) > MAX_SAFE_LENGTH {
                        return Err(EcmaError::TypeError(
                            "Array length exceeds safe integer limit".into(),
                        ));
                    }
                    for k in 0..len {
                        if k & 0x3FF == 0 {
                            vm.check_stop_signal()?;
                        }
                        if has_array_like_index_checked(vm, item, k)? {
                            let key = Vm::number_to_value(k as f64);
                            let elem = vm.get_index(item, key)?;
                            vm.push_root(elem);
                            create_data_property_or_throw(vm, target, n, elem)?;
                        }
                        n += 1;
                    }
                } else {
                    if (n as f64) >= MAX_SAFE_LENGTH {
                        return Err(EcmaError::TypeError(
                            "Array length exceeds safe integer limit".into(),
                        ));
                    }
                    create_data_property_or_throw(vm, target, n, item)?;
                    n += 1;
                }
            }
            let len_key = vm.heap.alloc_string("length")?;
            vm.set_index_strict(target, len_key, Vm::number_to_value(n as f64))?;
            Ok(target)
        } else {
            let mut out = Vec::new();
            for item in std::iter::once(this_obj).chain(args.iter().copied()) {
                if is_concat_spreadable(vm, item)? {
                    let len = to_length(vm, item)?;
                    if (out.len().saturating_add(len) as f64) > MAX_SAFE_LENGTH {
                        return Err(EcmaError::TypeError(
                            "Array length exceeds safe integer limit".into(),
                        ));
                    }
                    for k in 0..len {
                        if k & 0x3FF == 0 {
                            vm.check_stop_signal()?;
                        }
                        if has_array_like_index_checked(vm, item, k)? {
                            let key = Vm::number_to_value(k as f64);
                            let elem = vm.get_index(item, key)?;
                            vm.push_root(elem);
                            out.push(elem);
                        } else {
                            out.push(JsValue::empty());
                        }
                    }
                } else {
                    out.push(item);
                }
            }
            let h = vm.heap.alloc_array(out)?;
            Ok(JsValue::from_handle(h))
        }
    })();
    vm.restore_roots(mark);
    res
}

fn flatten_into_array(
    vm: &mut Vm,
    target: JsValue,
    source: JsValue,
    source_len: usize,
    target_idx: &mut usize,
    depth: usize,
    mapper: Option<(JsValue, JsValue)>,
) -> EcmaResult<()> {
    let mark = vm.save_roots();
    vm.push_root(target);
    vm.push_root(source);
    if let Some((cb, this_arg)) = mapper {
        vm.push_root(cb);
        vm.push_root(this_arg);
    }
    let res = (|| -> EcmaResult<()> {
        for i in 0..source_len {
            if i & 0x3FF == 0 {
                vm.check_stop_signal()?;
            }
            let key = Vm::number_to_value(i as f64);
            if !has_property_mop(vm, source, key)? {
                continue;
            }
            let mut elem = vm.get_index(source, key)?;
            let inner_mark = vm.save_roots();
            vm.push_root(elem);
            let step_res = (|| -> EcmaResult<()> {
                if let Some((cb, this_arg)) = mapper {
                    elem = vm.call_value(cb, this_arg, &[elem, key, source])?;
                    vm.push_root(elem);
                }
                if depth > 0 && is_array_value(vm, elem)? {
                    let inner_len = to_length(vm, elem)?;
                    flatten_into_array(vm, target, elem, inner_len, target_idx, depth - 1, None)?;
                } else {
                    create_data_property_or_throw(vm, target, *target_idx, elem)?;
                    *target_idx += 1;
                }
                Ok(())
            })();
            vm.restore_roots(inner_mark);
            step_res?;
        }
        Ok(())
    })();
    vm.restore_roots(mark);
    res
}

fn arr_flat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    let depth = match args.first().copied() {
        None => 1usize,
        Some(v) if v.is_undefined() => 1usize,
        Some(v) => {
            let n = to_integer_or_infinity(vm, v)?;
            if n.is_infinite() && n > 0.0 {
                64
            } else if n <= 0.0 || n.is_nan() {
                0
            } else {
                (n.trunc() as usize).min(64)
            }
        }
    };
    let target = match array_species_create(vm, this, 0)? {
        Some(t) => t,
        None => JsValue::from_handle(vm.heap.alloc_array(Vec::new())?),
    };
    let mut target_idx = 0usize;
    flatten_into_array(vm, target, this, len, &mut target_idx, depth, None)?;
    Ok(target)
}

fn arr_flat_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    vm.check_native_stack()?;
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.flatMap requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Array.flatMap callback is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or(JsValue::undefined());
    let target = match array_species_create(vm, this, 0)? {
        Some(t) => t,
        None => JsValue::from_handle(vm.heap.alloc_array(Vec::new())?),
    };
    let mut target_idx = 0usize;
    flatten_into_array(
        vm,
        target,
        this,
        len,
        &mut target_idx,
        1,
        Some((cb, this_arg)),
    )?;
    Ok(target)
}

fn arr_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let rel = to_integer_or_infinity(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let k = if rel >= 0.0 { rel } else { len as f64 + rel };
    if k < 0.0 || k >= len as f64 {
        return Ok(JsValue::undefined());
    }
    vm.get_index(this, Vm::number_to_value(k))
}

fn arr_fill(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let len = match vm.heap.array(h) {
            Some(a) => a.len(),
            _ => 0,
        };
        let val = args.first().copied().unwrap_or_else(JsValue::undefined);
        let start = match args.get(1) {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => 0,
        };
        let end = match args.get(2) {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => len,
        };
        if start < end && is_array_frozen(vm, h) {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        let has_holes = vm
            .heap
            .array(h)
            .is_some_and(|a| a.iter().take(end).skip(start).any(|v| v.is_empty()));
        if !has_holes || !array_proto_has_index_in_range(vm, start, end) {
            if let Some(mut a) = vm.heap.array_mut(h) {
                for slot in a.iter_mut().take(end).skip(start) {
                    *slot = val;
                }
            }
            return Ok(this);
        }
    }
    if let Some(h) = array_handle(vm, this) {
        let len = vm.array_logical_len(h);
        let val = args.first().copied().unwrap_or_else(JsValue::undefined);
        let start = match args.get(1) {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => 0,
        };
        let end = match args.get(2) {
            Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
            _ => len,
        };
        let fill_count = end.saturating_sub(start);
        if fill_count > 0
            && fill_count.saturating_mul(8) >= len
            && !is_array_frozen(vm, h)
            && !array_proto_has_index_in_range(vm, start, end)
            && vm.try_promote_sparse_array_to_dense(h, false)?
        {
            if let Some(mut a) = vm.heap.array_mut(h) {
                for slot in a.iter_mut().take(end).skip(start) {
                    *slot = val;
                }
            }
            return Ok(this);
        }
    }
    let this = to_object_value(vm, this)?;
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let _mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(val);
    let len = to_length(vm, this)?;
    let start = match args.get(1) {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => 0,
    };
    let end = match args.get(2) {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => len,
    };
    for i in start..end {
        if (i - start) & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        vm.set_index_strict(this, Vm::number_to_value(i as f64), val)?;
    }
    Ok(this)
}

fn arr_copy_within(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let this = to_object_value(vm, this)?;
    let _mark = vm.save_roots();
    vm.push_root(this);
    let len = to_length(vm, this)?;
    let target = resolve_idx(
        to_integer_or_infinity(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?,
        len,
    );
    let start = resolve_idx(
        to_integer_or_infinity(vm, args.get(1).copied().unwrap_or_else(JsValue::undefined))?,
        len,
    );
    let end = match args.get(2) {
        Some(v) if !v.is_undefined() => resolve_idx(to_integer_or_infinity(vm, *v)?, len),
        _ => len,
    };
    let count = end.saturating_sub(start).min(len.saturating_sub(target));
    if count == 0 {
        return Ok(this);
    }
    if let Some(h) = dense_array_handle(vm, this)
        && !is_array_frozen(vm, h)
        && let Some(mut a) = vm.heap.array_mut(h)
        && start + count <= a.len()
        && target + count <= a.len()
    {
        a.copy_within(start..start + count, target);
        return Ok(this);
    }
    let (mut from, mut to, backward) = if start < target && target < start + count {
        (start + count - 1, target + count - 1, true)
    } else {
        (start, target, false)
    };
    for iters in 0..count {
        if iters & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        let from_key = Vm::number_to_value(from as f64);
        let to_key = Vm::number_to_value(to as f64);
        let from_present = has_array_like_index_checked(vm, this, from)?;
        if from_present {
            let from_val = vm.get_index(this, from_key)?;
            vm.set_index_strict(this, to_key, from_val)?;
        } else if !vm.delete_property(this, to_key)? {
            return Err(EcmaError::TypeError(
                "Cannot delete non-configurable property".into(),
            ));
        }
        if backward {
            from = from.saturating_sub(1);
            to = to.saturating_sub(1);
        } else {
            from += 1;
            to += 1;
        }
    }
    Ok(this)
}

fn arr_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_object_like(this)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::ArrayLike {
            target: this,
            next_index: 0,
            kind: ArrayIterKind::Entries,
            exhausted: false,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

fn arr_keys(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_object_like(this)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::ArrayLike {
            target: this,
            next_index: 0,
            kind: ArrayIterKind::Keys,
            exhausted: false,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

pub(crate) fn arr_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    require_object_like(this)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::ArrayLike {
            target: this,
            next_index: 0,
            kind: ArrayIterKind::Values,
            exhausted: false,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    fn eval_str(src: &str) -> String {
        let mut realm = Realm::new().expect("realm init");
        let val = realm.eval(src).expect("eval ok");
        realm.format_value(val)
    }

    #[test]
    fn unshift_prepends_in_order_and_returns_length() {
        assert_eq!(
            eval_str("const a = [2, 3]; const len = a.unshift(0, 1); len + ':' + a.join(',')"),
            "4:0,1,2,3"
        );
        assert_eq!(eval_str("const a = [1, 2]; a.unshift()"), "2");
        assert_eq!(
            eval_str("const a = []; a.unshift('x', 'y') + ':' + a.join(',')"),
            "2:x,y"
        );
    }

    #[test]
    fn shift_removes_first_or_returns_undefined() {
        assert_eq!(
            eval_str("const a = [10, 20, 30]; a.shift() + ':' + a.join(',')"),
            "10:20,30"
        );
        assert_eq!(eval_str("[].shift()"), "undefined");
    }

    #[test]
    fn to_string_joins_with_comma() {
        assert_eq!(eval_str("[1, null, undefined, 4].toString()"), "1,,,4");
    }

    #[test]
    fn last_index_of_searches_backward() {
        assert_eq!(eval_str("[1, 2, 3, 2, 1].lastIndexOf(2)"), "3");
        assert_eq!(eval_str("[1, 2, 3, 2, 1].lastIndexOf(2, 2)"), "1");
        assert_eq!(eval_str("[1, 2, 3, 2, 1].lastIndexOf(2, -3)"), "1");
        assert_eq!(eval_str("[1, 2, 3].lastIndexOf(9)"), "-1");
        assert_eq!(eval_str("[].lastIndexOf(1)"), "-1");
    }

    #[test]
    fn reduce_right_folds_from_end() {
        assert_eq!(
            eval_str("['a', 'b', 'c'].reduceRight((acc, x) => acc + x)"),
            "cba"
        );
        assert_eq!(
            eval_str("[1, 2, 3].reduceRight((acc, x) => acc + x, 10)"),
            "16"
        );
    }

    #[test]
    fn array_is_array_unwraps_proxies() {
        assert_eq!(eval_str("Array.isArray(new Proxy([], {}))"), "true");
        assert_eq!(
            eval_str("Array.isArray(new Proxy(new Proxy([], {}), {}))"),
            "true"
        );
        assert_eq!(eval_str("Array.isArray(new Proxy({}, {}))"), "false");
        assert_eq!(
            eval_str(
                r#"
                let res = "no-error";
                const r = Proxy.revocable([], {});
                r.revoke();
                try {
                    Array.isArray(r.proxy);
                } catch (e) {
                    res = e.name;
                }
                res;
                "#
            ),
            "TypeError"
        );
    }

    #[test]
    fn tagged_template_object_caching_and_gc() {
        let mut realm = crate::Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                function f(x) { return ((s) => s)`a${x}b`; }
                function g1() { return ((s) => s)`hello`; }
                function g2() { return ((s) => s)`hello`; }
                const t1 = f(1);
                const t2 = f(2);
                globalThis.__t1 = t1;
                t1 === t2
                    && t1.raw === t2.raw
                    && t1.hasOwnProperty("raw")
                    && g1() !== g2()
                    && g1() === g1();
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
        let _ = realm.collect_garbage();
        let after_gc = realm
            .eval(
                r#"
                for (let i = 0; i < 50; i++) { const tmp = { a: i, b: [i, i + 1] }; }
                globalThis.__t1 === f(3) && globalThis.__t1.raw === f(4).raw;
                "#,
            )
            .expect("eval after gc");
        assert_eq!(after_gc.as_bool(), Some(true));
    }

    #[test]
    fn array_sort_stable_merge_and_partition() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                // Stability across >= 32 elements with comparator merge sort
                const items = [];
                for (let i = 0; i < 40; i++) {
                    items.push({ k: i % 5, id: i });
                }
                items.sort((a, b) => a.k - b.k);
                let stableOk = true;
                for (let i = 1; i < items.length; i++) {
                    if (items[i].k < items[i - 1].k) stableOk = false;
                    if (items[i].k === items[i - 1].k && items[i].id < items[i - 1].id) stableOk = false;
                }

                // Partition [defined] ++ [undefined] ++ [holes] for comparator sort
                const sparseCmp = [3, 0, undefined, 1, 0, 2, undefined];
                delete sparseCmp[1];
                delete sparseCmp[4];
                sparseCmp.sort((a, b) => a - b);
                const cmpPartOk = sparseCmp.length === 7
                    && sparseCmp[0] === 1 && sparseCmp[1] === 2 && sparseCmp[2] === 3
                    && sparseCmp[3] === undefined && sparseCmp[4] === undefined
                    && (3 in sparseCmp) && (4 in sparseCmp)
                    && !(5 in sparseCmp) && !(6 in sparseCmp);

                // Partition [defined] ++ [undefined] ++ [holes] for default ToString sort
                const sparseDef = [10, 0, undefined, 2, 0, 1, undefined];
                delete sparseDef[1];
                delete sparseDef[4];
                sparseDef.sort();
                const defPartOk = sparseDef.length === 7
                    && sparseDef[0] === 1 && sparseDef[1] === 10 && sparseDef[2] === 2
                    && sparseDef[3] === undefined && sparseDef[4] === undefined
                    && (3 in sparseDef) && (4 in sparseDef)
                    && !(5 in sparseDef) && !(6 in sparseDef);

                // Comparator throw propagates cleanly
                let threw = false;
                try {
                    [3, 1, 2].sort(() => { throw new RangeError("boom"); });
                } catch (e) {
                    threw = e instanceof RangeError;
                }

                stableOk && cmpPartOk && defPartOk && threw;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn array_hof_inherited_hole_and_mutation() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                Array.prototype[1] = 42;
                let protoOk = false;
                try {
                    const sparse = [10, 0, 30];
                    delete sparse[1];
                    const mapped = sparse.map(x => x + 1);
                    const sum = sparse.reduce((a, b) => a + b, 0);
                    const found = sparse.find(x => x === 42);
                    const foundIdx = sparse.findIndex(x => x === 42);
                    protoOk = mapped[0] === 11 && mapped[1] === 43 && mapped[2] === 31
                        && sum === 82
                        && found === 42
                        && foundIdx === 1;
                } finally {
                    delete Array.prototype[1];
                }

                // Callback shrinking this.length must not visit deleted trailing elements
                const shrink = [1, 2, 3, 4];
                const seen = [];
                shrink.forEach((v, i, a) => {
                    seen.push(v);
                    if (i === 0) a.length = 2;
                });
                const shrinkOk = seen.length === 2 && seen[0] === 1 && seen[1] === 2;

                protoOk && shrinkOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }
}
