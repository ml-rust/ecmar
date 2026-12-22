//! `Promise`, `Map`, and `Set` constructors and prototype methods.

use crate::builtins::iterator::collect_iterable;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{CollectionKeyRef, HeapObject, JsSet};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

pub(crate) fn install_promise(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let then_fn = vm.alloc_builtin(promise_then)?;
    let catch_fn = vm.alloc_builtin(promise_catch)?;
    let finally_fn = vm.alloc_builtin(promise_finally)?;
    let _ = vm
        .heap
        .set_property(proto, "then", then_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "catch", catch_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "finally", finally_fn, &mut vm.shapes)?;

    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::HostCtor {
        ctor: Box::new(promise_ctor),
        prototype: proto,
    });
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let resolve_fn = vm.alloc_builtin(promise_resolve)?;
    let reject_fn = vm.alloc_builtin(promise_reject)?;
    let all_fn = vm.alloc_builtin(promise_all)?;
    let race_fn = vm.alloc_builtin(promise_race)?;
    let all_settled_fn = vm.alloc_builtin(promise_all_settled)?;
    let any_fn = vm.alloc_builtin(promise_any)?;
    let with_resolvers_fn = vm.alloc_builtin(promise_with_resolvers)?;
    vm.set_native_prop(id.0, "resolve", resolve_fn)?;
    vm.set_native_prop(id.0, "reject", reject_fn)?;
    vm.set_native_prop(id.0, "all", all_fn)?;
    vm.set_native_prop(id.0, "race", race_fn)?;
    vm.set_native_prop(id.0, "allSettled", all_settled_fn)?;
    vm.set_native_prop(id.0, "any", any_fn)?;
    vm.set_native_prop(id.0, "withResolvers", with_resolvers_fn)?;
    vm.set_native_prop(id.0, "prototype", JsValue::from_handle(proto))?;
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm.heap.define_property(
        proto,
        "constructor",
        JsValue::from_handle(ctor_handle),
        non_enum,
        &mut vm.shapes,
    )?;
    vm.globals
        .insert("Promise".into(), JsValue::from_handle(ctor_handle));
    Ok(())
}

fn promise_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let executor = args.first().copied().unwrap_or_else(JsValue::undefined);
    if executor
        .as_handle()
        .is_none_or(|h| !matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn))
    {
        return Err(EcmaError::TypeError(
            "Promise resolver is not a function".into(),
        ));
    }
    let promise = vm.heap.alloc_promise()?;
    let promise_val = JsValue::from_handle(promise);
    let res_promise = promise;
    let resolve_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            let val = args.first().copied().unwrap_or_else(JsValue::undefined);
            vm.fulfill_promise(res_promise, val);
            Ok(JsValue::undefined())
        }),
        &[promise_val],
    )?;
    let rej_promise = promise;
    let reject_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
            vm.reject_promise(rej_promise, reason);
            Ok(JsValue::undefined())
        }),
        &[promise_val],
    )?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(promise));
    vm.push_root(resolve_fn);
    vm.push_root(reject_fn);
    let call_res = vm.call_value(executor, JsValue::undefined(), &[resolve_fn, reject_fn]);
    vm.restore_roots(root_mark);
    if let Err(err) = call_res {
        let reason = if let Some(exc) = vm.pending_exception.take() {
            exc
        } else {
            vm.heap.alloc_string(err.to_string())?
        };
        vm.reject_promise(promise, reason);
    }
    Ok(JsValue::from_handle(promise))
}

fn promise_resolve(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let p = vm.heap.alloc_promise()?;
    vm.fulfill_promise(p, val);
    Ok(JsValue::from_handle(p))
}

fn promise_reject(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
    let p = vm.heap.alloc_promise()?;
    vm.reject_promise(p, reason);
    Ok(JsValue::from_handle(p))
}

fn promise_then(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    };
    if h.kind() != HeapKind::Promise {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    }
    let on_fulfilled = args.first().copied().filter(|v| !v.is_nullish());
    let on_rejected = args.get(1).copied().filter(|v| !v.is_nullish());
    vm.promise_then(h, on_fulfilled, on_rejected)
}

fn promise_catch(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    };
    if h.kind() != HeapKind::Promise {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    }
    let on_rejected = args.first().copied().filter(|v| !v.is_nullish());
    vm.promise_then(h, None, on_rejected)
}

fn promise_finally(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    };
    if h.kind() != HeapKind::Promise {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    }
    let on_finally = args.first().copied().filter(|v| !v.is_nullish());
    let Some(cb) = on_finally else {
        return vm.promise_then(h, None, None);
    };
    let on_fulfill = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            let _ = vm.call_value(cb, JsValue::undefined(), &[])?;
            Ok(val)
        }),
        &[cb],
    )?;
    let on_reject = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            let _ = vm.call_value(cb, JsValue::undefined(), &[])?;
            let p = vm.heap.alloc_promise()?;
            vm.reject_promise(p, reason);
            Ok(JsValue::from_handle(p))
        }),
        &[cb],
    )?;
    vm.promise_then(h, Some(on_fulfill), Some(on_reject))
}

fn promise_with_resolvers(vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let promise = vm.heap.alloc_promise()?;
    let promise_val = JsValue::from_handle(promise);
    let rp = promise;
    let resolve_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            let val = args.first().copied().unwrap_or_else(JsValue::undefined);
            vm.fulfill_promise(rp, val);
            Ok(JsValue::undefined())
        }),
        &[promise_val],
    )?;
    let jp = promise;
    let reject_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
            vm.reject_promise(jp, reason);
            Ok(JsValue::undefined())
        }),
        &[promise_val],
    )?;
    let out = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm.heap.set_property(
        out,
        "promise",
        JsValue::from_handle(promise),
        &mut vm.shapes,
    )?;
    let _ = vm
        .heap
        .set_property(out, "resolve", resolve_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(out, "reject", reject_fn, &mut vm.shapes)?;
    Ok(JsValue::from_handle(out))
}

fn wrap_as_promise(vm: &mut Vm, val: JsValue) -> EcmaResult<Handle> {
    if let Some(h) = val.as_handle()
        && h.kind() == HeapKind::Promise
    {
        return Ok(h);
    }
    let p = vm.heap.alloc_promise()?;
    vm.fulfill_promise(p, val);
    Ok(p)
}

fn promise_all(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let out = vm.heap.alloc_promise()?;
    let iter = args.first().copied().unwrap_or_else(JsValue::undefined);
    let items = match collect_iterable(vm, iter) {
        Ok(v) => v,
        Err(err) => {
            let reason = vm.heap.alloc_string(err.to_string())?;
            vm.reject_promise(out, reason);
            return Ok(JsValue::from_handle(out));
        }
    };
    if items.is_empty() {
        let arr = vm.heap.alloc_array(Vec::new())?;
        vm.fulfill_promise(out, JsValue::from_handle(arr));
        return Ok(JsValue::from_handle(out));
    }
    let total = items.len();
    let results_h = vm.heap.alloc_array(vec![JsValue::undefined(); total])?;
    let results_val = JsValue::from_handle(results_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(total));
    for (idx, item) in items.into_iter().enumerate() {
        let p = wrap_as_promise(vm, item)?;
        let rem_rc = std::rc::Rc::clone(&remaining);
        let out_val = JsValue::from_handle(out);
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
                    && let Some(slot) = elems.get_mut(idx)
                {
                    *slot = val;
                }
                let left = rem_rc.get().saturating_sub(1);
                rem_rc.set(left);
                if left == 0 {
                    vm.fulfill_promise(out, results_val);
                }
                Ok(JsValue::undefined())
            }),
            &[out_val, results_val],
        )?;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                vm.reject_promise(out, reason);
                Ok(JsValue::undefined())
            }),
            &[out_val],
        )?;
        let _ = vm.promise_then(p, Some(on_fulfill), Some(on_reject))?;
    }
    Ok(JsValue::from_handle(out))
}

fn promise_race(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let out = vm.heap.alloc_promise()?;
    let iter = args.first().copied().unwrap_or_else(JsValue::undefined);
    let items = match collect_iterable(vm, iter) {
        Ok(v) => v,
        Err(err) => {
            let reason = vm.heap.alloc_string(err.to_string())?;
            vm.reject_promise(out, reason);
            return Ok(JsValue::from_handle(out));
        }
    };
    for item in items {
        let p = wrap_as_promise(vm, item)?;
        let out_val = JsValue::from_handle(out);
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                vm.fulfill_promise(out, val);
                Ok(JsValue::undefined())
            }),
            &[out_val],
        )?;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                vm.reject_promise(out, reason);
                Ok(JsValue::undefined())
            }),
            &[out_val],
        )?;
        let _ = vm.promise_then(p, Some(on_fulfill), Some(on_reject))?;
    }
    Ok(JsValue::from_handle(out))
}

fn promise_all_settled(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let out = vm.heap.alloc_promise()?;
    let iter = args.first().copied().unwrap_or_else(JsValue::undefined);
    let items = match collect_iterable(vm, iter) {
        Ok(v) => v,
        Err(err) => {
            let reason = vm.heap.alloc_string(err.to_string())?;
            vm.reject_promise(out, reason);
            return Ok(JsValue::from_handle(out));
        }
    };
    if items.is_empty() {
        let arr = vm.heap.alloc_array(Vec::new())?;
        vm.fulfill_promise(out, JsValue::from_handle(arr));
        return Ok(JsValue::from_handle(out));
    }
    let total = items.len();
    let results_h = vm.heap.alloc_array(vec![JsValue::undefined(); total])?;
    let results_val = JsValue::from_handle(results_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(total));
    for (idx, item) in items.into_iter().enumerate() {
        let p = wrap_as_promise(vm, item)?;
        let rem_f = std::rc::Rc::clone(&remaining);
        let out_val = JsValue::from_handle(out);
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                let entry = vm.heap.alloc_object(vm.object_proto)?;
                let status = vm.heap.alloc_string("fulfilled")?;
                let _ = vm
                    .heap
                    .set_property(entry, "status", status, &mut vm.shapes)?;
                let _ = vm.heap.set_property(entry, "value", val, &mut vm.shapes)?;
                if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
                    && let Some(slot) = elems.get_mut(idx)
                {
                    *slot = JsValue::from_handle(entry);
                }
                let left = rem_f.get().saturating_sub(1);
                rem_f.set(left);
                if left == 0 {
                    vm.fulfill_promise(out, results_val);
                }
                Ok(JsValue::undefined())
            }),
            &[out_val, results_val],
        )?;
        let rem_r = std::rc::Rc::clone(&remaining);
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                let entry = vm.heap.alloc_object(vm.object_proto)?;
                let status = vm.heap.alloc_string("rejected")?;
                let _ = vm
                    .heap
                    .set_property(entry, "status", status, &mut vm.shapes)?;
                let _ = vm
                    .heap
                    .set_property(entry, "reason", reason, &mut vm.shapes)?;
                if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
                    && let Some(slot) = elems.get_mut(idx)
                {
                    *slot = JsValue::from_handle(entry);
                }
                let left = rem_r.get().saturating_sub(1);
                rem_r.set(left);
                if left == 0 {
                    vm.fulfill_promise(out, results_val);
                }
                Ok(JsValue::undefined())
            }),
            &[out_val, results_val],
        )?;
        let _ = vm.promise_then(p, Some(on_fulfill), Some(on_reject))?;
    }
    Ok(JsValue::from_handle(out))
}

fn promise_any(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let out = vm.heap.alloc_promise()?;
    let iter = args.first().copied().unwrap_or_else(JsValue::undefined);
    let items = match collect_iterable(vm, iter) {
        Ok(v) => v,
        Err(err) => {
            let reason = vm.heap.alloc_string(err.to_string())?;
            vm.reject_promise(out, reason);
            return Ok(JsValue::from_handle(out));
        }
    };
    if items.is_empty() {
        let errs = vm.heap.alloc_array(Vec::new())?;
        let agg = crate::builtins::alloc_error_object(
            vm,
            "AggregateError",
            "All promises were rejected",
            None,
        )?;
        if let Some(ah) = agg.as_handle() {
            let _ =
                vm.heap
                    .set_property(ah, "errors", JsValue::from_handle(errs), &mut vm.shapes)?;
        }
        vm.reject_promise(out, agg);
        return Ok(JsValue::from_handle(out));
    }
    let total = items.len();
    let errors_h = vm.heap.alloc_array(vec![JsValue::undefined(); total])?;
    let errors_val = JsValue::from_handle(errors_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(total));
    for (idx, item) in items.into_iter().enumerate() {
        let p = wrap_as_promise(vm, item)?;
        let out_val = JsValue::from_handle(out);
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                vm.fulfill_promise(out, val);
                Ok(JsValue::undefined())
            }),
            &[out_val],
        )?;
        let rem_rc = std::rc::Rc::clone(&remaining);
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(errors_h)
                    && let Some(slot) = elems.get_mut(idx)
                {
                    *slot = reason;
                }
                let left = rem_rc.get().saturating_sub(1);
                rem_rc.set(left);
                if left == 0 {
                    let agg = crate::builtins::alloc_error_object(
                        vm,
                        "AggregateError",
                        "All promises were rejected",
                        None,
                    )?;
                    if let Some(ah) = agg.as_handle() {
                        let _ = vm
                            .heap
                            .set_property(ah, "errors", errors_val, &mut vm.shapes)?;
                    }
                    vm.reject_promise(out, agg);
                }
                Ok(JsValue::undefined())
            }),
            &[out_val, errors_val],
        )?;
        let _ = vm.promise_then(p, Some(on_fulfill), Some(on_reject))?;
    }
    Ok(JsValue::from_handle(out))
}

pub(crate) fn install_map(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 9] = [
        ("set", map_set),
        ("get", map_get),
        ("has", map_has),
        ("delete", map_delete),
        ("clear", map_clear),
        ("forEach", map_for_each),
        ("keys", map_keys),
        ("values", map_values),
        ("entries", map_entries),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(map_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.globals.insert("Map".into(), ctor);
    Ok(())
}

fn map_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = vm.heap.alloc(HeapObject::Map(Box::default()))?;
    let map_val = JsValue::from_handle(h);
    if let Some(iter) = args.first().copied().filter(|v| !v.is_nullish()) {
        let root_mark = vm.save_roots();
        vm.push_root(map_val);
        let res = populate_map_from_iterable(vm, map_val, iter);
        vm.restore_roots(root_mark);
        res?;
    }
    Ok(map_val)
}

fn populate_map_from_iterable(vm: &mut Vm, map_val: JsValue, iter: JsValue) -> EcmaResult<()> {
    let items = collect_iterable(vm, iter)?;
    for item in items {
        vm.push_root(item);
        if item.as_handle().is_none() {
            return Err(EcmaError::TypeError(
                "Iterator value is not an entry object".into(),
            ));
        }
        let k = vm.get_prop_ic(item, "0", u32::MAX, 0)?;
        vm.push_root(k);
        let v = vm.get_prop_ic(item, "1", u32::MAX, 0)?;
        vm.push_root(v);
        map_set(vm, map_val, &[k, v])?;
    }
    Ok(())
}

fn map_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (existing_idx, new_key) = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, key);
        match vm.heap.get(h) {
            Some(HeapObject::Map(m)) => match m.get_slot(&lookup) {
                Some(idx) => (Some(idx), None),
                None => (None, Some(lookup.to_owned_key())),
            },
            _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
        }
    };
    if existing_idx.is_none() {
        vm.heap.grow_accounting(16)?;
    }
    if let Some(HeapObject::Map(m)) = vm.heap.get_mut(h) {
        if let Some(i) = existing_idx {
            m.set_value_at(i, val);
        } else if let Some(owned) = new_key {
            m.insert_new_with_key(owned, key, val);
        }
    }
    Ok(this)
}

fn map_get(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
    let found = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m.get_by_key(&lookup),
        _ => None,
    };
    Ok(found.unwrap_or_else(JsValue::undefined))
}

fn map_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
    let has = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m.has_key(&lookup),
        _ => false,
    };
    Ok(JsValue::from_bool(has))
}

fn map_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let owned_key = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, key);
        match vm.heap.get(h) {
            Some(HeapObject::Map(m)) if m.get_slot(&lookup).is_some() => {
                Some(lookup.to_owned_key())
            }
            _ => None,
        }
    };
    if let Some(owned) = owned_key {
        let removed = match vm.heap.get_mut(h) {
            Some(HeapObject::Map(m)) => m.remove_by_owned_key(&owned),
            _ => false,
        };
        if removed {
            vm.heap.shrink_accounting(16);
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn map_clear(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = this.as_handle() {
        let len = match vm.heap.get_mut(h) {
            Some(HeapObject::Map(m)) => {
                let n = m.entries.len();
                m.clear();
                n
            }
            _ => 0,
        };
        vm.heap.shrink_accounting(len.saturating_mul(16));
    }
    Ok(JsValue::undefined())
}

fn map_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let entries: Vec<(JsValue, JsValue)> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Map(m)) => m.entries.iter().copied().collect(),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(this_arg);
    for (k, v) in entries {
        vm.push_root(k);
        vm.push_root(v);
        let res = vm.call_value(cb, this_arg, &[v, k, this]);
        if let Err(err) = res {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::undefined())
}

fn map_keys(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let vals: Vec<JsValue> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Map(m)) => m.entries.iter().map(|(k, _)| *k).collect(),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    let arr = vm.heap.alloc_array(vals)?;
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Array {
                array: arr,
                index: 0,
            },
        }))?;
    Ok(JsValue::from_handle(it))
}

fn map_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let vals: Vec<JsValue> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Map(m)) => m.entries.iter().map(|(_, v)| *v).collect(),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    let arr = vm.heap.alloc_array(vals)?;
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Array {
                array: arr,
                index: 0,
            },
        }))?;
    Ok(JsValue::from_handle(it))
}

fn map_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let entries: Vec<(JsValue, JsValue)> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Map(m)) => m.entries.iter().copied().collect(),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    let mut pairs = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        let pair = vm.heap.alloc_array(vec![k, v])?;
        pairs.push(JsValue::from_handle(pair));
    }
    let arr = vm.heap.alloc_array(pairs)?;
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Array {
                array: arr,
                index: 0,
            },
        }))?;
    Ok(JsValue::from_handle(it))
}

pub(crate) fn install_set(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 15] = [
        ("add", set_add),
        ("has", set_has),
        ("delete", set_delete),
        ("clear", set_clear),
        ("forEach", set_for_each),
        ("keys", set_values),
        ("values", set_values),
        ("entries", set_entries),
        ("union", set_union),
        ("intersection", set_intersection),
        ("difference", set_difference),
        ("symmetricDifference", set_symmetric_difference),
        ("isSubsetOf", set_is_subset_of),
        ("isSupersetOf", set_is_superset_of),
        ("isDisjointFrom", set_is_disjoint_from),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(|vm, _, args| {
        let mut set = JsSet::default();
        if let Some(iter) = args.first().copied().filter(|v| !v.is_nullish()) {
            let items = collect_iterable(vm, iter)?;
            for item in items {
                let lookup = CollectionKeyRef::from_value(&vm.heap, item);
                if !set.has_key(&lookup) {
                    set.insert_new_with_key(lookup.to_owned_key(), item);
                }
            }
        }
        let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
        Ok(JsValue::from_handle(h))
    })?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.globals.insert("Set".into(), ctor);
    Ok(())
}

fn clone_set_entries(vm: &Vm, this: JsValue) -> EcmaResult<Vec<JsValue>> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => Ok(s.entries.iter().copied().collect()),
        _ => Err(EcmaError::TypeError("Expected Set receiver".into())),
    }
}

fn build_set_from_items(vm: &Vm, items: &[JsValue]) -> JsSet {
    let mut set = JsSet::default();
    for &item in items {
        let lookup = CollectionKeyRef::from_value(&vm.heap, item);
        if !set.has_key(&lookup) {
            set.insert_new_with_key(lookup.to_owned_key(), item);
        }
    }
    set
}

fn other_set_from_arg(vm: &mut Vm, arg: Option<&JsValue>) -> EcmaResult<JsSet> {
    let Some(v) = arg.copied() else {
        return Err(EcmaError::TypeError("Expected Set argument".into()));
    };
    if let Some(h) = v.as_handle()
        && let Some(HeapObject::Set(s)) = vm.heap.get(h)
    {
        return Ok((**s).clone());
    }
    let items = collect_iterable(vm, v)?;
    Ok(build_set_from_items(vm, &items))
}

fn set_union(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut set = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let other = other_set_from_arg(vm, args.first())?;
    for &v in other.entries.iter() {
        let lookup = CollectionKeyRef::from_value(&vm.heap, v);
        if !set.has_key(&lookup) {
            set.insert_new_with_key(lookup.to_owned_key(), v);
        }
    }
    let h = vm.heap.alloc(HeapObject::Set(set))?;
    Ok(JsValue::from_handle(h))
}

fn set_intersection(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_from_arg(vm, args.first())?;
    let mut set = JsSet::default();
    for v in a {
        let lookup = CollectionKeyRef::from_value(&vm.heap, v);
        if b.has_key(&lookup) && !set.has_key(&lookup) {
            set.insert_new_with_key(lookup.to_owned_key(), v);
        }
    }
    let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
    Ok(JsValue::from_handle(h))
}

fn set_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_from_arg(vm, args.first())?;
    let mut set = JsSet::default();
    for v in a {
        let lookup = CollectionKeyRef::from_value(&vm.heap, v);
        if !b.has_key(&lookup) && !set.has_key(&lookup) {
            set.insert_new_with_key(lookup.to_owned_key(), v);
        }
    }
    let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
    Ok(JsValue::from_handle(h))
}

fn set_symmetric_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let b = other_set_from_arg(vm, args.first())?;
    let mut set = JsSet::default();
    for &v in a.entries.iter() {
        let lookup = CollectionKeyRef::from_value(&vm.heap, v);
        if !b.has_key(&lookup) && !set.has_key(&lookup) {
            set.insert_new_with_key(lookup.to_owned_key(), v);
        }
    }
    for &v in b.entries.iter() {
        let lookup = CollectionKeyRef::from_value(&vm.heap, v);
        if !a.has_key(&lookup) && !set.has_key(&lookup) {
            set.insert_new_with_key(lookup.to_owned_key(), v);
        }
    }
    let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
    Ok(JsValue::from_handle(h))
}

fn set_is_subset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_from_arg(vm, args.first())?;
    let ok = a
        .iter()
        .all(|&e| b.has_key(&CollectionKeyRef::from_value(&vm.heap, e)));
    Ok(JsValue::from_bool(ok))
}

fn set_is_superset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let b = other_set_from_arg(vm, args.first())?;
    let ok = b
        .entries
        .iter()
        .all(|&e| a.has_key(&CollectionKeyRef::from_value(&vm.heap, e)));
    Ok(JsValue::from_bool(ok))
}

fn set_is_disjoint_from(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_from_arg(vm, args.first())?;
    let ok = !a
        .iter()
        .any(|&e| b.has_key(&CollectionKeyRef::from_value(&vm.heap, e)));
    Ok(JsValue::from_bool(ok))
}

fn set_add(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let new_key = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, val);
        match vm.heap.get(h) {
            Some(HeapObject::Set(s)) => {
                if s.has_key(&lookup) {
                    None
                } else {
                    Some(lookup.to_owned_key())
                }
            }
            _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
        }
    };
    if let Some(owned) = new_key {
        vm.heap.grow_accounting(8)?;
        if let Some(HeapObject::Set(s)) = vm.heap.get_mut(h) {
            s.insert_new_with_key(owned, val);
        }
    }
    Ok(this)
}

fn set_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let lookup = CollectionKeyRef::from_value(&vm.heap, val);
    let has = match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => s.has_key(&lookup),
        _ => false,
    };
    Ok(JsValue::from_bool(has))
}

fn set_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let owned_key = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, val);
        match vm.heap.get(h) {
            Some(HeapObject::Set(s)) if s.has_key(&lookup) => Some(lookup.to_owned_key()),
            _ => None,
        }
    };
    if let Some(owned) = owned_key {
        let removed = match vm.heap.get_mut(h) {
            Some(HeapObject::Set(s)) => s.remove_by_owned_key(&owned),
            _ => false,
        };
        if removed {
            vm.heap.shrink_accounting(8);
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn set_clear(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = this.as_handle() {
        let len = match vm.heap.get_mut(h) {
            Some(HeapObject::Set(s)) => {
                let n = s.entries.len();
                s.clear();
                n
            }
            _ => 0,
        };
        vm.heap.shrink_accounting(len.saturating_mul(8));
    }
    Ok(JsValue::undefined())
}

fn set_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let entries: Vec<JsValue> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.entries.iter().copied().collect(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(this_arg);
    for v in entries {
        vm.push_root(v);
        let res = vm.call_value(cb, this_arg, &[v, v, this]);
        if let Err(err) = res {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::undefined())
}

fn set_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let vals: Vec<JsValue> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.entries.iter().copied().collect(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let arr = vm.heap.alloc_array(vals)?;
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Array {
                array: arr,
                index: 0,
            },
        }))?;
    Ok(JsValue::from_handle(it))
}

fn set_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let vals: Vec<JsValue> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.entries.iter().copied().collect(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let mut pairs = Vec::with_capacity(vals.len());
    for v in vals {
        let pair = vm.heap.alloc_array(vec![v, v])?;
        pairs.push(JsValue::from_handle(pair));
    }
    let arr = vm.heap.alloc_array(pairs)?;
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Array {
                array: arr,
                index: 0,
            },
        }))?;
    Ok(JsValue::from_handle(it))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::runtime::Realm;

    fn eval_str(src: &str) -> String {
        let mut realm = Realm::new().expect("realm");
        let val = realm.eval(src).expect("eval");
        realm.format_value(val)
    }

    #[test]
    fn map_and_set_same_value_zero_and_insertion_order() {
        let script = r#"
            const m = new Map();
            const s1 = "hel" + "lo";
            const s2 = "he" + "llo";
            m.set(s1, 1);
            m.set(NaN, 2);
            m.set(-0, 3);
            m.set(1, "int");
            const obj = { a: 1 };
            m.set(obj, "obj");

            const matchedStr = m.get(s2) === 1 && m.has(s2);
            m.set(s2, 10);
            const matchedNan = m.get(NaN) === 2 && m.get(0 / 0) === 2;
            const matchedZero = m.get(+0) === 3 && m.get(0) === 3 && m.get(-0) === 3;
            m.set(+0, 30);
            const matchedNum = m.get(1.0) === "int";
            const matchedObj = m.get(obj) === "obj" && !m.has({ a: 1 });

            // Re-insert moves deleted key to end.
            m.delete(s1);
            m.set(s1, 100);
            const order = [];
            m.forEach((v, k) => order.push(v));
            const iterOrder = [...m.values()];
            const keyCount = [...m.keys()].length;
            const entryCount = [...m.entries()].length;

            const s = new Set([s1, NaN, -0, obj]);
            const setOk = s.size === 4
                && s.has(s2)
                && s.has(0 / 0)
                && s.has(+0)
                && s.has(obj)
                && !s.has({ a: 1 });
            s.delete(s1);
            s.add(s2);
            const setOrder = [...s].length === 4 && [...s][3] === "hello";
            s.clear();
            m.clear();

            [
                matchedStr,
                matchedNan,
                matchedZero,
                matchedNum,
                matchedObj,
                order.join(",") === "2,30,int,obj,100",
                iterOrder.join(",") === "2,30,int,obj,100",
                keyCount === 5,
                entryCount === 5,
                setOk,
                setOrder,
                m.size === 0,
                s.size === 0,
            ].every(Boolean);
        "#;
        assert_eq!(eval_str(script), "true");
    }

    #[test]
    fn map_and_set_large_scale_delete_compact_and_clear() {
        let script = r#"
            const N = 10000;
            const m = new Map();
            const s = new Set();
            for (let i = 0; i < N; i++) {
                m.set("k" + i, i);
                m.set(i, i * 2);
                s.add("k" + i);
                s.add(i);
            }
            const sizeBefore = m.size === N * 2 && s.size === N * 2;
            const lookupsOk = m.get("k" + 9999) === 9999
                && m.get(9999) === 19998
                && m.get("k0") === 0
                && s.has("k" + 5000)
                && s.has(5000);

            // Delete > 75% to trigger tombstone compaction multiple times.
            for (let i = 0; i < 7500; i++) {
                m.delete("k" + i);
                m.delete(i);
                s.delete("k" + i);
                s.delete(i);
            }
            const sizeAfterDelete = m.size === 5000 && s.size === 5000;
            const deletedGone = !m.has("k0") && !m.has(0) && !s.has("k0") && !s.has(0);

            // Verify insertion order survived compaction.
            const keys = [...m.keys()];
            const firstTwo = keys[0] === "k7500" && keys[1] === 7500;
            const lastTwo = keys[4998] === "k9999" && keys[4999] === 9999;

            let feCount = 0;
            m.forEach((v, k) => { feCount++; });
            const setIterCount = [...s.values()].length;

            // Re-insert previously deleted key moves it to the end.
            m.set("k0", -1);
            const movedEnd = [...m.keys()][5000] === "k0" && m.get("k0") === -1;

            m.clear();
            s.clear();
            const cleared = m.size === 0 && s.size === 0 && [...m].length === 0 && [...s].length === 0;

            [
                sizeBefore,
                lookupsOk,
                sizeAfterDelete,
                deletedGone,
                firstTwo,
                lastTwo,
                feCount === 5000,
                setIterCount === 5000,
                movedEnd,
                cleared,
            ].every(Boolean);
        "#;
        assert_eq!(eval_str(script), "true");
    }

    #[test]
    fn set_algebra_methods_preserve_semantics_and_order() {
        let script = r#"
            const a = new Set([1, 2, 3, -0, NaN]);
            const b = new Set([2, 3, 4, +0, NaN]);
            const u = [...a.union(b)];
            const inter = [...a.intersection(b)];
            const diff = [...a.difference(b)];
            const sym = [...a.symmetricDifference(b)];
            [
                u.length === 6,
                inter.length === 4,
                diff.length === 1 && diff[0] === 1,
                sym.length === 2 && sym[0] === 1 && sym[1] === 4,
                new Set([1, 2]).isSubsetOf(a),
                a.isSupersetOf(new Set([2, 3, NaN, 0])),
                a.isDisjointFrom(new Set([99, 100])),
                !a.isDisjointFrom(new Set([0 / 0])),
            ].every(Boolean);
        "#;
        assert_eq!(eval_str(script), "true");
    }
}
