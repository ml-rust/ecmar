//! `Promise`, `Map`, and `Set` constructors and prototype methods.

use crate::builtins::iterator::collect_iterable;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, JsMap, JsSet};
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
    let res_promise = promise;
    let resolve_fn = vm.alloc_host_method(Box::new(move |vm, _this, args| {
        let val = args.first().copied().unwrap_or_else(JsValue::undefined);
        vm.fulfill_promise(res_promise, val);
        Ok(JsValue::undefined())
    }))?;
    let rej_promise = promise;
    let reject_fn = vm.alloc_host_method(Box::new(move |vm, _this, args| {
        let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
        vm.reject_promise(rej_promise, reason);
        Ok(JsValue::undefined())
    }))?;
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
    let on_fulfill = vm.alloc_host_method(Box::new(move |vm, _this, fargs| {
        let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
        let _ = vm.call_value(cb, JsValue::undefined(), &[])?;
        Ok(val)
    }))?;
    let on_reject = vm.alloc_host_method(Box::new(move |vm, _this, rargs| {
        let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
        let _ = vm.call_value(cb, JsValue::undefined(), &[])?;
        let p = vm.heap.alloc_promise()?;
        vm.reject_promise(p, reason);
        Ok(JsValue::from_handle(p))
    }))?;
    vm.promise_then(h, Some(on_fulfill), Some(on_reject))
}

fn promise_with_resolvers(vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let promise = vm.heap.alloc_promise()?;
    let rp = promise;
    let resolve_fn = vm.alloc_host_method(Box::new(move |vm, _this, args| {
        let val = args.first().copied().unwrap_or_else(JsValue::undefined);
        vm.fulfill_promise(rp, val);
        Ok(JsValue::undefined())
    }))?;
    let jp = promise;
    let reject_fn = vm.alloc_host_method(Box::new(move |vm, _this, args| {
        let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
        vm.reject_promise(jp, reason);
        Ok(JsValue::undefined())
    }))?;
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
    let results = std::rc::Rc::new(std::cell::RefCell::new(vec![JsValue::undefined(); total]));
    let remaining = std::rc::Rc::new(std::cell::Cell::new(total));
    for (idx, item) in items.into_iter().enumerate() {
        let p = wrap_as_promise(vm, item)?;
        let res_rc = std::rc::Rc::clone(&results);
        let rem_rc = std::rc::Rc::clone(&remaining);
        let on_fulfill = vm.alloc_host_method(Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            res_rc.borrow_mut()[idx] = val;
            let left = rem_rc.get().saturating_sub(1);
            rem_rc.set(left);
            if left == 0 {
                let arr = vm.heap.alloc_array(res_rc.borrow().clone())?;
                vm.fulfill_promise(out, JsValue::from_handle(arr));
            }
            Ok(JsValue::undefined())
        }))?;
        let on_reject = vm.alloc_host_method(Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            vm.reject_promise(out, reason);
            Ok(JsValue::undefined())
        }))?;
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
        let on_fulfill = vm.alloc_host_method(Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            vm.fulfill_promise(out, val);
            Ok(JsValue::undefined())
        }))?;
        let on_reject = vm.alloc_host_method(Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            vm.reject_promise(out, reason);
            Ok(JsValue::undefined())
        }))?;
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
    let results = std::rc::Rc::new(std::cell::RefCell::new(vec![JsValue::undefined(); total]));
    let remaining = std::rc::Rc::new(std::cell::Cell::new(total));
    for (idx, item) in items.into_iter().enumerate() {
        let p = wrap_as_promise(vm, item)?;
        let res_f = std::rc::Rc::clone(&results);
        let rem_f = std::rc::Rc::clone(&remaining);
        let on_fulfill = vm.alloc_host_method(Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            let entry = vm.heap.alloc_object(vm.object_proto)?;
            let status = vm.heap.alloc_string("fulfilled")?;
            let _ = vm
                .heap
                .set_property(entry, "status", status, &mut vm.shapes)?;
            let _ = vm.heap.set_property(entry, "value", val, &mut vm.shapes)?;
            res_f.borrow_mut()[idx] = JsValue::from_handle(entry);
            let left = rem_f.get().saturating_sub(1);
            rem_f.set(left);
            if left == 0 {
                let arr = vm.heap.alloc_array(res_f.borrow().clone())?;
                vm.fulfill_promise(out, JsValue::from_handle(arr));
            }
            Ok(JsValue::undefined())
        }))?;
        let res_r = std::rc::Rc::clone(&results);
        let rem_r = std::rc::Rc::clone(&remaining);
        let on_reject = vm.alloc_host_method(Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            let entry = vm.heap.alloc_object(vm.object_proto)?;
            let status = vm.heap.alloc_string("rejected")?;
            let _ = vm
                .heap
                .set_property(entry, "status", status, &mut vm.shapes)?;
            let _ = vm
                .heap
                .set_property(entry, "reason", reason, &mut vm.shapes)?;
            res_r.borrow_mut()[idx] = JsValue::from_handle(entry);
            let left = rem_r.get().saturating_sub(1);
            rem_r.set(left);
            if left == 0 {
                let arr = vm.heap.alloc_array(res_r.borrow().clone())?;
                vm.fulfill_promise(out, JsValue::from_handle(arr));
            }
            Ok(JsValue::undefined())
        }))?;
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
    let errors = std::rc::Rc::new(std::cell::RefCell::new(vec![JsValue::undefined(); total]));
    let remaining = std::rc::Rc::new(std::cell::Cell::new(total));
    for (idx, item) in items.into_iter().enumerate() {
        let p = wrap_as_promise(vm, item)?;
        let on_fulfill = vm.alloc_host_method(Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            vm.fulfill_promise(out, val);
            Ok(JsValue::undefined())
        }))?;
        let errs_rc = std::rc::Rc::clone(&errors);
        let rem_rc = std::rc::Rc::clone(&remaining);
        let on_reject = vm.alloc_host_method(Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            errs_rc.borrow_mut()[idx] = reason;
            let left = rem_rc.get().saturating_sub(1);
            rem_rc.set(left);
            if left == 0 {
                let arr = vm.heap.alloc_array(errs_rc.borrow().clone())?;
                let agg = crate::builtins::alloc_error_object(
                    vm,
                    "AggregateError",
                    "All promises were rejected",
                    None,
                )?;
                if let Some(ah) = agg.as_handle() {
                    let _ = vm.heap.set_property(
                        ah,
                        "errors",
                        JsValue::from_handle(arr),
                        &mut vm.shapes,
                    )?;
                }
                vm.reject_promise(out, agg);
            }
            Ok(JsValue::undefined())
        }))?;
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
    let h = vm.heap.alloc(HeapObject::Map(JsMap::default()))?;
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
    let existing_idx = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m
            .entries
            .iter()
            .position(|(k, _)| vm.same_value_zero(*k, key)),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    if existing_idx.is_none() {
        vm.heap.grow_accounting(16)?;
    }
    if let Some(HeapObject::Map(m)) = vm.heap.get_mut(h) {
        if let Some(i) = existing_idx {
            m.entries[i].1 = val;
        } else {
            m.entries.push((key, val));
        }
    }
    Ok(this)
}

fn map_get(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let found = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m
            .entries
            .iter()
            .find(|(k, _)| vm.same_value_zero(*k, key))
            .map(|(_, v)| *v),
        _ => None,
    };
    Ok(found.unwrap_or_else(JsValue::undefined))
}

fn map_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let has = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m.entries.iter().any(|(k, _)| vm.same_value_zero(*k, key)),
        _ => false,
    };
    Ok(JsValue::from_bool(has))
}

fn map_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let idx = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m
            .entries
            .iter()
            .position(|(k, _)| vm.same_value_zero(*k, key)),
        _ => None,
    };
    if let Some(i) = idx {
        if let Some(HeapObject::Map(m)) = vm.heap.get_mut(h) {
            m.entries.remove(i);
        }
        vm.heap.shrink_accounting(16);
        Ok(JsValue::from_bool(true))
    } else {
        Ok(JsValue::from_bool(false))
    }
}

fn map_clear(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = this.as_handle() {
        let len = match vm.heap.get_mut(h) {
            Some(HeapObject::Map(m)) => {
                let n = m.entries.len();
                m.entries.clear();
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
    let entries = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Map(m)) => m.entries.clone(),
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
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Map) else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Map { map: h, index: 0 },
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
        let mut entries = Vec::new();
        if let Some(iter) = args.first().copied().filter(|v| !v.is_nullish()) {
            let items = collect_iterable(vm, iter)?;
            for item in items {
                if !entries.iter().any(|e| vm.same_value_zero(*e, item)) {
                    entries.push(item);
                }
            }
        }
        let h = vm.heap.alloc(HeapObject::Set(JsSet { entries }))?;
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
        Some(HeapObject::Set(s)) => Ok(s.entries.clone()),
        _ => Err(EcmaError::TypeError("Expected Set receiver".into())),
    }
}

fn other_set_entries(vm: &mut Vm, arg: Option<&JsValue>) -> EcmaResult<Vec<JsValue>> {
    let Some(v) = arg.copied() else {
        return Err(EcmaError::TypeError("Expected Set argument".into()));
    };
    if let Some(h) = v.as_handle()
        && let Some(HeapObject::Set(s)) = vm.heap.get(h)
    {
        return Ok(s.entries.clone());
    }
    collect_iterable(vm, v)
}

fn set_union(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let mut entries = clone_set_entries(vm, this)?;
    let other = other_set_entries(vm, args.first())?;
    for v in other {
        if !entries.iter().any(|e| vm.same_value_zero(*e, v)) {
            entries.push(v);
        }
    }
    let h = vm.heap.alloc(HeapObject::Set(JsSet { entries }))?;
    Ok(JsValue::from_handle(h))
}

fn set_intersection(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_entries(vm, args.first())?;
    let entries: Vec<JsValue> = a
        .into_iter()
        .filter(|e| b.iter().any(|x| vm.same_value_zero(*e, *x)))
        .collect();
    let h = vm.heap.alloc(HeapObject::Set(JsSet { entries }))?;
    Ok(JsValue::from_handle(h))
}

fn set_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_entries(vm, args.first())?;
    let entries: Vec<JsValue> = a
        .into_iter()
        .filter(|e| !b.iter().any(|x| vm.same_value_zero(*e, *x)))
        .collect();
    let h = vm.heap.alloc(HeapObject::Set(JsSet { entries }))?;
    Ok(JsValue::from_handle(h))
}

fn set_symmetric_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_entries(vm, args.first())?;
    let mut entries = Vec::new();
    for e in &a {
        if !b.iter().any(|x| vm.same_value_zero(*e, *x)) {
            entries.push(*e);
        }
    }
    for e in &b {
        if !a.iter().any(|x| vm.same_value_zero(*e, *x))
            && !entries.iter().any(|x| vm.same_value_zero(*e, *x))
        {
            entries.push(*e);
        }
    }
    let h = vm.heap.alloc(HeapObject::Set(JsSet { entries }))?;
    Ok(JsValue::from_handle(h))
}

fn set_is_subset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_entries(vm, args.first())?;
    let ok = a
        .iter()
        .all(|e| b.iter().any(|x| vm.same_value_zero(*e, *x)));
    Ok(JsValue::from_bool(ok))
}

fn set_is_superset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_entries(vm, args.first())?;
    let ok = b
        .iter()
        .all(|e| a.iter().any(|x| vm.same_value_zero(*e, *x)));
    Ok(JsValue::from_bool(ok))
}

fn set_is_disjoint_from(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let a = clone_set_entries(vm, this)?;
    let b = other_set_entries(vm, args.first())?;
    let ok = !a
        .iter()
        .any(|e| b.iter().any(|x| vm.same_value_zero(*e, *x)));
    Ok(JsValue::from_bool(ok))
}

fn set_add(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let exists = match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => s.entries.iter().any(|e| vm.same_value_zero(*e, val)),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    if !exists {
        vm.heap.grow_accounting(8)?;
        if let Some(HeapObject::Set(s)) = vm.heap.get_mut(h) {
            s.entries.push(val);
        }
    }
    Ok(this)
}

fn set_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let has = match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => s.entries.iter().any(|e| vm.same_value_zero(*e, val)),
        _ => false,
    };
    Ok(JsValue::from_bool(has))
}

fn set_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let idx = match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => s.entries.iter().position(|e| vm.same_value_zero(*e, val)),
        _ => None,
    };
    if let Some(i) = idx {
        if let Some(HeapObject::Set(s)) = vm.heap.get_mut(h) {
            s.entries.remove(i);
        }
        vm.heap.shrink_accounting(8);
        Ok(JsValue::from_bool(true))
    } else {
        Ok(JsValue::from_bool(false))
    }
}

fn set_clear(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = this.as_handle() {
        let len = match vm.heap.get_mut(h) {
            Some(HeapObject::Set(s)) => {
                let n = s.entries.len();
                s.entries.clear();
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
    let entries = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.entries.clone(),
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
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Set) else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let it = vm
        .heap
        .alloc(HeapObject::Iterator(crate::heap::JsIterator {
            source: crate::heap::IteratorSource::Set { set: h, index: 0 },
        }))?;
    Ok(JsValue::from_handle(it))
}

fn set_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let vals: Vec<JsValue> = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.entries.clone(),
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
