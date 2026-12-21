//! `Promise`, `Map`, and `Set` constructors and prototype methods.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, JsMap, JsSet};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

pub(crate) fn install_promise(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let then_fn = vm.alloc_builtin(promise_then)?;
    let catch_fn = vm.alloc_builtin(promise_catch)?;
    let _ = vm
        .heap
        .set_property(proto, "then", then_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "catch", catch_fn, &mut vm.shapes)?;

    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::HostCtor {
        ctor: Box::new(promise_ctor),
        prototype: proto,
    });
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let resolve_fn = vm.alloc_builtin(promise_resolve)?;
    let reject_fn = vm.alloc_builtin(promise_reject)?;
    vm.set_native_prop(id.0, "resolve", resolve_fn)?;
    vm.set_native_prop(id.0, "reject", reject_fn)?;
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

pub(crate) fn install_map(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 5] = [
        ("set", map_set),
        ("get", map_get),
        ("has", map_has),
        ("delete", map_delete),
        ("clear", map_clear),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(|vm, _, _args| {
        let h = vm.heap.alloc(HeapObject::Map(JsMap::default()))?;
        Ok(JsValue::from_handle(h))
    })?;
    vm.globals.insert("Map".into(), ctor);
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

pub(crate) fn install_set(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 4] = [
        ("add", set_add),
        ("has", set_has),
        ("delete", set_delete),
        ("clear", set_clear),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(|vm, _, _args| {
        let h = vm.heap.alloc(HeapObject::Set(JsSet::default()))?;
        Ok(JsValue::from_handle(h))
    })?;
    vm.globals.insert("Set".into(), ctor);
    Ok(())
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
