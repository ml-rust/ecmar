//! `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry` built-ins.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{
    FinalizationEntry, HeapObject, JsFinalizationRegistry, JsWeakMap, JsWeakRef, JsWeakSet,
    WEAK_MAP_ENTRY_BYTES, WEAK_SET_ENTRY_BYTES,
};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Returns the handle if `val` satisfies `CanBeHeldWeakly`.
fn require_weak_target(vm: &Vm, val: JsValue, msg: &str) -> EcmaResult<Handle> {
    let Some(h) = val.as_handle() else {
        return Err(EcmaError::TypeError(msg.into()));
    };
    match h.kind() {
        HeapKind::String | HeapKind::BigInt => Err(EcmaError::TypeError(msg.into())),
        HeapKind::Symbol if vm.symbol_registry.values().any(|&sh| sh == h) => {
            Err(EcmaError::TypeError(msg.into()))
        }
        _ => Ok(h),
    }
}

/// Installs `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry`.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let wm_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.cur_realm.weak_map_proto = Some(wm_proto);
    install_weak_map(vm, wm_proto)?;

    let ws_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.cur_realm.weak_set_proto = Some(ws_proto);
    install_weak_set(vm, ws_proto)?;

    let wr_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.cur_realm.weak_ref_proto = Some(wr_proto);
    install_weak_ref(vm, wr_proto)?;

    let fr_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.cur_realm.finalization_registry_proto = Some(fr_proto);
    install_finalization_registry(vm, fr_proto)?;
    vm.sync_heap_default_protos();
    Ok(())
}

fn install_weak_map(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let methods: [(&str, crate::vm::BuiltinFn, i32); 6] = [
        ("get", wm_get, 1),
        ("getOrInsert", wm_get_or_insert, 2),
        ("getOrInsertComputed", wm_get_or_insert_computed, 2),
        ("set", wm_set, 2),
        ("has", wm_has, 1),
        ("delete", wm_delete, 1),
    ];
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        if name == "get" {
            vm.cur_realm.weakmap_get_bits = val.to_bits();
        }
        crate::builtins::intl::set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }
    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: wm_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    attach_proto_and_ctor(vm, ctor, proto)?;
    crate::builtins::intl::set_to_string_tag(vm, proto, "WeakMap")?;
    vm.cur_realm.globals.insert("WeakMap".into(), ctor);
    Ok(())
}

fn is_js_object(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

fn close_iterator_silent(vm: &mut Vm, iter_val: JsValue) {
    let root_mark = vm.save_roots();
    vm.push_root(iter_val);
    let saved_exc = vm.pending_exception.take();
    if let Some(exc) = saved_exc {
        vm.push_root(exc);
    }
    if let Ok(ret) = vm.get_property(iter_val, "return")
        && Vm::is_callable_value(ret)
    {
        vm.push_root(ret);
        let _ = vm.call_value(ret, iter_val, &[]);
    }
    vm.pending_exception = saved_exc;
    vm.restore_roots(root_mark);
}

fn wm_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this
        .as_handle()
        .is_none_or(|h| h.kind() != HeapKind::Object)
        || this.as_handle() == vm.cur_realm.global_this.as_handle()
    {
        return Err(EcmaError::TypeError(
            "Constructor WeakMap requires 'new'".into(),
        ));
    }
    let h = vm.heap.alloc(HeapObject::WeakMap(JsWeakMap::default()))?;
    let wm_val = JsValue::from_handle(h);
    if let Some(iter) = args.first().copied().filter(|v| !v.is_nullish()) {
        let root_mark = vm.save_roots();
        vm.push_root(wm_val);
        let res = populate_weak_map_from_iterable(vm, wm_val, iter);
        vm.restore_roots(root_mark);
        res?;
    }
    Ok(wm_val)
}

fn populate_weak_map_from_iterable(vm: &mut Vm, wm_val: JsValue, iter: JsValue) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    vm.push_root(wm_val);
    let res = (|| -> EcmaResult<()> {
        let adder = vm.get_property(wm_val, "set")?;
        if !Vm::is_callable_value(adder) {
            return Err(EcmaError::TypeError("WeakMap set is not a function".into()));
        }
        vm.push_root(adder);
        let sym_ctor = vm
            .cur_realm
            .globals
            .get("Symbol")
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Object is not iterable".into()))?;
        let iter_sym = vm.get_property(sym_ctor, "iterator")?;
        let iter_key = vm.to_property_key(iter_sym).into_owned();
        let iter_method = vm.get_property(iter, &iter_key)?;
        if !Vm::is_callable_value(iter_method) {
            return Err(EcmaError::TypeError("Object is not iterable".into()));
        }
        let iter_val = vm.call_value(iter_method, iter, &[])?;
        if !is_js_object(iter_val) {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        vm.push_root(iter_val);
        let next_method = vm.get_property(iter_val, "next")?;
        if !Vm::is_callable_value(next_method) {
            return Err(EcmaError::TypeError(
                "Iterator next is not a function".into(),
            ));
        }
        vm.push_root(next_method);
        loop {
            if let Err(err) = vm.check_stop_signal() {
                vm.restore_roots(root_mark);
                return Err(err);
            }
            let iter_mark = vm.save_roots();
            let step = match vm.call_value(next_method, iter_val, &[]) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            if !is_js_object(step) {
                vm.restore_roots(iter_mark);
                return Err(EcmaError::TypeError(
                    "Iterator result is not an object".into(),
                ));
            }
            vm.push_root(step);
            let done = match vm.get_prop_ic(step, "done", u32::MAX, 0) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            if vm.is_truthy(done) {
                vm.restore_roots(iter_mark);
                break;
            }
            let item = match vm.get_prop_ic(step, "value", u32::MAX, 0) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            vm.push_root(item);
            if !is_js_object(item) {
                close_iterator_silent(vm, iter_val);
                vm.restore_roots(iter_mark);
                return Err(EcmaError::TypeError(
                    "Iterator value is not an entry object".into(),
                ));
            }
            let k = match vm.get_prop_ic(item, "0", u32::MAX, 0) {
                Ok(val) => val,
                Err(e) => {
                    close_iterator_silent(vm, iter_val);
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            vm.push_root(k);
            let v = match vm.get_prop_ic(item, "1", u32::MAX, 0) {
                Ok(val) => val,
                Err(e) => {
                    close_iterator_silent(vm, iter_val);
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            vm.push_root(v);
            if let Err(e) = vm.call_value(adder, wm_val, &[k, v]) {
                close_iterator_silent(vm, iter_val);
                vm.restore_roots(iter_mark);
                return Err(e);
            }
            vm.restore_roots(iter_mark);
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res
}

fn wm_get(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(wm) = vm.heap.weak_map(h) else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::undefined());
    };
    let found = wm.entries.get(&kh);
    Ok(found.unwrap_or_else(JsValue::undefined))
}

fn wm_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    if vm.heap.weak_map(h).is_none() {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    }
    let kh = require_weak_target(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "Invalid value used as WeakMap key",
    )?;
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let exists = match vm.heap.weak_map(h) {
        Some(wm) => wm.entries.contains_key(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    if !exists {
        vm.heap.grow_accounting(WEAK_MAP_ENTRY_BYTES)?;
    }
    if let Some(wm) = vm.heap.weak_map_mut(h) {
        wm.entries.insert(kh, val);
    }
    vm.heap.sync_weak_map_cell(h);
    Ok(this)
}

fn wm_get_or_insert(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    if vm.heap.weak_map(h).is_none() {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    }
    let kh = require_weak_target(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "Invalid value used as WeakMap key",
    )?;
    let default_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let existing = match vm.heap.weak_map(h) {
        Some(wm) => wm.entries.get(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    if let Some(v) = existing {
        return Ok(v);
    }
    vm.heap.grow_accounting(WEAK_MAP_ENTRY_BYTES)?;
    if let Some(wm) = vm.heap.weak_map_mut(h) {
        wm.entries.insert(kh, default_val);
    }
    vm.heap.sync_weak_map_cell(h);
    Ok(default_val)
}

fn wm_get_or_insert_computed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    if vm.heap.weak_map(h).is_none() {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    }
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let kh = require_weak_target(vm, key, "Invalid value used as WeakMap key")?;
    let callback = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(callback) {
        return Err(EcmaError::TypeError(
            "WeakMap.prototype.getOrInsertComputed callback is not callable".into(),
        ));
    }
    let existing = match vm.heap.weak_map(h) {
        Some(wm) => wm.entries.get(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    if let Some(v) = existing {
        return Ok(v);
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(key);
    let value_res = vm.call_value(callback, JsValue::undefined(), &[key]);
    vm.restore_roots(root_mark);
    let value = value_res?;
    let exists = match vm.heap.weak_map(h) {
        Some(wm) => wm.entries.contains_key(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    if !exists {
        vm.heap.grow_accounting(WEAK_MAP_ENTRY_BYTES)?;
    }
    if let Some(wm) = vm.heap.weak_map_mut(h) {
        wm.entries.insert(kh, value);
    }
    vm.heap.sync_weak_map_cell(h);
    Ok(value)
}

fn wm_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(wm) = vm.heap.weak_map(h) else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    Ok(JsValue::from_bool(wm.entries.contains_key(&kh)))
}

fn wm_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(wm) = vm.heap.weak_map_mut(h) else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    let removed = wm.entries.remove(&kh).is_some();
    if removed {
        vm.heap.shrink_accounting(WEAK_MAP_ENTRY_BYTES);
    }
    Ok(JsValue::from_bool(removed))
}

fn install_weak_set(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let methods: [(&str, crate::vm::BuiltinFn, i32); 3] = [
        ("add", ws_add, 1),
        ("has", ws_has, 1),
        ("delete", ws_delete, 1),
    ];
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        crate::builtins::intl::set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }
    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: ws_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    attach_proto_and_ctor(vm, ctor, proto)?;
    crate::builtins::intl::set_to_string_tag(vm, proto, "WeakSet")?;
    vm.cur_realm.globals.insert("WeakSet".into(), ctor);
    Ok(())
}

fn ws_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this
        .as_handle()
        .is_none_or(|h| h.kind() != HeapKind::Object)
        || this.as_handle() == vm.cur_realm.global_this.as_handle()
    {
        return Err(EcmaError::TypeError(
            "Constructor WeakSet requires 'new'".into(),
        ));
    }
    let h = vm.heap.alloc(HeapObject::WeakSet(JsWeakSet::default()))?;
    let ws_val = JsValue::from_handle(h);
    if let Some(iter) = args.first().copied().filter(|v| !v.is_nullish()) {
        let root_mark = vm.save_roots();
        vm.push_root(ws_val);
        let res = populate_weak_set_from_iterable(vm, ws_val, iter);
        vm.restore_roots(root_mark);
        res?;
    }
    Ok(ws_val)
}

fn populate_weak_set_from_iterable(vm: &mut Vm, ws_val: JsValue, iter: JsValue) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    vm.push_root(ws_val);
    let res = (|| -> EcmaResult<()> {
        let adder = vm.get_property(ws_val, "add")?;
        if !Vm::is_callable_value(adder) {
            return Err(EcmaError::TypeError("WeakSet add is not a function".into()));
        }
        vm.push_root(adder);
        let sym_ctor = vm
            .cur_realm
            .globals
            .get("Symbol")
            .copied()
            .ok_or_else(|| EcmaError::TypeError("Object is not iterable".into()))?;
        let iter_sym = vm.get_property(sym_ctor, "iterator")?;
        let iter_key = vm.to_property_key(iter_sym).into_owned();
        let iter_method = vm.get_property(iter, &iter_key)?;
        if !Vm::is_callable_value(iter_method) {
            return Err(EcmaError::TypeError("Object is not iterable".into()));
        }
        let iter_val = vm.call_value(iter_method, iter, &[])?;
        if !is_js_object(iter_val) {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        vm.push_root(iter_val);
        let next_method = vm.get_property(iter_val, "next")?;
        if !Vm::is_callable_value(next_method) {
            return Err(EcmaError::TypeError(
                "Iterator next is not a function".into(),
            ));
        }
        vm.push_root(next_method);
        loop {
            if let Err(err) = vm.check_stop_signal() {
                vm.restore_roots(root_mark);
                return Err(err);
            }
            let iter_mark = vm.save_roots();
            let step = match vm.call_value(next_method, iter_val, &[]) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            if !is_js_object(step) {
                vm.restore_roots(iter_mark);
                return Err(EcmaError::TypeError(
                    "Iterator result is not an object".into(),
                ));
            }
            vm.push_root(step);
            let done = match vm.get_prop_ic(step, "done", u32::MAX, 0) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            if vm.is_truthy(done) {
                vm.restore_roots(iter_mark);
                break;
            }
            let item = match vm.get_prop_ic(step, "value", u32::MAX, 0) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            vm.push_root(item);
            if let Err(e) = vm.call_value(adder, ws_val, &[item]) {
                close_iterator_silent(vm, iter_val);
                vm.restore_roots(iter_mark);
                return Err(e);
            }
            vm.restore_roots(iter_mark);
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res
}

fn ws_add(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    if vm.heap.weak_set(h).is_none() {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    }
    let kh = require_weak_target(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "Invalid value used in WeakSet",
    )?;
    let exists = match vm.heap.weak_set(h) {
        Some(ws) => ws.entries.contains(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakSet receiver".into())),
    };
    if !exists {
        vm.heap.grow_accounting(WEAK_SET_ENTRY_BYTES)?;
        if let Some(ws) = vm.heap.weak_set_mut(h) {
            ws.entries.insert(kh);
        }
    }
    Ok(this)
}

fn ws_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let Some(ws) = vm.heap.weak_set(h) else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    Ok(JsValue::from_bool(ws.entries.contains(&kh)))
}

fn ws_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let Some(ws) = vm.heap.weak_set_mut(h) else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    let removed = ws.entries.remove(&kh);
    if removed {
        vm.heap.shrink_accounting(WEAK_SET_ENTRY_BYTES);
    }
    Ok(JsValue::from_bool(removed))
}

fn install_weak_ref(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let deref = vm.alloc_builtin(wr_deref)?;
    crate::builtins::intl::set_fn_meta(vm, deref, "deref", 0)?;
    let _ = vm
        .heap
        .define_property(proto, "deref", deref, non_enum, &mut vm.shapes)?;
    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: |vm, _, args| {
            let target = require_weak_target(
                vm,
                args.first().copied().unwrap_or_else(JsValue::undefined),
                "WeakRef target must be an object",
            )?;
            let h = vm.heap.alloc(HeapObject::WeakRef(JsWeakRef {
                target: Some(target),
            }))?;
            Ok(JsValue::from_handle(h))
        },
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    crate::builtins::intl::set_fn_meta(vm, ctor, "WeakRef", 1)?;
    attach_proto_and_ctor(vm, ctor, proto)?;
    vm.cur_realm.globals.insert("WeakRef".into(), ctor);
    Ok(())
}

fn wr_deref(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakRef receiver".into()));
    };
    match vm.heap.weak_ref(h) {
        Some(wr) => Ok(wr
            .target
            .map_or_else(JsValue::undefined, JsValue::from_handle)),
        _ => Err(EcmaError::TypeError("Expected WeakRef receiver".into())),
    }
}

fn install_finalization_registry(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let register = vm.alloc_builtin(fr_register)?;
    crate::builtins::intl::set_fn_meta(vm, register, "register", 2)?;
    let unregister = vm.alloc_builtin(fr_unregister)?;
    crate::builtins::intl::set_fn_meta(vm, unregister, "unregister", 1)?;
    let _ = vm
        .heap
        .define_property(proto, "register", register, non_enum, &mut vm.shapes)?;
    let _ = vm
        .heap
        .define_property(proto, "unregister", unregister, non_enum, &mut vm.shapes)?;
    crate::builtins::intl::set_to_string_tag(vm, proto, "FinalizationRegistry")?;
    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: |vm, _, args| {
            if vm.active_new_target.is_none_or(|nt| nt.is_undefined()) {
                return Err(EcmaError::TypeError(
                    "Constructor FinalizationRegistry requires 'new'".into(),
                ));
            }
            let callback = args.first().copied().unwrap_or_else(JsValue::undefined);
            let is_fn = callback
                .as_handle()
                .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn));
            if !is_fn {
                return Err(EcmaError::TypeError(
                    "FinalizationRegistry cleanup callback must be a function".into(),
                ));
            }
            let h = vm.heap.alloc(HeapObject::FinalizationRegistry(Box::new(
                JsFinalizationRegistry {
                    callback,
                    entries: Vec::new(),
                },
            )))?;
            Ok(JsValue::from_handle(h))
        },
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(id))?);
    crate::builtins::intl::set_fn_meta(vm, ctor, "FinalizationRegistry", 1)?;
    if let Some(ctor_h) = ctor.as_handle() {
        let ctor_bag = vm.resolve_prop_target(ctor_h)?;
        let proto_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, false),
        );
        let _ = vm.heap.define_property(
            ctor_bag,
            "prototype",
            JsValue::from_handle(proto),
            proto_desc,
            &mut vm.shapes,
        )?;
    }
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    vm.cur_realm
        .globals
        .insert("FinalizationRegistry".into(), ctor);
    Ok(())
}

fn attach_proto_and_ctor(vm: &mut Vm, ctor: JsValue, proto: Handle) -> EcmaResult<()> {
    if let Some(nid) = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    Ok(())
}

fn fr_register(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected FinalizationRegistry receiver".into(),
        ));
    };
    if vm.heap.finalization_registry(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected FinalizationRegistry receiver".into(),
        ));
    }
    let target = require_weak_target(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "FinalizationRegistry target must be an object",
    )?;
    let held_value = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if held_value.as_handle() == Some(target) {
        return Err(EcmaError::TypeError(
            "FinalizationRegistry target and heldValue must not be the same".into(),
        ));
    }
    let token = args.get(2).copied().filter(|v| !v.is_undefined());
    let token_h = match token {
        Some(t) => Some(require_weak_target(
            vm,
            t,
            "FinalizationRegistry unregisterToken must be an object",
        )?),
        None => None,
    };
    vm.heap.grow_accounting(24)?;
    match vm.heap.finalization_registry_mut(h) {
        Some(fr) => {
            fr.entries.push(FinalizationEntry {
                target,
                held_value,
                token: token_h,
            });
            Ok(JsValue::undefined())
        }
        _ => Err(EcmaError::TypeError(
            "Expected FinalizationRegistry receiver".into(),
        )),
    }
}

fn fr_unregister(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected FinalizationRegistry receiver".into(),
        ));
    };
    if vm.heap.finalization_registry(h).is_none() {
        return Err(EcmaError::TypeError(
            "Expected FinalizationRegistry receiver".into(),
        ));
    }
    let token_h = require_weak_target(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "FinalizationRegistry unregisterToken must be an object",
    )?;
    let removed = match vm.heap.finalization_registry_mut(h) {
        Some(fr) => {
            let before = fr.entries.len();
            fr.entries.retain(|e| e.token != Some(token_h));
            before.saturating_sub(fr.entries.len())
        }
        _ => {
            return Err(EcmaError::TypeError(
                "Expected FinalizationRegistry receiver".into(),
            ));
        }
    };
    vm.heap.shrink_accounting(removed.saturating_mul(24));
    Ok(JsValue::from_bool(removed > 0))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::vm::VmConfig;

    #[test]
    fn weak_map_and_weak_set_large_scale_and_gc_reclamation() {
        const TOTAL: usize = 5500;
        const KEEP: usize = 200;

        let mut vm = Vm::new(VmConfig::default());
        let wm_h = vm
            .heap
            .alloc(HeapObject::WeakMap(JsWeakMap::default()))
            .expect("alloc weak map");
        let wm = JsValue::from_handle(wm_h);
        vm.cur_realm.globals.insert("wm".into(), wm);

        let ws_h = vm
            .heap
            .alloc(HeapObject::WeakSet(JsWeakSet::default()))
            .expect("alloc weak set");
        let ws = JsValue::from_handle(ws_h);
        vm.cur_realm.globals.insert("ws".into(), ws);

        let mut kept_keys = Vec::with_capacity(KEEP);
        let mut kept_vals = Vec::with_capacity(KEEP);
        let mut dead_val_ref = None;

        for i in 0..TOTAL {
            let key_h = vm.heap.alloc_object(None).expect("alloc key");
            let key = JsValue::from_handle(key_h);
            let val_h = vm.heap.alloc_object(None).expect("alloc val");
            let val = JsValue::from_handle(val_h);

            wm_set(&mut vm, wm, &[key, val]).expect("wm set");
            ws_add(&mut vm, ws, &[key]).expect("ws add");

            if i < KEEP {
                vm.cur_realm.globals.insert(format!("k{i}"), key);
                kept_keys.push(key_h);
                kept_vals.push(val_h);
            } else if i == KEEP {
                let wr_h = vm
                    .heap
                    .alloc(HeapObject::WeakRef(JsWeakRef {
                        target: Some(val_h),
                    }))
                    .expect("alloc weak ref");
                vm.cur_realm
                    .globals
                    .insert("deadValRef".into(), JsValue::from_handle(wr_h));
                dead_val_ref = Some(wr_h);
            }
        }

        // Overwrite and delete one kept entry before GC, then re-insert to verify O(1) mutation.
        let sample_key = JsValue::from_handle(kept_keys[0]);
        let sample_val = JsValue::from_handle(kept_vals[0]);
        assert_eq!(
            wm_has(&mut vm, wm, &[sample_key]).expect("wm has"),
            JsValue::from_bool(true)
        );
        assert_eq!(
            wm_get(&mut vm, wm, &[sample_key]).expect("wm get"),
            sample_val
        );
        assert_eq!(
            ws_has(&mut vm, ws, &[sample_key]).expect("ws has"),
            JsValue::from_bool(true)
        );

        let replacement_h = vm.heap.alloc_object(None).expect("alloc replacement");
        let replacement = JsValue::from_handle(replacement_h);
        wm_set(&mut vm, wm, &[sample_key, replacement]).expect("wm overwrite");
        assert_eq!(
            wm_get(&mut vm, wm, &[sample_key]).expect("wm get overwritten"),
            replacement
        );
        assert_eq!(
            wm_delete(&mut vm, wm, &[sample_key]).expect("wm delete"),
            JsValue::from_bool(true)
        );
        assert_eq!(
            wm_delete(&mut vm, wm, &[sample_key]).expect("wm delete miss"),
            JsValue::from_bool(false)
        );
        assert_eq!(
            wm_has(&mut vm, wm, &[sample_key]).expect("wm has after delete"),
            JsValue::from_bool(false)
        );
        wm_set(&mut vm, wm, &[sample_key, sample_val]).expect("wm reinsert");

        let pre_wm_len = match vm.heap.weak_map(wm_h) {
            Some(m) => m.entries.len(),
            _ => panic!("expected WeakMap"),
        };
        let pre_ws_len = match vm.heap.weak_set(ws_h) {
            Some(s) => s.entries.len(),
            _ => panic!("expected WeakSet"),
        };
        assert_eq!(pre_wm_len, TOTAL);
        assert_eq!(pre_ws_len, TOTAL);

        let reclaimed = vm.collect_garbage();
        assert!(
            reclaimed > 0,
            "expected GC to reclaim unreachable weak entries"
        );

        let post_wm_len = match vm.heap.weak_map(wm_h) {
            Some(m) => m.entries.len(),
            _ => panic!("expected WeakMap"),
        };
        let post_ws_len = match vm.heap.weak_set(ws_h) {
            Some(s) => s.entries.len(),
            _ => panic!("expected WeakSet"),
        };
        assert_eq!(post_wm_len, KEEP);
        assert_eq!(post_ws_len, KEEP);

        // Ephemeron check: values mapped from live keys stay alive.
        for (&kh, &vh) in kept_keys.iter().zip(kept_vals.iter()) {
            let k = JsValue::from_handle(kh);
            let v = JsValue::from_handle(vh);
            assert_eq!(
                wm_has(&mut vm, wm, &[k]).expect("live wm has"),
                JsValue::from_bool(true)
            );
            assert_eq!(wm_get(&mut vm, wm, &[k]).expect("live wm get"), v);
            assert!(vm.heap.is_live(vh), "ephemeron value must remain alive");
            assert_eq!(
                ws_has(&mut vm, ws, &[k]).expect("live ws has"),
                JsValue::from_bool(true)
            );
        }

        // Unreachable key's value was not kept alive by the WeakMap.
        let wr_h = dead_val_ref.expect("weak ref created");
        assert!(
            wr_deref(&mut vm, JsValue::from_handle(wr_h), &[])
                .expect("deref")
                .is_undefined()
        );
    }
}
