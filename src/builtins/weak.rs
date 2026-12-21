//! `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry` built-ins.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{
    FinalizationEntry, HeapObject, JsFinalizationRegistry, JsWeakMap, JsWeakRef, JsWeakSet,
};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Returns `true` if `val` may be used as a weak key or target.
fn require_weak_target(val: JsValue, msg: &str) -> EcmaResult<Handle> {
    let Some(h) = val.as_handle() else {
        return Err(EcmaError::TypeError(msg.into()));
    };
    match h.kind() {
        HeapKind::String | HeapKind::BigInt => Err(EcmaError::TypeError(msg.into())),
        _ => Ok(h),
    }
}

/// Installs `WeakMap`, `WeakSet`, `WeakRef`, and `FinalizationRegistry`.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let wm_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.weak_map_proto = Some(wm_proto);
    install_weak_map(vm, wm_proto)?;

    let ws_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.weak_set_proto = Some(ws_proto);
    install_weak_set(vm, ws_proto)?;

    let wr_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.weak_ref_proto = Some(wr_proto);
    install_weak_ref(vm, wr_proto)?;

    let fr_proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.finalization_registry_proto = Some(fr_proto);
    install_finalization_registry(vm, fr_proto)?;
    Ok(())
}

fn install_weak_map(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 4] = [
        ("get", wm_get),
        ("set", wm_set),
        ("has", wm_has),
        ("delete", wm_delete),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(|vm, _, _args| {
        let h = vm.heap.alloc(HeapObject::WeakMap(JsWeakMap::default()))?;
        Ok(JsValue::from_handle(h))
    })?;
    attach_proto_and_ctor(vm, ctor, proto)?;
    vm.globals.insert("WeakMap".into(), ctor);
    Ok(())
}

fn wm_get(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::undefined());
    };
    let found = match vm.heap.get(h) {
        Some(HeapObject::WeakMap(wm)) => wm.entries.iter().find(|(k, _)| *k == kh).map(|(_, v)| *v),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    Ok(found.unwrap_or_else(JsValue::undefined))
}

fn wm_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let kh = require_weak_target(
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "Invalid value used as WeakMap key",
    )?;
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let existing = match vm.heap.get(h) {
        Some(HeapObject::WeakMap(wm)) => wm.entries.iter().position(|(k, _)| *k == kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    if existing.is_none() {
        vm.heap.grow_accounting(16)?;
    }
    if let Some(HeapObject::WeakMap(wm)) = vm.heap.get_mut(h) {
        if let Some(i) = existing {
            wm.entries[i].1 = val;
        } else {
            wm.entries.push((kh, val));
        }
    }
    Ok(this)
}

fn wm_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    let has = match vm.heap.get(h) {
        Some(HeapObject::WeakMap(wm)) => wm.entries.iter().any(|(k, _)| *k == kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    Ok(JsValue::from_bool(has))
}

fn wm_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakMap receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    let pos = match vm.heap.get(h) {
        Some(HeapObject::WeakMap(wm)) => wm.entries.iter().position(|(k, _)| *k == kh),
        _ => return Err(EcmaError::TypeError("Expected WeakMap receiver".into())),
    };
    if let Some(i) = pos {
        if let Some(HeapObject::WeakMap(wm)) = vm.heap.get_mut(h) {
            wm.entries.remove(i);
        }
        vm.heap.shrink_accounting(16);
        Ok(JsValue::from_bool(true))
    } else {
        Ok(JsValue::from_bool(false))
    }
}

fn install_weak_set(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 3] =
        [("add", ws_add), ("has", ws_has), ("delete", ws_delete)];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let ctor = vm.alloc_builtin(|vm, _, _args| {
        let h = vm.heap.alloc(HeapObject::WeakSet(JsWeakSet::default()))?;
        Ok(JsValue::from_handle(h))
    })?;
    attach_proto_and_ctor(vm, ctor, proto)?;
    vm.globals.insert("WeakSet".into(), ctor);
    Ok(())
}

fn ws_add(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let kh = require_weak_target(
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "Invalid value used in WeakSet",
    )?;
    let exists = match vm.heap.get(h) {
        Some(HeapObject::WeakSet(ws)) => ws.entries.contains(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakSet receiver".into())),
    };
    if !exists {
        vm.heap.grow_accounting(8)?;
        if let Some(HeapObject::WeakSet(ws)) = vm.heap.get_mut(h) {
            ws.entries.push(kh);
        }
    }
    Ok(this)
}

fn ws_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    let has = match vm.heap.get(h) {
        Some(HeapObject::WeakSet(ws)) => ws.entries.contains(&kh),
        _ => return Err(EcmaError::TypeError("Expected WeakSet receiver".into())),
    };
    Ok(JsValue::from_bool(has))
}

fn ws_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakSet receiver".into()));
    };
    let Some(kh) = args.first().copied().and_then(JsValue::as_handle) else {
        return Ok(JsValue::from_bool(false));
    };
    let pos = match vm.heap.get(h) {
        Some(HeapObject::WeakSet(ws)) => ws.entries.iter().position(|k| *k == kh),
        _ => return Err(EcmaError::TypeError("Expected WeakSet receiver".into())),
    };
    if let Some(i) = pos {
        if let Some(HeapObject::WeakSet(ws)) = vm.heap.get_mut(h) {
            ws.entries.remove(i);
        }
        vm.heap.shrink_accounting(8);
        Ok(JsValue::from_bool(true))
    } else {
        Ok(JsValue::from_bool(false))
    }
}

fn install_weak_ref(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let deref = vm.alloc_builtin(wr_deref)?;
    let _ = vm
        .heap
        .set_property(proto, "deref", deref, &mut vm.shapes)?;
    let ctor = vm.alloc_builtin(|vm, _, args| {
        let target = require_weak_target(
            args.first().copied().unwrap_or_else(JsValue::undefined),
            "WeakRef target must be an object",
        )?;
        let h = vm.heap.alloc(HeapObject::WeakRef(JsWeakRef {
            target: Some(target),
        }))?;
        Ok(JsValue::from_handle(h))
    })?;
    attach_proto_and_ctor(vm, ctor, proto)?;
    vm.globals.insert("WeakRef".into(), ctor);
    Ok(())
}

fn wr_deref(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected WeakRef receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::WeakRef(wr)) => Ok(wr
            .target
            .map_or_else(JsValue::undefined, JsValue::from_handle)),
        _ => Err(EcmaError::TypeError("Expected WeakRef receiver".into())),
    }
}

fn install_finalization_registry(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let register = vm.alloc_builtin(fr_register)?;
    let unregister = vm.alloc_builtin(fr_unregister)?;
    let _ = vm
        .heap
        .set_property(proto, "register", register, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(proto, "unregister", unregister, &mut vm.shapes)?;
    let ctor = vm.alloc_builtin(|vm, _, args| {
        let callback = args.first().copied().unwrap_or_else(JsValue::undefined);
        let is_fn = callback
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn));
        if !is_fn {
            return Err(EcmaError::TypeError(
                "FinalizationRegistry cleanup callback must be a function".into(),
            ));
        }
        let h = vm
            .heap
            .alloc(HeapObject::FinalizationRegistry(JsFinalizationRegistry {
                callback,
                entries: Vec::new(),
            }))?;
        Ok(JsValue::from_handle(h))
    })?;
    attach_proto_and_ctor(vm, ctor, proto)?;
    vm.globals.insert("FinalizationRegistry".into(), ctor);
    Ok(())
}

fn attach_proto_and_ctor(vm: &mut Vm, ctor: JsValue, proto: Handle) -> EcmaResult<()> {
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
    Ok(())
}

fn fr_register(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected FinalizationRegistry receiver".into(),
        ));
    };
    let target = require_weak_target(
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "FinalizationRegistry target must be an object",
    )?;
    let held_value = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let token = args.get(2).copied().filter(|v| !v.is_undefined());
    let token_h = match token {
        Some(t) => Some(require_weak_target(
            t,
            "FinalizationRegistry unregisterToken must be an object",
        )?),
        None => None,
    };
    vm.heap.grow_accounting(24)?;
    match vm.heap.get_mut(h) {
        Some(HeapObject::FinalizationRegistry(fr)) => {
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
    let token_h = require_weak_target(
        args.first().copied().unwrap_or_else(JsValue::undefined),
        "FinalizationRegistry unregisterToken must be an object",
    )?;
    let removed = match vm.heap.get_mut(h) {
        Some(HeapObject::FinalizationRegistry(fr)) => {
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
