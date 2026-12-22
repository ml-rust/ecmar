//! `Proxy` constructor, `Proxy.revocable`, trap dispatch helpers, and `Reflect`.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, JsProxy};
use crate::property::PropertyKind;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Installs global `Proxy` and `Reflect` namespaces.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let proxy_ctor = vm.alloc_builtin(proxy_ctor)?;
    if let Some(nid) = proxy_ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let revocable = vm.alloc_builtin(proxy_revocable)?;
        vm.set_native_prop(nid, "revocable", revocable)?;
    }
    vm.globals.insert("Proxy".into(), proxy_ctor);

    let reflect = vm.heap.alloc_object(Some(object_proto))?;
    let methods: [(&str, crate::vm::BuiltinFn); 13] = [
        ("get", reflect_get),
        ("set", reflect_set),
        ("has", reflect_has),
        ("deleteProperty", reflect_delete_property),
        ("apply", reflect_apply),
        ("construct", reflect_construct),
        ("ownKeys", reflect_own_keys),
        ("getOwnPropertyDescriptor", reflect_get_own_prop_desc),
        ("defineProperty", reflect_define_property),
        ("getPrototypeOf", reflect_get_prototype_of),
        ("setPrototypeOf", reflect_set_prototype_of),
        ("isExtensible", reflect_is_extensible),
        ("preventExtensions", reflect_prevent_extensions),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(reflect, name, val, &mut vm.shapes)?;
    }
    vm.globals
        .insert("Reflect".into(), JsValue::from_handle(reflect));
    Ok(())
}

fn is_object_like(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

fn is_callable(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
        )
    })
}

fn alloc_proxy(vm: &mut Vm, target: JsValue, handler: JsValue) -> EcmaResult<Handle> {
    if !is_object_like(target) || !is_object_like(handler) {
        return Err(EcmaError::TypeError(
            "Cannot create proxy with a non-object as target or handler".into(),
        ));
    }
    vm.heap.alloc(HeapObject::Proxy(JsProxy {
        target,
        handler,
        revoked: false,
    }))
}

fn proxy_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let handler = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let h = alloc_proxy(vm, target, handler)?;
    Ok(JsValue::from_handle(h))
}

fn proxy_revocable(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    let handler = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let proxy_h = alloc_proxy(vm, target, handler)?;
    let revoke_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, _args| {
            if let Some(HeapObject::Proxy(px)) = vm.heap.get_mut(proxy_h) {
                px.revoked = true;
                px.target = JsValue::null();
                px.handler = JsValue::null();
            }
            Ok(JsValue::undefined())
        }),
        &[JsValue::from_handle(proxy_h)],
    )?;
    let out = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm
        .heap
        .set_property(out, "proxy", JsValue::from_handle(proxy_h), &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(out, "revoke", revoke_fn, &mut vm.shapes)?;
    Ok(JsValue::from_handle(out))
}

/// Extracts `(target, handler)` from a non-revoked proxy handle, or raises `TypeError`.
pub(crate) fn proxy_parts(vm: &Vm, handle: Handle) -> EcmaResult<(JsValue, JsValue)> {
    match vm.heap.get(handle) {
        Some(HeapObject::Proxy(px)) if !px.revoked => Ok((px.target, px.handler)),
        Some(HeapObject::Proxy(_)) => Err(EcmaError::TypeError(
            "Cannot perform operation on a proxy that has been revoked".into(),
        )),
        _ => Err(EcmaError::TypeError("Expected Proxy object".into())),
    }
}

/// Runs `f` while enforcing `max_call_depth` on recursive `Proxy` trap dispatch.
fn with_proxy_guard<T>(vm: &mut Vm, f: impl FnOnce(&mut Vm) -> EcmaResult<T>) -> EcmaResult<T> {
    if vm.proxy_depth >= vm.max_call_depth
        || vm.frames.len() + vm.active_jit_frames_len() >= vm.max_call_depth
    {
        return Err(EcmaError::RangeError(
            "Maximum call stack size exceeded".into(),
        ));
    }
    vm.proxy_depth += 1;
    let res = f(vm);
    vm.proxy_depth = vm.proxy_depth.saturating_sub(1);
    res
}

/// Looks up a trap function on a proxy's handler object.
pub(crate) fn get_proxy_trap(
    vm: &mut Vm,
    handler: JsValue,
    trap_name: &str,
) -> EcmaResult<Option<JsValue>> {
    if handler.as_handle().is_none() {
        return Ok(None);
    }
    let trap = vm.get_prop_ic(handler, trap_name, u32::MAX, 0)?;
    if trap.is_nullish() {
        return Ok(None);
    }
    if !is_callable(trap) {
        return Err(EcmaError::TypeError(format!(
            "Proxy trap '{trap_name}' is not a function"
        )));
    }
    Ok(Some(trap))
}

fn to_proxy_key(vm: &mut Vm, key: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = key.as_handle()
        && matches!(h.kind(), HeapKind::String | HeapKind::Symbol)
    {
        return Ok(key);
    }
    let s = vm.to_js_string(key)?;
    vm.heap.alloc_string(s)
}

/// Dispatches `Proxy` `get` trap or forwards to `target`.
pub(crate) fn proxy_get(
    vm: &mut Vm,
    proxy_h: Handle,
    key: JsValue,
    receiver: JsValue,
) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let key = to_proxy_key(vm, key)?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "get")? {
            return vm.call_value(trap, handler, &[target, key, receiver]);
        }
        vm.get_index(target, key)
    })
}

/// Dispatches `Proxy` `get` trap using an already-allocated string or symbol key handle.
#[inline]
pub(crate) fn proxy_get_with_handle(
    vm: &mut Vm,
    proxy_h: Handle,
    key: Handle,
    receiver: JsValue,
) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let key = JsValue::from_handle(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "get")? {
            return vm.call_value(trap, handler, &[target, key, receiver]);
        }
        vm.get_index(target, key)
    })
}

/// Dispatches `Proxy` `set` trap or forwards to `target`.
pub(crate) fn proxy_set(
    vm: &mut Vm,
    proxy_h: Handle,
    key: JsValue,
    value: JsValue,
    receiver: JsValue,
) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let key = to_proxy_key(vm, key)?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "set")? {
            let out = vm.call_value(trap, handler, &[target, key, value, receiver])?;
            return Ok(vm.is_truthy(out));
        }
        vm.set_index(target, key, value)?;
        Ok(true)
    })
}

/// Dispatches `Proxy` `set` trap using an already-allocated string or symbol key handle.
#[inline]
pub(crate) fn proxy_set_with_handle(
    vm: &mut Vm,
    proxy_h: Handle,
    key: Handle,
    value: JsValue,
    receiver: JsValue,
) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let key = JsValue::from_handle(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "set")? {
            let out = vm.call_value(trap, handler, &[target, key, value, receiver])?;
            return Ok(vm.is_truthy(out));
        }
        vm.set_index(target, key, value)?;
        Ok(true)
    })
}

/// Dispatches `Proxy` `has` trap or forwards to `target`.
pub(crate) fn proxy_has(vm: &mut Vm, proxy_h: Handle, key: JsValue) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let key = to_proxy_key(vm, key)?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "has")? {
            let out = vm.call_value(trap, handler, &[target, key])?;
            return Ok(vm.is_truthy(out));
        }
        Ok(vm.has_property(target, key))
    })
}

/// Dispatches `Proxy` `deleteProperty` trap or forwards to `target`.
pub(crate) fn proxy_delete_property(
    vm: &mut Vm,
    proxy_h: Handle,
    key: JsValue,
) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let key = to_proxy_key(vm, key)?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "deleteProperty")? {
            let out = vm.call_value(trap, handler, &[target, key])?;
            return Ok(vm.is_truthy(out));
        }
        vm.delete_property(target, key)
    })
}

/// Dispatches `Proxy` `apply` trap or forwards call to `target`.
pub(crate) fn proxy_apply(
    vm: &mut Vm,
    proxy_h: Handle,
    this_arg: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "apply")? {
            let arr = vm.heap.alloc_array(args.to_vec())?;
            return vm.call_value(
                trap,
                handler,
                &[target, this_arg, JsValue::from_handle(arr)],
            );
        }
        vm.call_value(target, this_arg, args)
    })
}

/// Dispatches `Proxy` `construct` trap or forwards `new` to `target`.
pub(crate) fn proxy_construct(
    vm: &mut Vm,
    proxy_h: Handle,
    args: &[JsValue],
    new_target: JsValue,
) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "construct")? {
            let arr = vm.heap.alloc_array(args.to_vec())?;
            let out = vm.call_value(
                trap,
                handler,
                &[target, JsValue::from_handle(arr), new_target],
            )?;
            if !is_object_like(out) {
                return Err(EcmaError::TypeError(
                    "construct trap must return an object".into(),
                ));
            }
            return Ok(out);
        }
        vm.exec_new(target, args)
    })
}

/// Dispatches `Proxy` `ownKeys` trap or forwards to `target`.
pub(crate) fn proxy_own_keys(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<Vec<String>> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "ownKeys")? {
            let out = vm.call_value(trap, handler, &[target])?;
            if let Some(h) = out.as_handle()
                && let Some(HeapObject::Array(items)) = vm.heap.get(h)
            {
                return Ok(items.iter().map(|v| vm.format_value(*v)).collect());
            }
            return Err(EcmaError::TypeError(
                "Proxy ownKeys trap must return an array".into(),
            ));
        }
        Ok(vm.own_keys(target))
    })
}

/// Dispatches `Proxy` `getOwnPropertyDescriptor` trap or forwards to `target`.
pub(crate) fn proxy_get_own_descriptor(
    vm: &mut Vm,
    proxy_h: Handle,
    key: JsValue,
) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "getOwnPropertyDescriptor")? {
            return vm.call_value(trap, handler, &[target, key]);
        }
        reflect_get_own_prop_desc(vm, JsValue::undefined(), &[target, key])
    })
}

/// Returns own enumerable string keys of a `Proxy`, calling `ownKeys` and
/// filtering each key through `getOwnPropertyDescriptor` (ECMA-262 §7.3.23).
pub(crate) fn proxy_enumerable_own_keys(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<Vec<String>> {
    let raw_keys = proxy_own_keys(vm, proxy_h)?;
    let mut out = Vec::with_capacity(raw_keys.len());
    for key in raw_keys {
        if Vm::is_symbol_key(&key) {
            continue;
        }
        let key_val = vm.heap.alloc_string(key.clone())?;
        let desc = proxy_get_own_descriptor(vm, proxy_h, key_val)?;
        if is_object_like(desc) {
            let enumerable = vm.get_property(desc, "enumerable")?;
            if vm.is_truthy(enumerable) {
                out.push(key);
            }
        }
    }
    Ok(out)
}

/// Dispatches `Proxy` `defineProperty` trap or forwards to `target`.
pub(crate) fn proxy_define_property(
    vm: &mut Vm,
    proxy_h: Handle,
    key: JsValue,
    desc: JsValue,
) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "defineProperty")? {
            let out = vm.call_value(trap, handler, &[target, key, desc])?;
            return Ok(vm.is_truthy(out));
        }
        let res = reflect_define_property(vm, JsValue::undefined(), &[target, key, desc])?;
        Ok(vm.is_truthy(res))
    })
}

/// Dispatches `Proxy` `getPrototypeOf` trap or forwards to `target`.
pub(crate) fn proxy_get_prototype_of(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "getPrototypeOf")? {
            return vm.call_value(trap, handler, &[target]);
        }
        reflect_get_prototype_of(vm, JsValue::undefined(), &[target])
    })
}

/// Dispatches `Proxy` `setPrototypeOf` trap or forwards to `target`.
pub(crate) fn proxy_set_prototype_of(
    vm: &mut Vm,
    proxy_h: Handle,
    proto: JsValue,
) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "setPrototypeOf")? {
            let out = vm.call_value(trap, handler, &[target, proto])?;
            return Ok(vm.is_truthy(out));
        }
        let res = reflect_set_prototype_of(vm, JsValue::undefined(), &[target, proto])?;
        Ok(vm.is_truthy(res))
    })
}

/// Dispatches `Proxy` `isExtensible` trap or forwards to `target`.
pub(crate) fn proxy_is_extensible(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "isExtensible")? {
            let out = vm.call_value(trap, handler, &[target])?;
            return Ok(vm.is_truthy(out));
        }
        let res = reflect_is_extensible(vm, JsValue::undefined(), &[target])?;
        Ok(vm.is_truthy(res))
    })
}

/// Dispatches `Proxy` `preventExtensions` trap or forwards to `target`.
pub(crate) fn proxy_prevent_extensions(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "preventExtensions")? {
            let out = vm.call_value(trap, handler, &[target])?;
            return Ok(vm.is_truthy(out));
        }
        let res = reflect_prevent_extensions(vm, JsValue::undefined(), &[target])?;
        Ok(vm.is_truthy(res))
    })
}

fn require_object_arg(args: &[JsValue], fn_name: &str) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_object_like(target) {
        return Err(EcmaError::TypeError(format!(
            "Reflect.{fn_name} called on non-object"
        )));
    }
    Ok(target)
}

const MAX_PROTO_DEPTH: usize = 64;

enum PropLookup {
    Data(JsValue),
    Accessor {
        getter: Option<JsValue>,
        setter: Option<JsValue>,
    },
    Proxy(Handle),
    NotFound,
}

fn find_ordinary_property(vm: &Vm, start: Handle, name: &str) -> PropLookup {
    let mut cur = Some(start);
    let mut depth = 0usize;
    while let Some(h) = cur {
        if depth > MAX_PROTO_DEPTH {
            break;
        }
        depth += 1;
        match vm.heap.get(h) {
            Some(HeapObject::Proxy(_)) => return PropLookup::Proxy(h),
            Some(HeapObject::Object(o)) => {
                if let Some(dict) = o.dict.as_ref() {
                    if let Some((val, desc_opt)) = dict.get(name) {
                        if let Some(desc) = desc_opt
                            && let PropertyKind::Accessor { getter, setter } = desc.kind
                        {
                            return PropLookup::Accessor { getter, setter };
                        }
                        return PropLookup::Data(val);
                    }
                } else if let Some(slot) = vm.shapes.lookup(o.shape, name) {
                    if let Some(desc) = o.descriptors.as_ref().and_then(|d| d.get(&slot))
                        && let PropertyKind::Accessor { getter, setter } = desc.kind
                    {
                        return PropLookup::Accessor { getter, setter };
                    }
                    let val = vm
                        .heap
                        .get_object_slot(h, slot)
                        .unwrap_or_else(JsValue::undefined);
                    return PropLookup::Data(val);
                }
                cur = o.proto;
            }
            _ => break,
        }
    }
    PropLookup::NotFound
}

fn reflect_get(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "get")?;
    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let receiver = args.get(2).copied().unwrap_or(target);
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            return proxy_get(vm, h, key, receiver);
        }
        let name = vm.to_property_key(key);
        match find_ordinary_property(vm, h, &name) {
            PropLookup::Accessor {
                getter: Some(g), ..
            } => return vm.call_value(g, receiver, &[]),
            PropLookup::Accessor { getter: None, .. } => return Ok(JsValue::undefined()),
            PropLookup::Data(val) => return Ok(val),
            PropLookup::Proxy(proto_h) => return proxy_get(vm, proto_h, key, receiver),
            PropLookup::NotFound => {}
        }
    }
    vm.get_index(target, key)
}

fn reflect_set(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "set")?;
    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let value = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let receiver = args.get(3).copied().unwrap_or(target);
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let ok = proxy_set(vm, h, key, value, receiver)?;
            return Ok(JsValue::from_bool(ok));
        }
        let name = vm.to_property_key(key);
        match find_ordinary_property(vm, h, &name) {
            PropLookup::Accessor {
                setter: Some(s), ..
            } => {
                vm.call_value(s, receiver, &[value])?;
                return Ok(JsValue::from_bool(true));
            }
            PropLookup::Accessor { setter: None, .. } => {
                return Ok(JsValue::from_bool(false));
            }
            PropLookup::Proxy(proto_h) => {
                let ok = proxy_set(vm, proto_h, key, value, receiver)?;
                return Ok(JsValue::from_bool(ok));
            }
            PropLookup::Data(_) | PropLookup::NotFound => {}
        }
    }
    let ok = vm.set_index(target, key, value).is_ok();
    Ok(JsValue::from_bool(ok))
}

fn reflect_has(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "has")?;
    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        let ok = proxy_has(vm, h, key)?;
        return Ok(JsValue::from_bool(ok));
    }
    Ok(JsValue::from_bool(vm.has_property(target, key)))
}

fn reflect_delete_property(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "deleteProperty")?;
    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let ok = vm.delete_property(target, key)?;
    Ok(JsValue::from_bool(ok))
}

fn reflect_apply(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_callable(target) {
        return Err(EcmaError::TypeError(
            "Reflect.apply target is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let arg_list = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let call_args = match arg_list.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Array(a)) => a.clone(),
        _ => Vec::new(),
    };
    vm.call_value(target, this_arg, &call_args)
}

fn reflect_construct(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_callable(target) {
        return Err(EcmaError::TypeError(
            "Reflect.construct target is not a constructor".into(),
        ));
    }
    let arg_list = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let call_args = match arg_list.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Array(a)) => a.clone(),
        Some(_) => {
            let len_val = vm.get_property(arg_list, "length")?;
            let raw_len = vm.to_number(len_val);
            let len = if raw_len.is_finite() && raw_len > 0.0 {
                (raw_len.trunc() as usize).min(65_535)
            } else {
                0
            };
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let key = i32::try_from(i)
                    .map(JsValue::from_int)
                    .unwrap_or_else(|_| JsValue::from_f64(i as f64));
                out.push(vm.get_index(arg_list, key)?);
            }
            out
        }
        None => Vec::new(),
    };
    let new_target = args.get(2).copied().filter(|v| !v.is_undefined());
    if let Some(nt) = new_target
        && !is_callable(nt)
    {
        return Err(EcmaError::TypeError(
            "Reflect.construct newTarget is not a constructor".into(),
        ));
    }
    vm.exec_new_with_target(target, &call_args, new_target)
}

fn reflect_own_keys(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "ownKeys")?;
    let keys = if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        proxy_own_keys(vm, h)?
    } else {
        vm.own_keys(target)
    };
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(vm.heap.alloc_string(k)?);
    }
    let arr = vm.heap.alloc_array(vals)?;
    Ok(JsValue::from_handle(arr))
}

fn reflect_get_own_prop_desc(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "getOwnPropertyDescriptor")?;
    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        return proxy_get_own_descriptor(vm, h, key);
    }
    let obj = vm
        .globals
        .get("Object")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let desc_fn = vm.get_prop_ic(obj, "getOwnPropertyDescriptor", u32::MAX, 0)?;
    if is_callable(desc_fn) {
        return vm.call_value(desc_fn, obj, &[target, key]);
    }
    Ok(JsValue::undefined())
}

fn reflect_define_property(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "defineProperty")?;
    let key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let desc = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        let ok = proxy_define_property(vm, h, key, desc)?;
        return Ok(JsValue::from_bool(ok));
    }
    let obj = vm
        .globals
        .get("Object")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let def_fn = vm.get_prop_ic(obj, "defineProperty", u32::MAX, 0)?;
    if is_callable(def_fn) {
        let ok = vm.call_value(def_fn, obj, &[target, key, desc]).is_ok();
        return Ok(JsValue::from_bool(ok));
    }
    Ok(JsValue::from_bool(false))
}

fn reflect_get_prototype_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "getPrototypeOf")?;
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        return proxy_get_prototype_of(vm, h);
    }
    let obj = vm
        .globals
        .get("Object")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let fn_v = vm.get_prop_ic(obj, "getPrototypeOf", u32::MAX, 0)?;
    if is_callable(fn_v) {
        return vm.call_value(fn_v, obj, &[target]);
    }
    Ok(JsValue::null())
}

fn reflect_set_prototype_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "setPrototypeOf")?;
    let proto = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        let ok = proxy_set_prototype_of(vm, h, proto)?;
        return Ok(JsValue::from_bool(ok));
    }
    let obj = vm
        .globals
        .get("Object")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let fn_v = vm.get_prop_ic(obj, "setPrototypeOf", u32::MAX, 0)?;
    if is_callable(fn_v) {
        let ok = vm.call_value(fn_v, obj, &[target, proto]).is_ok();
        return Ok(JsValue::from_bool(ok));
    }
    Ok(JsValue::from_bool(false))
}

fn reflect_is_extensible(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "isExtensible")?;
    let extensible = crate::builtins::is_extensible_value(vm, target)?;
    Ok(JsValue::from_bool(extensible))
}

fn reflect_prevent_extensions(
    vm: &mut Vm,
    _this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "preventExtensions")?;
    if let Some(h) = target.as_handle() {
        match h.kind() {
            HeapKind::Proxy => {
                let ok = proxy_prevent_extensions(vm, h)?;
                return Ok(JsValue::from_bool(ok));
            }
            HeapKind::Object | HeapKind::Array | HeapKind::Function | HeapKind::NativeFn => {
                let bag = vm.resolve_prop_target(h)?;
                vm.heap.prevent_extensions(bag);
            }
            _ => {}
        }
    }
    Ok(JsValue::from_bool(true))
}
