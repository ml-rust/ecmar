//! `Proxy` constructor, `Proxy.revocable`, trap dispatch helpers, and `Reflect`.

use crate::atom::PropertyKey;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{CellRef, HeapObject, JsProxy};
use crate::property::PropertyKind;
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
    let _ = vm.heap.define_property(
        bag,
        "length",
        JsValue::from_int(length),
        desc,
        &mut vm.shapes,
    )?;
    let name_val = vm.heap.alloc_string(name)?;
    let _ = vm
        .heap
        .define_property(bag, "name", name_val, desc, &mut vm.shapes)?;
    Ok(())
}

fn set_to_string_tag(vm: &mut Vm, obj: Handle, tag: &str) -> EcmaResult<()> {
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
        && tag_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(tag_sym).into_owned();
        let val = vm.heap.alloc_string(tag)?;
        let desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = vm
            .heap
            .define_property(obj, &key, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

/// Installs global `Proxy` and `Reflect` namespaces.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let method_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let proxy_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: proxy_ctor,
        prototype: object_proto,
    });
    let proxy_ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(proxy_ctor_id))?);
    set_fn_meta(vm, proxy_ctor, "Proxy", 2)?;
    if let Some(h) = proxy_ctor.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
        let revocable = vm.alloc_builtin(proxy_revocable)?;
        set_fn_meta(vm, revocable, "revocable", 2)?;
        let _ =
            vm.heap
                .define_property(bag, "revocable", revocable, method_desc, &mut vm.shapes)?;
    }
    vm.globals.insert("Proxy".into(), proxy_ctor);

    let reflect = vm.heap.alloc_object(Some(object_proto))?;
    let methods: [(&str, crate::vm::BuiltinFn, i32); 13] = [
        ("get", reflect_get, 2),
        ("set", reflect_set, 3),
        ("has", reflect_has, 2),
        ("deleteProperty", reflect_delete_property, 2),
        ("apply", reflect_apply, 3),
        ("construct", reflect_construct, 2),
        ("ownKeys", reflect_own_keys, 1),
        ("getOwnPropertyDescriptor", reflect_get_own_prop_desc, 2),
        ("defineProperty", reflect_define_property, 3),
        ("getPrototypeOf", reflect_get_prototype_of, 1),
        ("setPrototypeOf", reflect_set_prototype_of, 2),
        ("isExtensible", reflect_is_extensible, 1),
        ("preventExtensions", reflect_prevent_extensions, 1),
    ];
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(reflect, name, val, method_desc, &mut vm.shapes)?;
    }
    set_to_string_tag(vm, reflect, "Reflect")?;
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
    let callable = target.as_handle().is_some_and(|th| match th.kind() {
        HeapKind::Function | HeapKind::NativeFn => true,
        HeapKind::Proxy => vm.heap.proxy(th).is_some_and(|px| px.callable),
        _ => false,
    });
    vm.heap.alloc(HeapObject::Proxy(JsProxy {
        target,
        handler,
        revoked: false,
        callable,
    }))
}

fn proxy_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.active_new_target.is_none_or(|nt| nt.is_undefined()) {
        return Err(EcmaError::TypeError(
            "Constructor Proxy requires 'new'".into(),
        ));
    }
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
            if let Some(px) = vm.heap.proxy_mut(proxy_h) {
                px.revoked = true;
                px.target = JsValue::null();
                px.handler = JsValue::null();
            }
            Ok(JsValue::undefined())
        }),
        &[JsValue::from_handle(proxy_h)],
    )?;
    set_fn_meta(vm, revoke_fn, "", 0)?;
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
    match vm.heap.proxy(handle) {
        Some(px) if !px.revoked => Ok((px.target, px.handler)),
        Some(_) => Err(EcmaError::TypeError(
            "Cannot perform operation on a proxy that has been revoked".into(),
        )),
        _ => Err(EcmaError::TypeError("Expected Proxy object".into())),
    }
}

/// Runs `f` while enforcing `max_call_depth` on recursive `Proxy` trap dispatch.
fn with_proxy_guard<T>(vm: &mut Vm, f: impl FnOnce(&mut Vm) -> EcmaResult<T>) -> EcmaResult<T> {
    if vm.proxy_depth >= vm.max_call_depth || vm.frames.len() >= vm.max_call_depth {
        return Err(EcmaError::RangeError(
            "Maximum call stack size exceeded".into(),
        ));
    }
    vm.proxy_depth += 1;
    let res = f(vm);
    vm.proxy_depth = vm.proxy_depth.saturating_sub(1);
    res
}

/// Borrowed or stack-formatted property key, avoiding heap `String` allocation for symbols.
enum KeyBuf<'a> {
    Cow(std::borrow::Cow<'a, str>),
    Symbol { buf: [u8; 32], len: usize },
}

impl KeyBuf<'_> {
    #[inline]
    fn as_str(&self) -> &str {
        match self {
            KeyBuf::Cow(c) => c.as_ref(),
            KeyBuf::Symbol { buf, len } => std::str::from_utf8(&buf[..*len]).unwrap_or(""),
        }
    }
}

#[inline]
fn key_buf(vm: &Vm, key: JsValue) -> KeyBuf<'_> {
    if let Some(s) = vm.heap.as_str(key) {
        return KeyBuf::Cow(s);
    }
    if let Some(h) = key.as_handle()
        && let Some(sym) = vm.heap.symbol(h)
    {
        let mut buf = [0u8; 32];
        let prefix = crate::vm::SYMBOL_KEY_PREFIX.as_bytes();
        let mut pos = prefix.len();
        buf[..pos].copy_from_slice(prefix);
        let mut n = sym.id;
        let mut digits = [0u8; 20];
        let mut dlen = 0usize;
        if n == 0 {
            digits[0] = b'0';
            dlen = 1;
        } else {
            while n > 0 {
                digits[dlen] = b'0' + (n % 10) as u8;
                n /= 10;
                dlen += 1;
            }
        }
        while dlen > 0 {
            dlen -= 1;
            buf[pos] = digits[dlen];
            pos += 1;
        }
        return KeyBuf::Symbol { buf, len: pos };
    }
    KeyBuf::Cow(std::borrow::Cow::Owned(vm.format_value(key)))
}

/// Looks up a trap function on a proxy's handler object.
pub(crate) fn get_proxy_trap(
    vm: &mut Vm,
    handler: JsValue,
    trap_name: &str,
) -> EcmaResult<Option<JsValue>> {
    let Some(h) = handler.as_handle() else {
        return Ok(None);
    };
    if h.kind() == HeapKind::Object
        && let Some(o) = vm.heap.obj(h)
        && !o.is_dict()
        && let Some(key) = vm.wk.trap(trap_name)
        && let Some(slot) = vm.shapes.lookup_key(o.shape(), key)
        && vm.shapes.slot_attrs(o.shape(), slot) == crate::shape::SlotAttrs::DEFAULT
    {
        let trap = vm
            .heap
            .get_object_slot(h, slot)
            .unwrap_or_else(JsValue::undefined);
        if trap.is_nullish() {
            return Ok(None);
        }
        if !is_callable(trap) {
            return Err(EcmaError::TypeError(format!(
                "Proxy trap '{trap_name}' is not a function"
            )));
        }
        return Ok(Some(trap));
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

/// Returns `true` when `handler` is a plain non-dict `Object` whose prototype chain consists
/// solely of plain non-dict `Object`s with no `trap_name` property (or a nullish plain data slot).
#[inline]
fn has_no_trap_fast(vm: &Vm, handler: JsValue, trap_name: &str) -> bool {
    let mut cur = handler.as_handle();
    let mut depth = 0usize;
    while let Some(h) = cur {
        if depth > MAX_PROTO_DEPTH || h.kind() != HeapKind::Object {
            return false;
        }
        if Some(h) == vm.global_this.as_handle() {
            return false;
        }
        depth += 1;
        let Some(o) = vm.heap.obj(h) else {
            return false;
        };
        if o.is_dict() {
            return false;
        }
        if let Some(slot) = vm
            .wk
            .trap(trap_name)
            .and_then(|key| vm.shapes.lookup_key(o.shape(), key))
        {
            if vm.shapes.slot_attrs(o.shape(), slot) != crate::shape::SlotAttrs::DEFAULT {
                return false;
            }
            let val = vm
                .heap
                .get_object_slot(h, slot)
                .unwrap_or_else(JsValue::undefined);
            return val.is_nullish();
        }
        cur = o.proto();
    }
    true
}

/// Returns `Ok(Some(slot))` if `obj_h` is a non-dict plain `Object` with a writable own data
/// property `key`. Returns `Err(())` if `obj_h` has a non-writable own data property or
/// own accessor property. Returns `Ok(None)` if absent or in dict mode.
#[inline]
fn lookup_writable_own_slot(
    vm: &Vm,
    obj_h: Handle,
    key: Option<PropertyKey>,
) -> Result<Option<u32>, ()> {
    let Some(o) = vm.heap.obj(obj_h) else {
        return Ok(None);
    };
    if o.is_dict() {
        return Ok(None);
    }
    let Some(slot) = key.and_then(|k| vm.shapes.lookup_key(o.shape(), k)) else {
        return Ok(None);
    };
    // `Object.freeze` can set the header flag without changing the shape.
    if o.frozen() || !vm.shapes.slot_attrs(o.shape(), slot).is_writable_data() {
        return Err(());
    }
    Ok(Some(slot))
}

/// Returns the interned key and name of a property key value, without copying the name
/// of a key that is already interned.
fn reflect_key(vm: &mut Vm, key: JsValue) -> (PropertyKey, std::sync::Arc<str>) {
    let found = {
        let name = key_buf(vm, key);
        vm.shapes.atoms.lookup_key(name.as_str())
    };
    if let Some(pk @ (PropertyKey::String(atom) | PropertyKey::Symbol(atom))) = found
        && let Some(name) = vm.shapes.atoms.arc_str(atom)
    {
        return (pk, name);
    }
    let name: std::sync::Arc<str> = std::sync::Arc::from(key_buf(vm, key).as_str());
    (vm.shapes.atoms.key(&name), name)
}

fn prop_key_to_js_value(vm: &mut Vm, key: &str) -> EcmaResult<JsValue> {
    if let Some(id_str) = key.strip_prefix(crate::vm::SYMBOL_KEY_PREFIX)
        && let Ok(id) = id_str.parse::<u64>()
    {
        let description = vm.symbol_description(id);
        return Ok(JsValue::from_handle(vm.heap.alloc(HeapObject::Symbol(
            crate::heap::JsSymbol { id, description },
        ))?));
    }
    vm.heap.alloc_string(key)
}

fn to_proxy_key(vm: &mut Vm, key: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = key.as_handle() {
        if h.kind() == HeapKind::Symbol {
            return Ok(key);
        }
        if h.kind() == HeapKind::String {
            if let Some(s) = vm.heap.get_string(h)
                && let Some(id_str) = s.strip_prefix(crate::vm::SYMBOL_KEY_PREFIX)
                && let Ok(id) = id_str.parse::<u64>()
            {
                let description = vm.symbol_description(id);
                return Ok(JsValue::from_handle(vm.heap.alloc(HeapObject::Symbol(
                    crate::heap::JsSymbol { id, description },
                ))?));
            }
            return Ok(key);
        }
    }
    let s = vm.to_js_string(key)?;
    prop_key_to_js_value(vm, &s)
}

fn same_value(vm: &Vm, a: JsValue, b: JsValue) -> bool {
    if let (Some(sa), Some(sb)) = (
        a.as_handle().and_then(|h| vm.heap.get_string(h)),
        b.as_handle().and_then(|h| vm.heap.get_string(h)),
    ) {
        sa == sb
    } else {
        a.to_bits() == b.to_bits()
            || (a.as_f64().is_some_and(f64::is_nan) && b.as_f64().is_some_and(f64::is_nan))
    }
}

/// Returns `true` for an unfrozen shape-mode ordinary object with default attributes on
/// every property. Such a target has no non-configurable property, so no `get` or `set`
/// invariant can fail. `Object.freeze` sets a header flag and leaves the shape unchanged.
#[inline]
fn has_only_configurable_properties(vm: &Vm, target: JsValue) -> bool {
    target
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Object)
        .and_then(|h| vm.heap.obj(h))
        .is_some_and(|o| !o.is_dict() && !o.frozen() && o.shape().is_plain())
}

fn check_get_invariants(vm: &Vm, target: JsValue, key: JsValue, result: JsValue) -> EcmaResult<()> {
    if has_only_configurable_properties(vm, target) {
        return Ok(());
    }
    let key_str = key_buf(vm, key);
    let Some((target_val, Some(td))) = target_own_descriptor(vm, target, key_str.as_str()) else {
        return Ok(());
    };
    if td.attrs.configurable {
        return Ok(());
    }
    match td.kind {
        PropertyKind::Data => {
            if !td.attrs.writable && !same_value(vm, result, target_val) {
                return Err(EcmaError::TypeError(
                    "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value".into(),
                ));
            }
        }
        PropertyKind::Accessor { getter, .. } => {
            if getter.is_none() && !result.is_undefined() {
                return Err(EcmaError::TypeError(
                    "'get' on proxy: property is a non-configurable accessor property without a getter on the proxy target and the proxy did not return undefined".into(),
                ));
            }
        }
    }
    Ok(())
}

fn check_set_invariants(vm: &Vm, target: JsValue, key: JsValue, value: JsValue) -> EcmaResult<()> {
    if has_only_configurable_properties(vm, target) {
        return Ok(());
    }
    let key_str = key_buf(vm, key);
    let Some((target_val, Some(td))) = target_own_descriptor(vm, target, key_str.as_str()) else {
        return Ok(());
    };
    if td.attrs.configurable {
        return Ok(());
    }
    match td.kind {
        PropertyKind::Data => {
            if !td.attrs.writable && !same_value(vm, value, target_val) {
                return Err(EcmaError::TypeError(
                    "'set' on proxy: trap returned truish for property which exists in the proxy target as a non-configurable and non-writable data property with a different value".into(),
                ));
            }
        }
        PropertyKind::Accessor { setter, .. } => {
            if setter.is_none() {
                return Err(EcmaError::TypeError(
                    "'set' on proxy: trap returned truish for property which exists in the proxy target as a non-configurable and non-writable accessor property without a setter".into(),
                ));
            }
        }
    }
    Ok(())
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
            let result = vm.call_value(trap, handler, &[target, key, receiver])?;
            check_get_invariants(vm, target, key, result)?;
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_get(vm, th, key, receiver);
        }
        reflect_get(vm, JsValue::undefined(), &[target, key, receiver])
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
        let key = to_proxy_key(vm, JsValue::from_handle(key))?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "get")? {
            let result = vm.call_value(trap, handler, &[target, key, receiver])?;
            check_get_invariants(vm, target, key, result)?;
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_get(vm, th, key, receiver);
        }
        reflect_get(vm, JsValue::undefined(), &[target, key, receiver])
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
            let result = vm.is_truthy(out);
            if result {
                check_set_invariants(vm, target, key, value)?;
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_set(vm, th, key, value, receiver);
        }
        let ok = reflect_set(vm, JsValue::undefined(), &[target, key, value, receiver])?;
        Ok(vm.is_truthy(ok))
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
        let key = to_proxy_key(vm, JsValue::from_handle(key))?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "set")? {
            let out = vm.call_value(trap, handler, &[target, key, value, receiver])?;
            let result = vm.is_truthy(out);
            if result {
                check_set_invariants(vm, target, key, value)?;
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_set(vm, th, key, value, receiver);
        }
        let ok = reflect_set(vm, JsValue::undefined(), &[target, key, value, receiver])?;
        Ok(vm.is_truthy(ok))
    })
}

/// Returns `(value, Option<PropertyDescriptor>)` for an own property on `target` if it exists.
fn target_own_descriptor(
    vm: &Vm,
    target: JsValue,
    key: &str,
) -> Option<(JsValue, Option<crate::property::PropertyDescriptor>)> {
    let h = target.as_handle()?;
    match vm.heap.cell(h)? {
        CellRef::Object(o) => {
            if let Some(dict) = o.dict() {
                return dict.get_str(&vm.shapes.atoms, key);
            }
            let slot = vm.shapes.lookup(o.shape(), key)?;
            let val = vm
                .heap
                .get_object_slot(h, slot)
                .unwrap_or_else(JsValue::undefined);
            let attrs = vm.shapes.slot_attrs(o.shape(), slot);
            let desc = if attrs == crate::shape::SlotAttrs::DEFAULT {
                None
            } else if attrs.is_accessor() {
                let pair = o.accessor(slot).unwrap_or_default();
                Some(crate::property::PropertyDescriptor::accessor(
                    pair.getter,
                    pair.setter,
                    attrs.to_attributes(),
                ))
            } else {
                Some(crate::property::PropertyDescriptor::data(
                    attrs.to_attributes(),
                ))
            };
            Some((val, desc))
        }
        CellRef::Array(a) => {
            let bag = if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            {
                Some(bag)
            } else {
                None
            };
            let frozen = bag.is_some_and(|b| vm.heap.obj(b).is_some_and(|o| o.frozen()));
            if key == "length" {
                let len = vm.array_logical_len(h);
                let val = i32::try_from(len)
                    .map(JsValue::from_int)
                    .unwrap_or_else(|_| JsValue::from_f64(len as f64));
                let writable = !frozen
                    && bag
                        .and_then(|b| vm.heap.get_property_descriptor(b, "length", &vm.shapes))
                        .is_none_or(|(_, d)| d.attrs.writable);
                return Some((
                    val,
                    Some(crate::property::PropertyDescriptor::data(
                        crate::property::PropertyAttributes::new(writable, false, false),
                    )),
                ));
            }
            if let Some(idx) = key
                .parse::<usize>()
                .ok()
                .filter(|&i| i < a.len() && i.to_string() == key)
            {
                let val = a[idx];
                if !val.is_empty() {
                    if let Some(b) = bag
                        && let Some((_, d)) = vm.heap.get_property_descriptor(b, key, &vm.shapes)
                    {
                        return Some((val, Some(d)));
                    }
                    return Some((
                        val,
                        Some(crate::property::PropertyDescriptor::data(
                            crate::property::PropertyAttributes::new(!frozen, true, !frozen),
                        )),
                    ));
                }
            }
            if let Some(b) = bag
                && let Some((val, desc)) = vm.heap.get_property_descriptor(b, key, &vm.shapes)
            {
                return Some((val, Some(desc)));
            }
            None
        }
        CellRef::RegExp(re) => {
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
                && let Some((val, desc)) = vm.heap.get_property_descriptor(bag, key, &vm.shapes)
            {
                return Some((val, Some(desc)));
            }
            if key == "lastIndex" {
                let val = Vm::number_to_value(re.last_index as f64);
                return Some((
                    val,
                    Some(crate::property::PropertyDescriptor::data(
                        crate::property::PropertyAttributes::new(true, false, false),
                    )),
                ));
            }
            None
        }
        _ => None,
    }
}

fn is_non_configurable(desc: &Option<crate::property::PropertyDescriptor>) -> bool {
    desc.is_some_and(|d| !d.attrs.configurable)
}

/// Dispatches `Proxy` `has` trap or forwards to `target`.
pub(crate) fn proxy_has(vm: &mut Vm, proxy_h: Handle, key: JsValue) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let key = to_proxy_key(vm, key)?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "has")? {
            let out = vm.call_value(trap, handler, &[target, key])?;
            let result = vm.is_truthy(out);
            if !result {
                let key_str = key_buf(vm, key);
                if let Some((_, desc_opt)) = target_own_descriptor(vm, target, key_str.as_str()) {
                    if is_non_configurable(&desc_opt) {
                        return Err(EcmaError::TypeError(
                            "'has' on proxy: trap returned falsish for property which exists in the proxy target as non-configurable".into(),
                        ));
                    }
                    if !crate::builtins::is_extensible_value(vm, target)? {
                        return Err(EcmaError::TypeError(
                            "'has' on proxy: trap returned falsish for property but the proxy target is not extensible".into(),
                        ));
                    }
                }
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_has(vm, th, key);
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
            let result = vm.is_truthy(out);
            if result {
                let key_str = vm.to_property_key(key);
                if let Some((_, desc_opt)) = target_own_descriptor(vm, target, &key_str) {
                    if is_non_configurable(&desc_opt) {
                        return Err(EcmaError::TypeError(
                            "'deleteProperty' on proxy: trap returned truish for property which is non-configurable in the proxy target".into(),
                        ));
                    }
                    if !crate::builtins::is_extensible_value(vm, target)? {
                        return Err(EcmaError::TypeError(
                            "'deleteProperty' on proxy: trap returned truish for property but the proxy target is non-extensible".into(),
                        ));
                    }
                }
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_delete_property(vm, th, key);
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
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_apply(vm, th, this_arg, args);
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
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_construct(vm, th, args, new_target);
        }
        vm.exec_new_with_target(target, args, Some(new_target))
    })
}

fn is_user_own_key(k: &str) -> bool {
    if k.starts_with('\0') {
        return false;
    }
    if let Some(rest) = k.strip_prefix("\u{0001}__sym_") {
        return rest.parse::<u64>().is_ok();
    }
    true
}

fn parse_array_index_key(s: &str) -> Option<u32> {
    if s.is_empty() || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    let idx = s.parse::<u32>().ok()?;
    (idx != u32::MAX).then_some(idx)
}

pub(crate) fn sort_own_property_keys(keys: Vec<String>) -> Vec<String> {
    let mut indices = Vec::new();
    let mut strings = Vec::new();
    let mut symbols = Vec::new();
    for k in keys {
        if k.starts_with("\u{0001}__sym_") {
            symbols.push(k);
        } else if let Some(idx) = parse_array_index_key(&k) {
            indices.push((idx, k));
        } else {
            strings.push(k);
        }
    }
    indices.sort_unstable_by_key(|(idx, _)| *idx);
    let mut out = Vec::with_capacity(indices.len() + strings.len() + symbols.len());
    out.extend(indices.into_iter().map(|(_, k)| k));
    out.extend(strings);
    out.extend(symbols);
    out
}

fn collect_obj_all_own_keys(vm: &Vm, h: Handle) -> Vec<String> {
    let Some(o) = vm.heap.obj(h) else {
        return Vec::new();
    };
    if let Some(dict) = o.dict() {
        return dict
            .entries
            .iter()
            .filter(|(k, _, _)| !k.is_private())
            .map(|(k, _, _)| vm.shapes.key_name(*k).into_owned())
            .filter(|k| is_user_own_key(k))
            .collect();
    }
    vm.shapes
        .keys(o.shape())
        .iter()
        .filter(|k| !k.is_private())
        .map(|k| vm.shapes.key_name(*k).into_owned())
        .filter(|k| is_user_own_key(k))
        .collect()
}

fn target_all_own_keys(vm: &Vm, target: JsValue) -> Vec<String> {
    let Some(h) = target.as_handle() else {
        return Vec::new();
    };
    let keys = match vm.heap.cell(h) {
        Some(CellRef::Object(_)) => collect_obj_all_own_keys(vm, h),
        Some(CellRef::Array(a)) => {
            let mut out = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for (i, v) in a.iter().enumerate() {
                if !v.is_empty() {
                    let k = i.to_string();
                    seen.insert(k.clone());
                    out.push(k);
                }
            }
            seen.insert("length".to_string());
            out.push("length".to_string());
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            {
                for k in collect_obj_all_own_keys(vm, bag) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
            out
        }
        Some(CellRef::Function(f)) => {
            let mut out = Vec::new();
            let mut seen = std::collections::HashSet::new();
            if let Some(p) = f.props() {
                for k in collect_obj_all_own_keys(vm, p) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
            for builtin_k in ["length", "name"] {
                if seen.insert(builtin_k.to_string()) {
                    out.push(builtin_k.to_string());
                }
            }
            out
        }
        Some(CellRef::NativeFn(id)) => {
            let mut out = Vec::new();
            let mut seen = std::collections::HashSet::new();
            if let Some(p) = vm.native_props.get(&id.0).copied() {
                for k in collect_obj_all_own_keys(vm, p) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
            for builtin_k in ["length", "name"] {
                if seen.insert(builtin_k.to_string()) {
                    out.push(builtin_k.to_string());
                }
            }
            out
        }
        _ => {
            let mut out = vm.own_keys(target);
            if vm.array_props_len > 0
                && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            {
                let mut seen: std::collections::HashSet<String> = out.iter().cloned().collect();
                for k in collect_obj_all_own_keys(vm, bag) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
            out
        }
    };
    sort_own_property_keys(keys)
}

/// Dispatches `Proxy` `ownKeys` trap or forwards to `target`.
pub(crate) fn proxy_own_keys(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<Vec<String>> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        let Some(trap) = get_proxy_trap(vm, handler, "ownKeys")? else {
            return if let Some(th) = target.as_handle()
                && th.kind() == HeapKind::Proxy
            {
                proxy_own_keys(vm, th)
            } else {
                Ok(target_all_own_keys(vm, target))
            };
        };
        let trap_result_array = vm.call_value(trap, handler, &[target])?;
        if !is_object_like(trap_result_array) {
            return Err(EcmaError::TypeError(
                "CreateListFromArrayLike called on non-object".into(),
            ));
        }
        let len_val = vm.get_property(trap_result_array, "length")?;
        let raw_len = vm.to_number(len_val);
        let len = if raw_len.is_finite() && raw_len > 0.0 {
            (raw_len.trunc() as usize).min(65_535)
        } else {
            0
        };
        let mut trap_result = Vec::with_capacity(len);
        let mut seen = std::collections::HashSet::with_capacity(len);
        for i in 0..len {
            let idx_key = i32::try_from(i)
                .map(JsValue::from_int)
                .unwrap_or_else(|_| JsValue::from_f64(i as f64));
            let next = vm.get_index(trap_result_array, idx_key)?;
            let is_str_or_sym = next
                .as_handle()
                .is_some_and(|h| matches!(h.kind(), HeapKind::String | HeapKind::Symbol));
            if !is_str_or_sym {
                return Err(EcmaError::TypeError(
                    "'ownKeys' on proxy: trap result must contain only strings or symbols".into(),
                ));
            }
            let key = vm.to_property_key(next).into_owned();
            if !seen.insert(key.clone()) {
                return Err(EcmaError::TypeError(
                    "'ownKeys' on proxy: trap returned duplicate keys".into(),
                ));
            }
            trap_result.push(key);
        }
        let extensible_target = crate::builtins::is_extensible_value(vm, target)?;
        let target_keys = if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            proxy_own_keys(vm, th)?
        } else {
            target_all_own_keys(vm, target)
        };
        let mut target_configurable_keys = Vec::new();
        let mut target_nonconfigurable_keys = Vec::new();
        for key in target_keys {
            let is_non_cfg = target_own_descriptor(vm, target, &key)
                .is_some_and(|(_, desc_opt)| is_non_configurable(&desc_opt));
            if is_non_cfg {
                target_nonconfigurable_keys.push(key);
            } else {
                target_configurable_keys.push(key);
            }
        }
        if extensible_target && target_nonconfigurable_keys.is_empty() {
            return Ok(trap_result);
        }
        let mut unchecked_result_keys = seen;
        for key in target_nonconfigurable_keys {
            if !unchecked_result_keys.remove(&key) {
                return Err(EcmaError::TypeError(
                    "'ownKeys' on proxy: trap result did not include non-configurable property"
                        .into(),
                ));
            }
        }
        if extensible_target {
            return Ok(trap_result);
        }
        for key in target_configurable_keys {
            if !unchecked_result_keys.remove(&key) {
                return Err(EcmaError::TypeError(
                    "'ownKeys' on proxy: trap result did not include property of non-extensible target"
                        .into(),
                ));
            }
        }
        if !unchecked_result_keys.is_empty() {
            return Err(EcmaError::TypeError(
                "'ownKeys' on proxy: trap returned extra keys for non-extensible target".into(),
            ));
        }
        Ok(trap_result)
    })
}

fn check_non_configurable_desc_compat(
    vm: &mut Vm,
    op: &str,
    desc_obj: JsValue,
    target_val: JsValue,
    td: crate::property::PropertyDescriptor,
    complete: bool,
) -> EcmaResult<()> {
    let cfg_key = vm.heap.alloc_string("configurable")?;
    if vm.has_property(desc_obj, cfg_key) {
        let cfg_val = vm.get_property(desc_obj, "configurable")?;
        if vm.is_truthy(cfg_val) {
            return Err(EcmaError::TypeError(format!(
                "'{op}' on proxy: trap reported configurable for property which is non-configurable in the proxy target"
            )));
        }
    }
    let enum_key = vm.heap.alloc_string("enumerable")?;
    let has_enum = vm.has_property(desc_obj, enum_key);
    if has_enum || complete {
        let e = if has_enum {
            let v = vm.get_property(desc_obj, "enumerable")?;
            vm.is_truthy(v)
        } else {
            false
        };
        if e != td.attrs.enumerable {
            return Err(EcmaError::TypeError(format!(
                "'{op}' on proxy: trap reported a different 'enumerable' from target when target is not configurable"
            )));
        }
    }
    let get_key = vm.heap.alloc_string("get")?;
    let set_key = vm.heap.alloc_string("set")?;
    let val_key = vm.heap.alloc_string("value")?;
    let wr_key = vm.heap.alloc_string("writable")?;
    let has_get = vm.has_property(desc_obj, get_key);
    let has_set = vm.has_property(desc_obj, set_key);
    let has_val = vm.has_property(desc_obj, val_key);
    let has_wr = vm.has_property(desc_obj, wr_key);
    let result_is_accessor = has_get || has_set;
    let result_is_data = has_val || has_wr;
    if result_is_accessor && result_is_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor. Cannot both specify accessors and a value or a writable attribute".into(),
        ));
    }
    match td.kind {
        PropertyKind::Data => {
            if result_is_accessor {
                return Err(EcmaError::TypeError(format!(
                    "'{op}' on proxy: trap reported a different descriptor type when target is not configurable"
                )));
            }
            if has_wr {
                let w_val = vm.get_property(desc_obj, "writable")?;
                let w_bool = vm.is_truthy(w_val);
                if td.attrs.writable && !w_bool {
                    return Err(EcmaError::TypeError(format!(
                        "'{op}' on proxy: trap reported non-configurable and non-writable for property which is writable in the proxy target"
                    )));
                }
                if !td.attrs.writable && w_bool {
                    return Err(EcmaError::TypeError(format!(
                        "'{op}' on proxy: trap reported non-configurable non-writable property as writable"
                    )));
                }
            }
            if !td.attrs.writable && (has_val || complete) {
                let desc_val = if has_val {
                    vm.get_property(desc_obj, "value")?
                } else {
                    JsValue::undefined()
                };
                if !same_value(vm, target_val, desc_val) {
                    return Err(EcmaError::TypeError(format!(
                        "'{op}' on proxy: trap must report the same value for the non-writable, non-configurable property"
                    )));
                }
            }
        }
        PropertyKind::Accessor { getter, setter } => {
            if (complete && !result_is_accessor) || (!complete && result_is_data) {
                return Err(EcmaError::TypeError(format!(
                    "'{op}' on proxy: trap reported a different descriptor type when target is not configurable"
                )));
            }
            if has_get || complete {
                let target_get = getter.unwrap_or_else(JsValue::undefined);
                let result_get = if has_get {
                    vm.get_property(desc_obj, "get")?
                } else {
                    JsValue::undefined()
                };
                if !same_value(vm, target_get, result_get) {
                    return Err(EcmaError::TypeError(format!(
                        "'{op}' on proxy: trap reported different getters for a currently non-configurable property"
                    )));
                }
            }
            if has_set || complete {
                let target_set = setter.unwrap_or_else(JsValue::undefined);
                let result_set = if has_set {
                    vm.get_property(desc_obj, "set")?
                } else {
                    JsValue::undefined()
                };
                if !same_value(vm, target_set, result_set) {
                    return Err(EcmaError::TypeError(format!(
                        "'{op}' on proxy: trap reported different setters for a currently non-configurable property"
                    )));
                }
            }
        }
    }
    Ok(())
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
            let out = vm.call_value(trap, handler, &[target, key])?;
            if !out.is_undefined() && !is_object_like(out) {
                return Err(EcmaError::TypeError(
                    "'getOwnPropertyDescriptor' on proxy: trap returned neither object nor undefined".into(),
                ));
            }
            let key_str = vm.to_property_key(key);
            let target_desc = target_own_descriptor(vm, target, &key_str);
            if out.is_undefined() {
                if let Some((_, desc_opt)) = target_desc {
                    if is_non_configurable(&desc_opt) {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap returned undefined for property which is non-configurable in the proxy target".into(),
                        ));
                    }
                    if !crate::builtins::is_extensible_value(vm, target)? {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap returned undefined for property which exists in the non-extensible proxy target".into(),
                        ));
                    }
                }
                return Ok(JsValue::undefined());
            }
            let extensible_target = crate::builtins::is_extensible_value(vm, target)?;
            let cfg_val = vm.get_property(out, "configurable")?;
            let result_configurable = vm.is_truthy(cfg_val);
            match target_desc {
                None => {
                    if !extensible_target {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap reported non-extensible target has property".into(),
                        ));
                    }
                    if !result_configurable {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable for property which is non-existent in the proxy target".into(),
                        ));
                    }
                }
                Some((target_val, desc_opt)) => {
                    if is_non_configurable(&desc_opt) {
                        if let Some(td) = desc_opt {
                            check_non_configurable_desc_compat(
                                vm,
                                "getOwnPropertyDescriptor",
                                out,
                                target_val,
                                td,
                                true,
                            )?;
                        }
                    } else if !result_configurable {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable for property which is configurable in the proxy target".into(),
                        ));
                    }
                }
            }
            return Ok(out);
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
        let key = to_proxy_key(vm, key)?;
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "defineProperty")? {
            let out = vm.call_value(trap, handler, &[target, key, desc])?;
            let result = vm.is_truthy(out);
            if result {
                let key_str = vm.to_property_key(key);
                let target_desc = target_own_descriptor(vm, target, &key_str);
                let extensible_target = crate::builtins::is_extensible_value(vm, target)?;
                let cfg_val = vm.get_property(desc, "configurable")?;
                let setting_config_false = !cfg_val.is_undefined() && !vm.is_truthy(cfg_val);
                match target_desc {
                    None => {
                        if !extensible_target {
                            return Err(EcmaError::TypeError(
                                "'defineProperty' on proxy: trap returned truish for adding property to the non-extensible proxy target".into(),
                            ));
                        }
                        if setting_config_false {
                            return Err(EcmaError::TypeError(
                                "'defineProperty' on proxy: trap returned truish for defining non-configurable property which is non-existent in the proxy target".into(),
                            ));
                        }
                    }
                    Some((target_val, desc_opt)) => {
                        if is_non_configurable(&desc_opt) {
                            if let Some(td) = desc_opt {
                                check_non_configurable_desc_compat(
                                    vm,
                                    "defineProperty",
                                    desc,
                                    target_val,
                                    td,
                                    false,
                                )?;
                            }
                        } else if setting_config_false {
                            return Err(EcmaError::TypeError(
                                "'defineProperty' on proxy: trap returned truish for defining non-configurable property which is configurable in the proxy target".into(),
                            ));
                        }
                    }
                }
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_define_property(vm, th, key, desc);
        }
        let res = reflect_define_property(vm, JsValue::undefined(), &[target, key, desc])?;
        Ok(vm.is_truthy(res))
    })
}

fn same_object_or_null(a: JsValue, b: JsValue) -> bool {
    (a.is_null() && b.is_null()) || (a.as_handle().is_some() && a.as_handle() == b.as_handle())
}

/// Dispatches `Proxy` `getPrototypeOf` trap or forwards to `target`.
pub(crate) fn proxy_get_prototype_of(vm: &mut Vm, proxy_h: Handle) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        if let Some(trap) = get_proxy_trap(vm, handler, "getPrototypeOf")? {
            let handler_proto = vm.call_value(trap, handler, &[target])?;
            if !handler_proto.is_null() && !is_object_like(handler_proto) {
                return Err(EcmaError::TypeError(
                    "'getPrototypeOf' on proxy: trap returned neither object nor null".into(),
                ));
            }
            if crate::builtins::is_extensible_value(vm, target)? {
                return Ok(handler_proto);
            }
            let target_proto = reflect_get_prototype_of(vm, JsValue::undefined(), &[target])?;
            if !same_object_or_null(handler_proto, target_proto) {
                return Err(EcmaError::TypeError(
                    "'getPrototypeOf' on proxy: proxy target is non-extensible but the trap did not return its actual prototype".into(),
                ));
            }
            return Ok(handler_proto);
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
            let result = vm.is_truthy(out);
            if !result {
                return Ok(false);
            }
            if crate::builtins::is_extensible_value(vm, target)? {
                return Ok(true);
            }
            let target_proto = reflect_get_prototype_of(vm, JsValue::undefined(), &[target])?;
            if !same_object_or_null(proto, target_proto) {
                return Err(EcmaError::TypeError(
                    "'setPrototypeOf' on proxy: trap returned truish for setting a new prototype on the non-extensible proxy target".into(),
                ));
            }
            return Ok(true);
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
            let result = vm.is_truthy(out);
            let target_ext = crate::builtins::is_extensible_value(vm, target)?;
            if result != target_ext {
                return Err(EcmaError::TypeError(
                    "'isExtensible' on proxy: trap result does not reflect extensibility of proxy target".into(),
                ));
            }
            return Ok(result);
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
            let result = vm.is_truthy(out);
            if result && crate::builtins::is_extensible_value(vm, target)? {
                return Err(EcmaError::TypeError(
                    "'preventExtensions' on proxy: trap returned truish but the proxy target is extensible".into(),
                ));
            }
            return Ok(result);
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
    Data {
        value: JsValue,
        writable: bool,
    },
    Accessor {
        getter: Option<JsValue>,
        setter: Option<JsValue>,
    },
    Proxy(Handle),
    NotFound,
}

/// Walks the prototype chain of `start` for `name`, whose interned key is `shape_key`.
/// `shape_key` is `None` when the name was never interned, so no shape owns it.
fn find_ordinary_property(
    vm: &Vm,
    start: Handle,
    name: &str,
    shape_key: Option<PropertyKey>,
) -> PropLookup {
    let mut cur = Some(start);
    let mut depth = 0usize;
    while let Some(h) = cur {
        if depth > MAX_PROTO_DEPTH {
            break;
        }
        depth += 1;
        match vm.heap.cell(h) {
            Some(CellRef::Proxy(_)) => return PropLookup::Proxy(h),
            Some(CellRef::Object(o)) => {
                if let Some(dict) = o.dict() {
                    if let Some((val, desc_opt)) = shape_key.and_then(|k| dict.get(k)) {
                        if let Some(desc) = desc_opt
                            && let PropertyKind::Accessor { getter, setter } = desc.kind
                        {
                            return PropLookup::Accessor { getter, setter };
                        }
                        let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                        return PropLookup::Data {
                            value: val,
                            writable,
                        };
                    }
                } else if let Some(slot) =
                    shape_key.and_then(|k| vm.shapes.lookup_key(o.shape(), k))
                {
                    let attrs = vm.shapes.slot_attrs(o.shape(), slot);
                    if attrs.is_accessor() {
                        let pair = o.accessor(slot).unwrap_or_default();
                        return PropLookup::Accessor {
                            getter: pair.getter,
                            setter: pair.setter,
                        };
                    }
                    let val = vm
                        .heap
                        .get_object_slot(h, slot)
                        .unwrap_or_else(JsValue::undefined);
                    return PropLookup::Data {
                        value: val,
                        writable: attrs.writable(),
                    };
                }
                cur = o.proto();
            }
            Some(CellRef::TypedArray(ta)) => {
                if vm.typed_array_numeric_index(h, name).is_some() {
                    return PropLookup::NotFound;
                }
                if vm.array_props_len > 0
                    && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
                    && let Some((val, desc_opt)) =
                        target_own_descriptor(vm, JsValue::from_handle(bag), name)
                {
                    if let Some(desc) = desc_opt
                        && let PropertyKind::Accessor { getter, setter } = desc.kind
                    {
                        return PropLookup::Accessor { getter, setter };
                    }
                    let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                    return PropLookup::Data {
                        value: val,
                        writable,
                    };
                }
                let ta_proto = vm
                    .typed_array_protos
                    .get(ta.kind as usize)
                    .copied()
                    .flatten()
                    .or(vm.typed_array_proto);
                cur = vm.effective_builtin_proto(h, ta_proto);
            }
            Some(CellRef::RegExp(_)) => {
                if vm.array_props_len > 0
                    && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
                    && let Some((val, desc_opt)) =
                        target_own_descriptor(vm, JsValue::from_handle(bag), name)
                {
                    if let Some(desc) = desc_opt
                        && let PropertyKind::Accessor { getter, setter } = desc.kind
                    {
                        return PropLookup::Accessor { getter, setter };
                    }
                    let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                    return PropLookup::Data {
                        value: val,
                        writable,
                    };
                }
                cur = vm.effective_builtin_proto(h, vm.regexp_proto);
            }
            Some(CellRef::Array(_)) => {
                if let Some((val, desc_opt)) =
                    target_own_descriptor(vm, JsValue::from_handle(h), name)
                {
                    if let Some(desc) = desc_opt
                        && let PropertyKind::Accessor { getter, setter } = desc.kind
                    {
                        return PropLookup::Accessor { getter, setter };
                    }
                    let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                    return PropLookup::Data {
                        value: val,
                        writable,
                    };
                }
                cur = vm.effective_builtin_proto(h, vm.array_proto);
            }
            Some(CellRef::Function(f)) => {
                let props = f.props();
                let proto_id = f.proto_id();
                let f_proto = f.proto();
                let is_async = f.is_async();
                let is_generator = f.is_generator();
                if let Some(props) = props
                    && let Some((val, desc_opt)) =
                        target_own_descriptor(vm, JsValue::from_handle(props), name)
                {
                    if let Some(desc) = desc_opt
                        && let PropertyKind::Accessor { getter, setter } = desc.kind
                    {
                        return PropLookup::Accessor { getter, setter };
                    }
                    let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                    return PropLookup::Data {
                        value: val,
                        writable,
                    };
                }
                if name == "length"
                    && !props.is_some_and(|p| {
                        vm.heap
                            .get_own_property(p, "__ecmar_del_length", &vm.shapes)
                            .is_some()
                    })
                {
                    let arity = vm
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.param_count);
                    return PropLookup::Data {
                        value: JsValue::from_int(i32::from(arity)),
                        writable: false,
                    };
                }
                let default = f_proto
                    .or(if is_async && is_generator {
                        vm.async_generator_fn_proto
                    } else if is_generator {
                        vm.generator_fn_proto
                    } else if is_async {
                        vm.async_fn_proto
                    } else {
                        None
                    })
                    .or(vm.function_proto)
                    .or(vm.object_proto);
                cur = vm.effective_builtin_proto(h, default);
            }
            Some(CellRef::NativeFn(id)) => {
                let nid = id.0;
                if let Some(bag) = vm.native_props.get(&nid).copied()
                    && let Some((val, desc_opt)) =
                        target_own_descriptor(vm, JsValue::from_handle(bag), name)
                {
                    if let Some(desc) = desc_opt
                        && let PropertyKind::Accessor { getter, setter } = desc.kind
                    {
                        return PropLookup::Accessor { getter, setter };
                    }
                    let writable = desc_opt.is_none_or(|d| d.attrs.writable);
                    return PropLookup::Data {
                        value: val,
                        writable,
                    };
                }
                cur = if vm.native_null_protos.contains(&nid) {
                    None
                } else {
                    vm.native_protos
                        .get(&nid)
                        .copied()
                        .or(vm.function_proto)
                        .or(vm.object_proto)
                };
            }
            Some(CellRef::Promise(_)) => {
                cur = vm.effective_builtin_proto(h, vm.promise_proto);
            }
            Some(CellRef::Map(_)) => {
                cur = vm.effective_builtin_proto(h, vm.map_proto);
            }
            Some(CellRef::Set(_)) => {
                cur = vm.effective_builtin_proto(h, vm.set_proto);
            }
            Some(CellRef::ArrayBuffer(_)) => {
                cur = vm.effective_builtin_proto(h, vm.array_buffer_proto);
            }
            Some(CellRef::SharedArrayBuffer(_)) => {
                cur = vm.effective_builtin_proto(h, vm.shared_array_buffer_proto);
            }
            Some(CellRef::DataView(_)) => {
                cur = vm.effective_builtin_proto(h, vm.data_view_proto);
            }
            _ => break,
        }
    }
    PropLookup::NotFound
}

fn is_in_proto_chain(vm: &Vm, start: Handle, target: Handle) -> bool {
    let mut cur = match vm.heap.cell(start) {
        Some(CellRef::Object(o)) => o.proto(),
        Some(CellRef::Array(_)) => vm.effective_builtin_proto(start, vm.array_proto),
        _ => return false,
    };
    let mut depth = 0usize;
    while let Some(h) = cur {
        if depth > MAX_PROTO_DEPTH {
            return false;
        }
        depth += 1;
        if h == target {
            return true;
        }
        cur = match vm.heap.cell(h) {
            Some(CellRef::Object(o)) => o.proto(),
            Some(CellRef::Array(_)) => vm.effective_builtin_proto(h, vm.array_proto),
            _ => return false,
        };
    }
    false
}

fn set_data_on_receiver(
    vm: &mut Vm,
    name: &str,
    prop: PropertyKey,
    key: JsValue,
    value: JsValue,
    receiver: JsValue,
) -> EcmaResult<JsValue> {
    if !is_object_like(receiver) {
        return Ok(JsValue::from_bool(false));
    }
    let Some(recv_h) = receiver.as_handle() else {
        return Ok(JsValue::from_bool(false));
    };
    if recv_h.kind() == HeapKind::Proxy {
        let existing = proxy_get_own_descriptor(vm, recv_h, key)?;
        let desc_obj = vm.heap.alloc_object(vm.object_proto)?;
        let _ = vm
            .heap
            .set_property(desc_obj, "value", value, &mut vm.shapes)?;
        if !existing.is_undefined() {
            let get_p = vm.get_property(existing, "get")?;
            let set_p = vm.get_property(existing, "set")?;
            if !get_p.is_undefined() || !set_p.is_undefined() {
                return Ok(JsValue::from_bool(false));
            }
            let writable = vm.get_property(existing, "writable")?;
            if !writable.is_undefined() && !vm.is_truthy(writable) {
                return Ok(JsValue::from_bool(false));
            }
        } else {
            let t = JsValue::from_bool(true);
            let _ = vm
                .heap
                .set_property(desc_obj, "writable", t, &mut vm.shapes)?;
            let _ = vm
                .heap
                .set_property(desc_obj, "enumerable", t, &mut vm.shapes)?;
            let _ = vm
                .heap
                .set_property(desc_obj, "configurable", t, &mut vm.shapes)?;
        }
        let ok = proxy_define_property(vm, recv_h, key, JsValue::from_handle(desc_obj))?;
        return Ok(JsValue::from_bool(ok));
    }
    if recv_h.kind() == HeapKind::Object {
        if let Some((_, desc)) = vm
            .heap
            .get_property_descriptor_key(recv_h, prop, &vm.shapes)
        {
            if matches!(desc.kind, PropertyKind::Accessor { .. }) || !desc.attrs.writable {
                return Ok(JsValue::from_bool(false));
            }
            let ok = vm
                .heap
                .define_property_key(recv_h, prop, value, desc, &mut vm.shapes)
                .is_ok();
            return Ok(JsValue::from_bool(ok));
        }
        if !crate::builtins::is_extensible_value(vm, receiver)? {
            return Ok(JsValue::from_bool(false));
        }
        let data_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        let ok = vm
            .heap
            .define_property_key(recv_h, prop, value, data_desc, &mut vm.shapes)
            .is_ok();
        return Ok(JsValue::from_bool(ok));
    }
    if recv_h.kind() == HeapKind::TypedArray
        && let Some((n, valid)) = vm.typed_array_numeric_index(recv_h, name)
    {
        if vm.is_typed_array_immutable(recv_h) || !valid {
            return Ok(JsValue::from_bool(false));
        }
        let ok = vm.typed_array_element_set(recv_h, n, value)?;
        return Ok(JsValue::from_bool(ok));
    }
    if recv_h.kind() == HeapKind::Array {
        if name == "length" {
            let ok = vm.set_index(receiver, key, value).is_ok();
            if !ok {
                return Ok(JsValue::from_bool(false));
            }
            let non_writable = vm.array_props_len > 0
                && matches!(
                    vm.array_props.get(&recv_h),
                    Some(&crate::vm::ArrayPropBag::Obj(bag))
                        if vm.heap.obj(bag).is_some_and(|o| o.frozen())
                            || vm
                                .heap
                                .get_property_descriptor(bag, "length", &vm.shapes)
                                .is_some_and(|(_, desc)| {
                                    matches!(desc.kind, PropertyKind::Data) && !desc.attrs.writable
                                })
                );
            return Ok(JsValue::from_bool(!non_writable));
        }
        if let Some(existing) = target_own_descriptor(vm, receiver, name) {
            if let Some(desc) = existing.1
                && (matches!(desc.kind, PropertyKind::Accessor { .. }) || !desc.attrs.writable)
            {
                return Ok(JsValue::from_bool(false));
            }
        } else if !crate::builtins::is_extensible_value(vm, receiver)? {
            return Ok(JsValue::from_bool(false));
        }
    }
    let ok = vm.set_index(receiver, key, value).is_ok();
    Ok(JsValue::from_bool(ok))
}

fn reflect_get(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "get")?;
    let raw_key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let key = to_proxy_key(vm, raw_key)?;
    let receiver = args.get(2).copied().unwrap_or(target);
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            return proxy_get(vm, h, key, receiver);
        }
        let name = key_buf(vm, key);
        let shape_key = vm.shapes.atoms.lookup_key(name.as_str());
        match find_ordinary_property(vm, h, name.as_str(), shape_key) {
            PropLookup::Accessor {
                getter: Some(g), ..
            } => return vm.call_value(g, receiver, &[]),
            PropLookup::Accessor { getter: None, .. } => return Ok(JsValue::undefined()),
            PropLookup::Data { value, .. } => return Ok(value),
            PropLookup::Proxy(proto_h) => return proxy_get(vm, proto_h, key, receiver),
            PropLookup::NotFound => {}
        }
    }
    vm.get_index(target, key)
}

fn reflect_set(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "set")?;
    let raw_key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let key = to_proxy_key(vm, raw_key)?;
    let value = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let receiver = args.get(3).copied().unwrap_or(target);
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let ok = proxy_set(vm, h, key, value, receiver)?;
            return Ok(JsValue::from_bool(ok));
        }
        enum SetAction {
            Return(JsValue),
            WriteSlot(Handle, u32),
            CallSetter(JsValue),
            ForwardProxy(Handle),
            Slow,
        }
        let action = {
            let name = key_buf(vm, key);
            let name_str = name.as_str();
            let shape_key = vm.shapes.atoms.lookup_key(name_str);
            if h.kind() == HeapKind::TypedArray
                && vm.typed_array_numeric_index(h, name_str).is_some()
            {
                SetAction::Slow
            } else {
                match find_ordinary_property(vm, h, name_str, shape_key) {
                    PropLookup::Accessor {
                        setter: Some(s), ..
                    } => SetAction::CallSetter(s),
                    PropLookup::Accessor { setter: None, .. } => {
                        SetAction::Return(JsValue::from_bool(false))
                    }
                    PropLookup::Proxy(proto_h) => SetAction::ForwardProxy(proto_h),
                    PropLookup::Data {
                        writable: false, ..
                    } => SetAction::Return(JsValue::from_bool(false)),
                    PropLookup::Data { writable: true, .. } | PropLookup::NotFound => {
                        match receiver.as_handle() {
                            Some(recv_h) if recv_h.kind() == HeapKind::Object => {
                                match lookup_writable_own_slot(vm, recv_h, shape_key) {
                                    Ok(Some(slot)) => SetAction::WriteSlot(recv_h, slot),
                                    Err(()) => SetAction::Return(JsValue::from_bool(false)),
                                    Ok(None) => SetAction::Slow,
                                }
                            }
                            Some(recv_h) if recv_h.kind() == HeapKind::Proxy => {
                                match vm.heap.proxy(recv_h) {
                                    Some(px)
                                        if !px.revoked
                                            && has_no_trap_fast(
                                                vm,
                                                px.handler,
                                                "getOwnPropertyDescriptor",
                                            )
                                            && has_no_trap_fast(
                                                vm,
                                                px.handler,
                                                "defineProperty",
                                            ) =>
                                    {
                                        if let Some(rt_h) = px.target.as_handle()
                                            && rt_h.kind() == HeapKind::Object
                                        {
                                            match lookup_writable_own_slot(vm, rt_h, shape_key) {
                                                Ok(Some(slot)) => SetAction::WriteSlot(rt_h, slot),
                                                Err(()) => {
                                                    SetAction::Return(JsValue::from_bool(false))
                                                }
                                                Ok(None) => SetAction::Slow,
                                            }
                                        } else {
                                            SetAction::Slow
                                        }
                                    }
                                    _ => SetAction::Slow,
                                }
                            }
                            _ => SetAction::Slow,
                        }
                    }
                }
            }
        };
        match action {
            SetAction::Return(v) => return Ok(v),
            SetAction::WriteSlot(obj_h, slot) => {
                let ok = vm.heap.set_object_slot_in_place(obj_h, slot, value);
                return Ok(JsValue::from_bool(ok));
            }
            SetAction::CallSetter(s) => {
                vm.call_value(s, receiver, &[value])?;
                return Ok(JsValue::from_bool(true));
            }
            SetAction::ForwardProxy(proto_h) => {
                let ok = proxy_set(vm, proto_h, key, value, receiver)?;
                return Ok(JsValue::from_bool(ok));
            }
            SetAction::Slow => {}
        }
        let (prop, name) = reflect_key(vm, key);
        if h.kind() == HeapKind::TypedArray
            && let Some((n, valid)) = vm.typed_array_numeric_index(h, &name)
        {
            if vm.is_typed_array_immutable(h) {
                return Ok(JsValue::from_bool(false));
            }
            if vm.strict_eq(target, receiver) {
                let ok = vm.typed_array_element_set(h, n, value)?;
                return Ok(JsValue::from_bool(ok));
            }
            if !valid {
                return Ok(JsValue::from_bool(true));
            }
            return set_data_on_receiver(vm, &name, prop, key, value, receiver);
        }
        match find_ordinary_property(vm, h, &name, Some(prop)) {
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
            PropLookup::Data { writable, .. } => {
                if !writable {
                    return Ok(JsValue::from_bool(false));
                }
                return set_data_on_receiver(vm, &name, prop, key, value, receiver);
            }
            PropLookup::NotFound => {
                if let Some(recv_h) = receiver.as_handle()
                    && recv_h.kind() == HeapKind::TypedArray
                    && let Some((n, _valid)) = vm.typed_array_numeric_index(recv_h, &name)
                    && is_in_proto_chain(vm, h, recv_h)
                {
                    let ok = vm.typed_array_element_set(recv_h, n, value)?;
                    return Ok(JsValue::from_bool(ok));
                }
                return set_data_on_receiver(vm, &name, prop, key, value, receiver);
            }
        }
    }
    let ok = vm.set_index(target, key, value).is_ok();
    Ok(JsValue::from_bool(ok))
}

fn reflect_has(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "has")?;
    let raw_key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let key = to_proxy_key(vm, raw_key)?;
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let ok = proxy_has(vm, h, key)?;
            return Ok(JsValue::from_bool(ok));
        }
        let proxy_h = {
            let name = key_buf(vm, key);
            if h.kind() == HeapKind::Object && vm.global_this.as_handle() != Some(h) {
                // One hash of the key covers the whole prototype chain.
                let shape_key = vm.shapes.atoms.lookup_key(name.as_str());
                match find_ordinary_property(vm, h, name.as_str(), shape_key) {
                    PropLookup::Data { .. } | PropLookup::Accessor { .. } => {
                        return Ok(JsValue::from_bool(true));
                    }
                    PropLookup::Proxy(proxy_h) => Some(proxy_h),
                    PropLookup::NotFound => None,
                }
            } else {
                vm.find_proto_proxy_for_has(h, name.as_str())
            }
        };
        if let Some(proxy_h) = proxy_h {
            let ok = proxy_has(vm, proxy_h, key)?;
            return Ok(JsValue::from_bool(ok));
        }
    }
    Ok(JsValue::from_bool(vm.has_property(target, key)))
}

fn create_list_from_array_like(vm: &mut Vm, arg_list: JsValue) -> EcmaResult<Vec<JsValue>> {
    if !is_object_like(arg_list) {
        return Err(EcmaError::TypeError(
            "CreateListFromArrayLike called on non-object".into(),
        ));
    }
    if let Some(a) = arg_list.as_handle().and_then(|h| vm.heap.array(h)) {
        return Ok(a.to_vec());
    }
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
    Ok(out)
}

fn reflect_delete_property(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "deleteProperty")?;
    let raw_key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let key = to_proxy_key(vm, raw_key)?;
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        let ok = proxy_delete_property(vm, h, key)?;
        return Ok(JsValue::from_bool(ok));
    }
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
    let call_args = create_list_from_array_like(vm, arg_list)?;
    vm.call_value(target, this_arg, &call_args)
}

fn is_constructor_val(vm: &Vm, val: JsValue) -> bool {
    let mut cur = val;
    for _ in 0..64 {
        let Some(h) = cur.as_handle() else {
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
                Some(crate::vm::NativeCallable::Bound { target, .. }) => cur = *target,
                _ => return false,
            },
            Some(CellRef::Proxy(px)) if !px.revoked => cur = px.target,
            _ => return false,
        }
    }
    false
}

fn reflect_construct(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_constructor_val(vm, target) {
        return Err(EcmaError::TypeError(
            "Reflect.construct target is not a constructor".into(),
        ));
    }
    let arg_list = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let call_args = create_list_from_array_like(vm, arg_list)?;
    let new_target = args.get(2).copied().filter(|v| !v.is_undefined());
    if let Some(nt) = new_target
        && !is_constructor_val(vm, nt)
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
        target_all_own_keys(vm, target)
    };
    let mut vals = Vec::with_capacity(keys.len());
    for k in keys {
        vals.push(prop_key_to_js_value(vm, &k)?);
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
    let raw_key = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let key = to_proxy_key(vm, raw_key)?;
    let desc = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if !is_object_like(desc) {
        return Err(EcmaError::TypeError(
            "Property description must be an object".into(),
        ));
    }
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        let ok = proxy_define_property(vm, h, key, desc)?;
        return Ok(JsValue::from_bool(ok));
    }
    // ECMA-262 §6.2.5.5 ToPropertyDescriptor: evaluate attributes once and
    // propagate abrupt completions before calling Object.defineProperty.
    let norm = vm.heap.alloc_object(None)?;
    let norm_val = JsValue::from_handle(norm);
    let mut has_data = false;
    let mut has_accessor = false;

    let enum_key = vm.heap.alloc_string("enumerable")?;
    if vm.has_property(desc, enum_key) {
        let v = vm.get_property(desc, "enumerable")?;
        let b = vm.is_truthy(v);
        let _ = vm
            .heap
            .set_property(norm, "enumerable", JsValue::from_bool(b), &mut vm.shapes)?;
    }
    let cfg_key = vm.heap.alloc_string("configurable")?;
    if vm.has_property(desc, cfg_key) {
        let v = vm.get_property(desc, "configurable")?;
        let b = vm.is_truthy(v);
        let _ =
            vm.heap
                .set_property(norm, "configurable", JsValue::from_bool(b), &mut vm.shapes)?;
    }
    let val_key = vm.heap.alloc_string("value")?;
    if vm.has_property(desc, val_key) {
        has_data = true;
        let v = vm.get_property(desc, "value")?;
        let _ = vm.heap.set_property(norm, "value", v, &mut vm.shapes)?;
    }
    let wr_key = vm.heap.alloc_string("writable")?;
    if vm.has_property(desc, wr_key) {
        has_data = true;
        let v = vm.get_property(desc, "writable")?;
        let b = vm.is_truthy(v);
        let _ = vm
            .heap
            .set_property(norm, "writable", JsValue::from_bool(b), &mut vm.shapes)?;
    }
    let get_key = vm.heap.alloc_string("get")?;
    if vm.has_property(desc, get_key) {
        has_accessor = true;
        let g = vm.get_property(desc, "get")?;
        if !g.is_undefined() && !is_callable(g) {
            return Err(EcmaError::TypeError("Getter must be a function".into()));
        }
        let _ = vm.heap.set_property(norm, "get", g, &mut vm.shapes)?;
    }
    let set_key = vm.heap.alloc_string("set")?;
    if vm.has_property(desc, set_key) {
        has_accessor = true;
        let s = vm.get_property(desc, "set")?;
        if !s.is_undefined() && !is_callable(s) {
            return Err(EcmaError::TypeError("Setter must be a function".into()));
        }
        let _ = vm.heap.set_property(norm, "set", s, &mut vm.shapes)?;
    }
    if has_accessor && has_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor. Cannot both specify accessors and a value or a attribute"
                .into(),
        ));
    }

    let obj = vm
        .globals
        .get("Object")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let def_fn = vm.get_prop_ic(obj, "defineProperty", u32::MAX, 0)?;
    if is_callable(def_fn) {
        let ok = vm.call_value(def_fn, obj, &[target, key, norm_val]).is_ok();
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
    if !proto.is_null() && !is_object_like(proto) {
        return Err(EcmaError::TypeError(
            "Object prototype may only be an Object or null".into(),
        ));
    }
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
