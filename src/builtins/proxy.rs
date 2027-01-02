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
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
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
    let proxy_ctor_id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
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
    vm.cur_realm.globals.insert("Proxy".into(), proxy_ctor);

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
    vm.cur_realm
        .globals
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
        private_bag: None,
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
            vm.heap.sync_proxy_cell(proxy_h);
            Ok(JsValue::undefined())
        }),
        &[JsValue::from_handle(proxy_h)],
    )?;
    vm.push_root(revoke_fn);
    vm.push_root(JsValue::from_handle(proxy_h));
    set_fn_meta(vm, revoke_fn, "", 0)?;
    let out = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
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
    let mark = vm.save_roots();
    vm.proxy_depth += 1;
    let res = f(vm);
    vm.proxy_depth = vm.proxy_depth.saturating_sub(1);
    vm.restore_roots(mark);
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

/// Looks up a trap function on a proxy's handler object using a pre-resolved [`PropertyKey`].
#[inline]
fn get_proxy_trap_key(
    vm: &mut Vm,
    handler: JsValue,
    key: PropertyKey,
    trap_name: &str,
) -> EcmaResult<Option<JsValue>> {
    let Some(h) = handler.as_handle() else {
        return Ok(None);
    };
    let handler_shape = if h.kind() == HeapKind::Object {
        vm.heap.obj(h).filter(|o| !o.is_dict()).map(|o| o.shape())
    } else {
        None
    };
    if let Some(shape) = handler_shape {
        #[cfg(feature = "jit")]
        if let PropertyKey::String(atom) = key
            && atom.0 != u32::MAX
            && !vm.heap.is_host_collection(h)
        {
            let atom_plus_one = atom.0 + 1;
            let base = crate::vm::mega_prop_set_base(shape.0, atom_plus_one);
            if let Some(set) = vm.mega_prop_cache.get(base..base + 2)
                && let Some(entry) = set
                    .iter()
                    .find(|e| e.shape_id == shape.0 && e.atom_plus_one == atom_plus_one)
            {
                let flags = entry.slot_and_flags >> crate::vm::MegaPropEntry::FLAGS_SHIFT;
                if (flags & crate::vm::MegaPropEntry::FLAG_OWN_DATA) != 0 {
                    let slot = entry.slot_and_flags & crate::vm::MegaPropEntry::SLOT_MASK;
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
            }
        }
        if let Some(slot) = vm.shapes.lookup_key(shape, key)
            && !vm.shapes.slot_attrs(shape, slot).is_accessor()
        {
            #[cfg(feature = "jit")]
            if let PropertyKey::String(atom) = key
                && atom.0 != u32::MAX
                && !vm.heap.is_host_collection(h)
                && vm.realm_of_global_this(h).is_none()
            {
                vm.record_mega_prop_own(shape, atom, slot, false);
            }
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
        if vm.shapes.lookup_key(shape, key).is_none()
            && !vm.heap.is_host_collection(h)
            && let Some(o) = vm.heap.obj(h)
            && !o.is_dict()
        {
            match o.proto() {
                None => return Ok(None),
                Some(p)
                    if Some(p) == vm.cur_realm.object_proto
                        && vm.heap.obj(p).is_some_and(|pobj| {
                            !pobj.is_dict()
                                && pobj.proto().is_none()
                                && vm.shapes.lookup_key(pobj.shape(), key).is_none()
                        }) =>
                {
                    return Ok(None);
                }
                Some(_) => {}
            }
        }
    }
    get_proxy_trap_slow(vm, handler, trap_name)
}

/// Looks up a trap function on a proxy's handler object.
#[inline]
pub(crate) fn get_proxy_trap(
    vm: &mut Vm,
    handler: JsValue,
    trap_name: &str,
) -> EcmaResult<Option<JsValue>> {
    if let Some(key) = vm.wk.trap(trap_name) {
        return get_proxy_trap_key(vm, handler, key, trap_name);
    }
    get_proxy_trap_slow(vm, handler, trap_name)
}

#[cold]
#[inline(never)]
fn get_proxy_trap_slow(
    vm: &mut Vm,
    handler: JsValue,
    trap_name: &str,
) -> EcmaResult<Option<JsValue>> {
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
        if Some(h) == vm.cur_realm.global_this.as_handle() {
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
        return vm.symbol_for_id(id, description).map(JsValue::from_handle);
    }
    vm.heap.alloc_string(key)
}

fn to_proxy_key(vm: &mut Vm, key: JsValue) -> EcmaResult<JsValue> {
    if let Some(h) = key.as_handle() {
        if h.kind() == HeapKind::Symbol {
            return Ok(key);
        }
        if h.kind() == HeapKind::String {
            let first_sym_byte = crate::vm::SYMBOL_KEY_PREFIX.as_bytes().first().copied();
            if let Some(s) = vm.heap.string_as_flat_str(h) {
                if s.as_bytes().first().copied() == first_sym_byte
                    && let Some(id_str) = s.strip_prefix(crate::vm::SYMBOL_KEY_PREFIX)
                    && let Ok(id) = id_str.parse::<u64>()
                {
                    let description = vm.symbol_description(id);
                    return vm.symbol_for_id(id, description).map(JsValue::from_handle);
                }
                return Ok(key);
            }
            if let Some(s) = vm.heap.get_string(h)
                && s.as_bytes().first().copied() == first_sym_byte
                && let Some(id_str) = s.strip_prefix(crate::vm::SYMBOL_KEY_PREFIX)
                && let Ok(id) = id_str.parse::<u64>()
            {
                let description = vm.symbol_description(id);
                return vm.symbol_for_id(id, description).map(JsValue::from_handle);
            }
            return Ok(key);
        }
    }
    let prim = vm.to_primitive_hint(key, "string")?;
    if let Some(h) = prim.as_handle()
        && h.kind() == HeapKind::Symbol
    {
        return Ok(prim);
    }
    let s = vm.to_js_string(prim)?;
    prop_key_to_js_value(vm, &s)
}

fn same_value(vm: &Vm, a: JsValue, b: JsValue) -> bool {
    vm.same_value(a, b)
}

/// Returns `true` for an unfrozen shape-mode ordinary object whose shape contains no
/// non-configurable property. By ES §10.5.8/§10.5.9, `get`/`set` invariants only apply
/// when the own target descriptor exists and has `[[Configurable]]: false`.
/// `Object.freeze` sets a header flag and leaves the shape unchanged.
#[inline]
fn has_only_configurable_properties(vm: &Vm, target: JsValue) -> bool {
    target
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Object && !vm.heap.is_host_collection(*h))
        .and_then(|h| vm.heap.obj(h))
        .is_some_and(|o| {
            !o.is_dict() && !o.frozen() && !o.has_host_data() && !o.shape().has_non_configurable()
        })
}

pub(crate) fn check_get_invariants(
    vm: &mut Vm,
    target: JsValue,
    key: JsValue,
    result: JsValue,
) -> EcmaResult<()> {
    if has_only_configurable_properties(vm, target) {
        return Ok(());
    }
    if let Some(th) = target.as_handle()
        && th.kind() == HeapKind::Object
        && !vm.heap.is_host_collection(th)
        && let Some(o) = vm.heap.obj(th)
        && !o.is_dict()
        && !o.frozen()
        && !o.has_host_data()
        && let Some(kh) = key.as_handle()
        && kh.kind() == HeapKind::String
    {
        let pk = if let Some(atom) = vm.heap.string_cached_atom(kh) {
            Some(PropertyKey::String(atom))
        } else if let Some(s) = vm.heap.string_as_flat_str(kh) {
            match vm.shapes.atoms.lookup_key(s) {
                Some(pk) => Some(pk),
                // A flat string with no interned atom cannot be an own shape key.
                None => return Ok(()),
            }
        } else {
            None
        };
        if let Some(pk) = pk {
            match vm.shapes.lookup_key(o.shape(), pk) {
                None => return Ok(()),
                Some(slot) => {
                    let attrs = vm.shapes.slot_attrs(o.shape(), slot);
                    if attrs.configurable() || (!attrs.is_accessor() && attrs.writable()) {
                        return Ok(());
                    }
                    if !attrs.is_accessor() {
                        let target_val = vm
                            .heap
                            .get_object_slot(th, slot)
                            .unwrap_or_else(JsValue::undefined);
                        return if same_value(vm, result, target_val) {
                            Ok(())
                        } else {
                            Err(EcmaError::TypeError(
                                "'get' on proxy: property is a read-only and non-configurable data property on the proxy target but the proxy did not return its actual value".into(),
                            ))
                        };
                    }
                }
            }
        }
    }
    let key_str = vm.copy_primitive_property_key_small(key);
    let Some((target_val, Some(td))) = target_own_descriptor(vm, target, key_str.as_str())? else {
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

fn check_set_invariants(
    vm: &mut Vm,
    target: JsValue,
    key: JsValue,
    value: JsValue,
) -> EcmaResult<()> {
    if has_only_configurable_properties(vm, target) {
        return Ok(());
    }
    let key_str = vm.copy_primitive_property_key_small(key);
    let Some((target_val, Some(td))) = target_own_descriptor(vm, target, key_str.as_str())? else {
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
        vm.push_root(receiver);
        let key = to_proxy_key(vm, key)?;
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        let get_key = vm.wk.get;
        if let Some(trap) = get_proxy_trap_key(vm, handler, get_key, "get")? {
            vm.push_root(trap);
            let args = [target, key, receiver];
            let result = vm.call_compiled_direct(trap, handler, &args)?;
            if !has_only_configurable_properties(vm, target) {
                vm.push_root(result);
                check_get_invariants(vm, target, key, result)?;
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_get(vm, th, key, receiver);
        }
        reflect_get_already_keyed(vm, target, key, receiver)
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
        let key = if key.kind() == HeapKind::Symbol
            || (key.kind() == HeapKind::String
                && (vm.heap.string_cached_atom(key).is_some()
                    || vm.heap.string_as_flat_str(key).is_some_and(|s| {
                        s.as_bytes().first().copied()
                            != crate::vm::SYMBOL_KEY_PREFIX.as_bytes().first().copied()
                    })))
        {
            JsValue::from_handle(key)
        } else {
            to_proxy_key(vm, JsValue::from_handle(key))?
        };
        vm.push_root(key);
        vm.push_root(receiver);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        let get_key = vm.wk.get;
        if let Some(trap) = get_proxy_trap_key(vm, handler, get_key, "get")? {
            vm.push_root(trap);
            let args = [target, key, receiver];
            let result = vm.call_compiled_direct(trap, handler, &args)?;
            if !has_only_configurable_properties(vm, target) {
                vm.push_root(result);
                check_get_invariants(vm, target, key, result)?;
            }
            return Ok(result);
        }
        if let Some(th) = target.as_handle()
            && th.kind() == HeapKind::Proxy
        {
            return proxy_get(vm, th, key, receiver);
        }
        reflect_get_already_keyed(vm, target, key, receiver)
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
        vm.push_root(value);
        vm.push_root(receiver);
        let key = to_proxy_key(vm, key)?;
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "set")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, key, value, receiver])?;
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
        vm.push_root(value);
        vm.push_root(receiver);
        let key = to_proxy_key(vm, JsValue::from_handle(key))?;
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "set")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, key, value, receiver])?;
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

fn desc_object_to_property_descriptor(
    vm: &mut Vm,
    desc_obj: JsValue,
) -> EcmaResult<Option<(JsValue, Option<crate::property::PropertyDescriptor>)>> {
    if desc_obj.is_undefined() {
        return Ok(None);
    }
    let mark = vm.save_roots();
    let res = (|| {
        vm.push_root(desc_obj);
        let cfg_val = vm.get_property(desc_obj, "configurable")?;
        let configurable = vm.is_truthy(cfg_val);
        let enum_val = vm.get_property(desc_obj, "enumerable")?;
        let enumerable = vm.is_truthy(enum_val);
        let get_key = vm.heap.alloc_string("get")?;
        let set_key = vm.heap.alloc_string("set")?;
        let has_get = vm.has_property(desc_obj, get_key);
        let has_set = vm.has_property(desc_obj, set_key);
        if has_get || has_set {
            let getter = if has_get {
                let g = vm.get_property(desc_obj, "get")?;
                if g.is_undefined() { None } else { Some(g) }
            } else {
                None
            };
            if let Some(g) = getter {
                vm.push_root(g);
            }
            let setter = if has_set {
                let s = vm.get_property(desc_obj, "set")?;
                if s.is_undefined() { None } else { Some(s) }
            } else {
                None
            };
            let attrs = crate::property::PropertyAttributes::new(false, enumerable, configurable);
            return Ok(Some((
                JsValue::undefined(),
                Some(crate::property::PropertyDescriptor::accessor(
                    getter, setter, attrs,
                )),
            )));
        }
        let val = vm.get_property(desc_obj, "value")?;
        vm.push_root(val);
        let wr_val = vm.get_property(desc_obj, "writable")?;
        let writable = vm.is_truthy(wr_val);
        let attrs = crate::property::PropertyAttributes::new(writable, enumerable, configurable);
        Ok(Some((
            val,
            Some(crate::property::PropertyDescriptor::data(attrs)),
        )))
    })();
    vm.restore_roots(mark);
    res
}

/// Returns `(value, Option<PropertyDescriptor>)` for an own property on `target` if it exists.
fn target_own_descriptor(
    vm: &mut Vm,
    target: JsValue,
    key: &str,
) -> EcmaResult<Option<(JsValue, Option<crate::property::PropertyDescriptor>)>> {
    let Some(h) = target.as_handle() else {
        return Ok(None);
    };
    if h.kind() == HeapKind::Proxy {
        let key_val = prop_key_to_js_value(vm, key)?;
        let desc_obj = proxy_get_own_descriptor(vm, h, key_val)?;
        return desc_object_to_property_descriptor(vm, desc_obj);
    }
    Ok(
        crate::builtins::object_math::get_own_descriptor_for(vm, h, key, 0)?
            .map(|(v, d)| (v, Some(d))),
    )
}

fn is_non_configurable(desc: &Option<crate::property::PropertyDescriptor>) -> bool {
    desc.is_some_and(|d| !d.attrs.configurable)
}

/// Dispatches `Proxy` `has` trap or forwards to `target`.
pub(crate) fn proxy_has(vm: &mut Vm, proxy_h: Handle, key: JsValue) -> EcmaResult<bool> {
    with_proxy_guard(vm, |vm| {
        let key = to_proxy_key(vm, key)?;
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "has")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, key])?;
            let result = vm.is_truthy(out);
            if !result {
                let key_str = vm.copy_primitive_property_key_small(key);
                if let Some((_, desc_opt)) = target_own_descriptor(vm, target, key_str.as_str())? {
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
        if let Some(th) = target.as_handle() {
            if th.kind() == HeapKind::Proxy {
                return proxy_has(vm, th, key);
            }
            let proto_proxy = {
                let key_str = key_buf(vm, key);
                vm.find_proto_proxy_for_has(th, key_str.as_str())
            };
            if let Some(proxy_h) = proto_proxy {
                return proxy_has(vm, proxy_h, key);
            }
        }
        vm.has_property_checked(target, key)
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
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "deleteProperty")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, key])?;
            let result = vm.is_truthy(out);
            if result {
                let key_str = vm.to_property_key(key).into_owned();
                if let Some((_, desc_opt)) = target_own_descriptor(vm, target, &key_str)? {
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
        vm.push_root(this_arg);
        for &a in args {
            vm.push_root(a);
        }
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "apply")? {
            vm.push_root(trap);
            let arr = vm.heap.alloc_array(args.to_vec())?;
            vm.push_root(JsValue::from_handle(arr));
            return vm.call_compiled_direct(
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
        vm.push_root(new_target);
        for &a in args {
            vm.push_root(a);
        }
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "construct")? {
            vm.push_root(trap);
            let arr = vm.heap.alloc_array(args.to_vec())?;
            vm.push_root(JsValue::from_handle(arr));
            let out = vm.call_compiled_direct(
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
            .iter()
            .filter(|(k, _, _)| !k.is_private())
            .map(|(k, _, _)| vm.shapes.key_name(k).into_owned())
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

fn target_all_own_keys(vm: &mut Vm, target: JsValue) -> EcmaResult<Vec<String>> {
    if let Some(h) = target.as_handle()
        && vm.heap.is_host_collection(h)
        && let Some(mut out) = vm.host_collection_own_keys_checked(h)?
    {
        let mut seen: std::collections::HashSet<String> = out.iter().cloned().collect();
        for k in collect_obj_all_own_keys(vm, h) {
            if Vm::is_symbol_key(&k) && seen.insert(k.clone()) {
                out.push(k);
            }
        }
        return Ok(out);
    }
    Ok(target_all_own_keys_ordinary(vm, target))
}

fn target_all_own_keys_ordinary(vm: &Vm, target: JsValue) -> Vec<String> {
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
            let props = f.props();
            let has_proto = f.prototype().is_some()
                || (f.has_lazy_proto() && !(f.is_async() && !f.is_generator()));
            if let Some(p) = props {
                for k in collect_obj_all_own_keys(vm, p) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
            for (builtin_k, del_marker) in [
                ("length", "__ecmar_del_length"),
                ("name", "__ecmar_del_name"),
            ] {
                let deleted = props.is_some_and(|p| {
                    vm.heap
                        .get_own_property(p, del_marker, &vm.shapes)
                        .is_some()
                });
                if !deleted && seen.insert(builtin_k.to_string()) {
                    out.push(builtin_k.to_string());
                }
            }
            if has_proto && seen.insert("prototype".to_string()) {
                out.push("prototype".to_string());
            }
            out
        }
        Some(CellRef::NativeFn(id)) => {
            let mut out = Vec::new();
            let mut seen = std::collections::HashSet::new();
            let props = vm.native_props.get(&id.0).copied();
            if let Some(p) = props {
                for k in collect_obj_all_own_keys(vm, p) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
            for (builtin_k, del_marker) in [
                ("length", "__ecmar_del_length"),
                ("name", "__ecmar_del_name"),
            ] {
                let deleted = props.is_some_and(|p| {
                    vm.heap
                        .get_own_property(p, del_marker, &vm.shapes)
                        .is_some()
                });
                if !deleted && seen.insert(builtin_k.to_string()) {
                    out.push(builtin_k.to_string());
                }
            }
            if matches!(
                vm.natives.get(id.0 as usize),
                Some(
                    crate::vm::NativeCallable::HostCtor { .. }
                        | crate::vm::NativeCallable::BuiltinCtor { .. }
                )
            ) && seen.insert("prototype".to_string())
            {
                out.push("prototype".to_string());
            }
            out
        }
        Some(CellRef::RegExp(_)) => {
            let mut out = vec!["lastIndex".to_string()];
            let mut seen = std::collections::HashSet::new();
            seen.insert("lastIndex".to_string());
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
        vm.push_root(target);
        vm.push_root(handler);
        let Some(trap) = get_proxy_trap(vm, handler, "ownKeys")? else {
            return if let Some(th) = target.as_handle()
                && th.kind() == HeapKind::Proxy
            {
                proxy_own_keys(vm, th)
            } else {
                target_all_own_keys(vm, target)
            };
        };
        vm.push_root(trap);
        let trap_result_array = vm.call_compiled_direct(trap, handler, &[target])?;
        vm.push_root(trap_result_array);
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
            let iter_mark = vm.save_roots();
            let idx_key = i32::try_from(i)
                .map(JsValue::from_int)
                .unwrap_or_else(|_| JsValue::from_f64(i as f64));
            let next = vm.get_index(trap_result_array, idx_key)?;
            vm.push_root(next);
            let is_str_or_sym = next
                .as_handle()
                .is_some_and(|h| matches!(h.kind(), HeapKind::String | HeapKind::Symbol));
            if !is_str_or_sym {
                vm.restore_roots(iter_mark);
                return Err(EcmaError::TypeError(
                    "'ownKeys' on proxy: trap result must contain only strings or symbols".into(),
                ));
            }
            let key = vm.to_property_key(next).into_owned();
            vm.restore_roots(iter_mark);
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
            target_all_own_keys(vm, target)?
        };
        let mut target_configurable_keys = Vec::new();
        let mut target_nonconfigurable_keys = Vec::new();
        for key in target_keys {
            let is_non_cfg = target_own_descriptor(vm, target, &key)?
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
    vm.push_root(desc_obj);
    vm.push_root(target_val);
    if let PropertyKind::Accessor { getter, setter } = td.kind {
        if let Some(g) = getter {
            vm.push_root(g);
        }
        if let Some(s) = setter {
            vm.push_root(s);
        }
    }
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
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>".into(),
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

/// Converts a descriptor object via `ToPropertyDescriptor` (§6.2.6.5) and
/// `CompletePropertyDescriptor` (§6.2.6.6).
fn to_completed_property_descriptor(
    vm: &mut Vm,
    desc_obj: JsValue,
) -> EcmaResult<(JsValue, crate::property::PropertyDescriptor)> {
    let enum_key = vm.heap.alloc_string("enumerable")?;
    let enumerable = if vm.has_property(desc_obj, enum_key) {
        let v = vm.get_property(desc_obj, "enumerable")?;
        vm.is_truthy(v)
    } else {
        false
    };
    let cfg_key = vm.heap.alloc_string("configurable")?;
    let configurable = if vm.has_property(desc_obj, cfg_key) {
        let v = vm.get_property(desc_obj, "configurable")?;
        vm.is_truthy(v)
    } else {
        false
    };
    let val_key = vm.heap.alloc_string("value")?;
    let has_value = vm.has_property(desc_obj, val_key);
    let value = if has_value {
        let v = vm.get_property(desc_obj, "value")?;
        vm.push_root(v);
        Some(v)
    } else {
        None
    };
    let wr_key = vm.heap.alloc_string("writable")?;
    let has_writable = vm.has_property(desc_obj, wr_key);
    let writable = if has_writable {
        let v = vm.get_property(desc_obj, "writable")?;
        vm.is_truthy(v)
    } else {
        false
    };
    let get_key = vm.heap.alloc_string("get")?;
    let has_get = vm.has_property(desc_obj, get_key);
    let getter = if has_get {
        let g = vm.get_property(desc_obj, "get")?;
        if !g.is_undefined() && !is_callable(g) {
            return Err(EcmaError::TypeError("Getter must be a function".into()));
        }
        if g.is_undefined() {
            None
        } else {
            vm.push_root(g);
            Some(g)
        }
    } else {
        None
    };
    let set_key = vm.heap.alloc_string("set")?;
    let has_set = vm.has_property(desc_obj, set_key);
    let setter = if has_set {
        let s = vm.get_property(desc_obj, "set")?;
        if !s.is_undefined() && !is_callable(s) {
            return Err(EcmaError::TypeError("Setter must be a function".into()));
        }
        if s.is_undefined() {
            None
        } else {
            vm.push_root(s);
            Some(s)
        }
    } else {
        None
    };
    let is_accessor = has_get || has_set;
    let is_data = has_value || has_writable;
    if is_accessor && is_data {
        return Err(EcmaError::TypeError(
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>".into(),
        ));
    }
    if is_accessor {
        let attrs = crate::property::PropertyAttributes::new(false, enumerable, configurable);
        Ok((
            JsValue::undefined(),
            crate::property::PropertyDescriptor::accessor(getter, setter, attrs),
        ))
    } else {
        let attrs = crate::property::PropertyAttributes::new(writable, enumerable, configurable);
        Ok((
            value.unwrap_or_else(JsValue::undefined),
            crate::property::PropertyDescriptor::data(attrs),
        ))
    }
}

/// Dispatches `Proxy` `getOwnPropertyDescriptor` trap or forwards to `target`.
pub(crate) fn proxy_get_own_descriptor(
    vm: &mut Vm,
    proxy_h: Handle,
    key: JsValue,
) -> EcmaResult<JsValue> {
    with_proxy_guard(vm, |vm| {
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "getOwnPropertyDescriptor")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, key])?;
            vm.push_root(out);
            if !out.is_undefined() && !is_object_like(out) {
                return Err(EcmaError::TypeError(
                    "'getOwnPropertyDescriptor' on proxy: trap returned neither object nor undefined".into(),
                ));
            }
            let key_str = vm.to_property_key(key).into_owned();
            let target_desc = target_own_descriptor(vm, target, &key_str)?;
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
            if let Some((target_val, ref desc_opt)) = target_desc {
                vm.push_root(target_val);
                if let Some(td) = desc_opt
                    && let PropertyKind::Accessor { getter, setter } = td.kind
                {
                    if let Some(g) = getter {
                        vm.push_root(g);
                    }
                    if let Some(s) = setter {
                        vm.push_root(s);
                    }
                }
            }
            let extensible_target = crate::builtins::is_extensible_value(vm, target)?;
            let (result_val, result_desc) = to_completed_property_descriptor(vm, out)?;
            vm.push_root(result_val);
            if let PropertyKind::Accessor { getter, setter } = result_desc.kind {
                if let Some(g) = getter {
                    vm.push_root(g);
                }
                if let Some(s) = setter {
                    vm.push_root(s);
                }
            }
            match target_desc {
                None => {
                    if !extensible_target {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap reported non-extensible target has property".into(),
                        ));
                    }
                    if !result_desc.attrs.configurable {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable for property which is non-existent in the proxy target".into(),
                        ));
                    }
                }
                Some((target_val, desc_opt)) => {
                    if let Some(td) = desc_opt {
                        if !td.attrs.configurable {
                            if result_desc.attrs.configurable {
                                return Err(EcmaError::TypeError(
                                    "'getOwnPropertyDescriptor' on proxy: trap reported configurable for property which is non-configurable in the proxy target".into(),
                                ));
                            }
                            if result_desc.attrs.enumerable != td.attrs.enumerable {
                                return Err(EcmaError::TypeError(
                                    "'getOwnPropertyDescriptor' on proxy: trap reported a different 'enumerable' from target when target is not configurable".into(),
                                ));
                            }
                            match (td.kind, result_desc.kind) {
                                (PropertyKind::Data, PropertyKind::Data) => {
                                    if td.attrs.writable && !result_desc.attrs.writable {
                                        return Err(EcmaError::TypeError(
                                            "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable and non-writable for property which is writable in the proxy target".into(),
                                        ));
                                    }
                                    if !td.attrs.writable && result_desc.attrs.writable {
                                        return Err(EcmaError::TypeError(
                                            "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable non-writable property as writable".into(),
                                        ));
                                    }
                                    if !td.attrs.writable && !same_value(vm, target_val, result_val)
                                    {
                                        return Err(EcmaError::TypeError(
                                            "'getOwnPropertyDescriptor' on proxy: trap must report the same value for the non-writable, non-configurable property".into(),
                                        ));
                                    }
                                }
                                (
                                    PropertyKind::Accessor {
                                        getter: tg,
                                        setter: ts,
                                    },
                                    PropertyKind::Accessor {
                                        getter: rg,
                                        setter: rs,
                                    },
                                ) => {
                                    if !same_value(
                                        vm,
                                        tg.unwrap_or_else(JsValue::undefined),
                                        rg.unwrap_or_else(JsValue::undefined),
                                    ) {
                                        return Err(EcmaError::TypeError(
                                            "'getOwnPropertyDescriptor' on proxy: trap reported different getters for a currently non-configurable property".into(),
                                        ));
                                    }
                                    if !same_value(
                                        vm,
                                        ts.unwrap_or_else(JsValue::undefined),
                                        rs.unwrap_or_else(JsValue::undefined),
                                    ) {
                                        return Err(EcmaError::TypeError(
                                            "'getOwnPropertyDescriptor' on proxy: trap reported different setters for a currently non-configurable property".into(),
                                        ));
                                    }
                                }
                                _ => {
                                    return Err(EcmaError::TypeError(
                                        "'getOwnPropertyDescriptor' on proxy: trap reported a different descriptor type when target is not configurable".into(),
                                    ));
                                }
                            }
                        } else if !result_desc.attrs.configurable {
                            return Err(EcmaError::TypeError(
                                "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable for property which is configurable in the proxy target".into(),
                            ));
                        }
                    } else if !result_desc.attrs.configurable {
                        return Err(EcmaError::TypeError(
                            "'getOwnPropertyDescriptor' on proxy: trap reported non-configurable for property which is configurable in the proxy target".into(),
                        ));
                    }
                }
            }
            return crate::builtins::object_math::build_property_descriptor(
                vm,
                result_val,
                result_desc,
            );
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
        let iter_mark = vm.save_roots();
        let key_val = vm.heap.alloc_string(key.clone())?;
        vm.push_root(key_val);
        let desc = proxy_get_own_descriptor(vm, proxy_h, key_val)?;
        vm.push_root(desc);
        let is_enum = if is_object_like(desc) {
            let enumerable = vm.get_property(desc, "enumerable")?;
            vm.is_truthy(enumerable)
        } else {
            false
        };
        vm.restore_roots(iter_mark);
        if is_enum {
            out.push(key);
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
        vm.push_root(desc);
        let key = to_proxy_key(vm, key)?;
        vm.push_root(key);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "defineProperty")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, key, desc])?;
            let result = vm.is_truthy(out);
            if result {
                let key_str = vm.to_property_key(key).into_owned();
                let target_desc = target_own_descriptor(vm, target, &key_str)?;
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
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "getPrototypeOf")? {
            vm.push_root(trap);
            let handler_proto = vm.call_compiled_direct(trap, handler, &[target])?;
            vm.push_root(handler_proto);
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
        vm.push_root(proto);
        let (target, handler) = proxy_parts(vm, proxy_h)?;
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "setPrototypeOf")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target, proto])?;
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
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "isExtensible")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target])?;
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
        vm.push_root(target);
        vm.push_root(handler);
        if let Some(trap) = get_proxy_trap(vm, handler, "preventExtensions")? {
            vm.push_root(trap);
            let out = vm.call_compiled_direct(trap, handler, &[target])?;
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
    vm: &mut Vm,
    start: Handle,
    name: &str,
    shape_key: Option<PropertyKey>,
) -> EcmaResult<PropLookup> {
    Ok(
        match vm.find_proto_chain_property(start, name, shape_key, MAX_PROTO_DEPTH)? {
            (1, value, writable, _, _, _) => PropLookup::Data { value, writable },
            (2, _, _, getter, setter, _) => PropLookup::Accessor { getter, setter },
            (3, _, _, _, _, Some(ph)) => PropLookup::Proxy(ph),
            _ => PropLookup::NotFound,
        },
    )
}

fn is_in_proto_chain(vm: &Vm, start: Handle, target: Handle) -> bool {
    let mut cur = vm.direct_proto_of_handle(start);
    let mut depth = 0usize;
    while let Some(h) = cur {
        if depth > MAX_PROTO_DEPTH {
            return false;
        }
        depth += 1;
        if h == target {
            return true;
        }
        cur = vm.direct_proto_of_handle(h);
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
        vm.push_root(key);
        vm.push_root(value);
        let existing = proxy_get_own_descriptor(vm, recv_h, key)?;
        vm.push_root(existing);
        let desc_obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
        vm.push_root(JsValue::from_handle(desc_obj));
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
            if ok
                && vm.heap.obj(recv_h).is_some_and(|o| o.has_host_data())
                && let Some(idx) = vm.mapped_arg_index_from_prop_key(prop)
            {
                let _ = vm.write_mapped_arg(recv_h, idx, value);
            }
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
        if let Some(existing) = target_own_descriptor(vm, receiver, name)? {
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
    let receiver = args.get(2).copied().unwrap_or(target);
    reflect_get_value(vm, target, raw_key, receiver)
}

#[inline]
fn reflect_get_already_keyed(
    vm: &mut Vm,
    target: JsValue,
    key: JsValue,
    receiver: JsValue,
) -> EcmaResult<JsValue> {
    if let Some(th) = target.as_handle()
        && th.kind() == HeapKind::Object
        && !vm.heap.is_host_collection(th)
        && let Some(o) = vm.heap.obj(th)
        && !o.is_dict()
        && !o.has_host_data()
        && let Some(kh) = key.as_handle()
        && kh.kind() == HeapKind::String
        && let Some(atom) = vm.heap.string_cached_atom(kh)
        && let Some(slot) = vm.shapes.lookup_key(o.shape(), PropertyKey::String(atom))
        && !vm.shapes.slot_attrs(o.shape(), slot).is_accessor()
    {
        return Ok(vm
            .heap
            .get_object_slot(th, slot)
            .unwrap_or_else(JsValue::undefined));
    }
    reflect_get_value(vm, target, key, receiver)
}

pub(crate) fn reflect_get_value(
    vm: &mut Vm,
    target: JsValue,
    raw_key: JsValue,
    receiver: JsValue,
) -> EcmaResult<JsValue> {
    let target = require_object_arg(&[target], "get")?;
    let key = to_proxy_key(vm, raw_key)?;
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            return proxy_get(vm, h, key, receiver);
        }
        let name = vm.copy_primitive_property_key_small(key);
        let shape_key = vm.shapes.atoms.lookup_key(name.as_str());
        match find_ordinary_property(vm, h, name.as_str(), shape_key)? {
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
    let value = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let receiver = args.get(3).copied().unwrap_or(target);
    reflect_set_value(vm, target, raw_key, value, receiver)
}

pub(crate) fn reflect_set_value(
    vm: &mut Vm,
    target: JsValue,
    raw_key: JsValue,
    value: JsValue,
    receiver: JsValue,
) -> EcmaResult<JsValue> {
    let target = require_object_arg(&[target], "set")?;
    let key = to_proxy_key(vm, raw_key)?;
    if let Some(h) = target.as_handle() {
        if h.kind() == HeapKind::Proxy {
            let ok = proxy_set(vm, h, key, value, receiver)?;
            return Ok(JsValue::from_bool(ok));
        }
        if vm.heap.is_host_collection(h) {
            let name_buf = vm.copy_primitive_property_key_small(key);
            if let Some(ok) =
                vm.host_collection_set_prop_checked(h, name_buf.as_str(), value, false)?
            {
                return Ok(JsValue::from_bool(ok));
            }
        }
        enum SetAction {
            Return(JsValue),
            WriteSlot(Handle, u32, Option<PropertyKey>),
            CallSetter(JsValue),
            ForwardProxy(Handle),
            Slow,
        }
        let action = {
            let name = vm.copy_primitive_property_key_small(key);
            let name_str = name.as_str();
            let shape_key = vm.shapes.atoms.lookup_key(name_str);
            if h.kind() == HeapKind::TypedArray
                && vm.typed_array_numeric_index(h, name_str).is_some()
            {
                SetAction::Slow
            } else {
                match find_ordinary_property(vm, h, name_str, shape_key)? {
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
                                    Ok(Some(slot)) => SetAction::WriteSlot(recv_h, slot, shape_key),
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
                                                Ok(Some(slot)) => {
                                                    SetAction::WriteSlot(rt_h, slot, shape_key)
                                                }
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
            SetAction::WriteSlot(obj_h, slot, shape_key) => {
                let ok = vm.heap.set_object_slot_in_place(obj_h, slot, value);
                if ok
                    && let Some(pk) = shape_key
                    && vm.heap.obj(obj_h).is_some_and(|o| o.has_host_data())
                    && let Some(idx) = vm.mapped_arg_index_from_prop_key(pk)
                {
                    let _ = vm.write_mapped_arg(obj_h, idx, value);
                }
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
        match find_ordinary_property(vm, h, &name, Some(prop))? {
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
    Ok(JsValue::from_bool(vm.has_property_checked(target, key)?))
}

fn create_list_from_array_like(vm: &mut Vm, arg_list: JsValue) -> EcmaResult<crate::vm::RootedVec> {
    if !is_object_like(arg_list) {
        return Err(EcmaError::TypeError(
            "CreateListFromArrayLike called on non-object".into(),
        ));
    }
    if let Some(a) = arg_list.as_handle().and_then(|h| vm.heap.array(h)) {
        let slice = a.to_vec();
        let mut out = vm.rooted_vec_with_capacity(slice.len());
        out.extend_from_slice(vm, &slice);
        return Ok(out);
    }
    vm.push_root(arg_list);
    let len_val = vm.get_property(arg_list, "length")?;
    let raw_len = vm.to_number(len_val);
    let len = if raw_len.is_finite() && raw_len > 0.0 {
        (raw_len.trunc() as usize).min(65_535)
    } else {
        0
    };
    let mut out = vm.rooted_vec_with_capacity(len);
    for i in 0..len {
        if i & 0x3FF == 0 {
            vm.check_stop_signal()?;
        }
        let key = i32::try_from(i)
            .map(JsValue::from_int)
            .unwrap_or_else(|_| JsValue::from_f64(i as f64));
        let v = vm.get_index(arg_list, key)?;
        out.push(vm, v);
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
    vm.call_value_rooted(target, this_arg, call_args)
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
    let args_vec = call_args.as_slice(vm).to_vec();
    vm.exec_new_with_target(target, &args_vec, new_target)
}

fn reflect_own_keys(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let target = require_object_arg(args, "ownKeys")?;
    if let Some(h) = target.as_handle()
        && let Some(gt_realm) = vm.realm_of_global_this(h)
    {
        vm.ensure_all_lazy_globals(gt_realm)?;
    }
    let keys = if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        proxy_own_keys(vm, h)?
    } else {
        target_all_own_keys(vm, target)?
    };
    let mut vals = vm.rooted_vec_with_capacity(keys.len());
    for k in keys {
        let v = prop_key_to_js_value(vm, &k)?;
        vals.push(vm, v);
    }
    let raw_vals = vals.take(vm);
    let arr = vm.heap.alloc_array(raw_vals)?;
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
        .cur_realm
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
    vm.push_root(target);
    vm.push_root(key);
    vm.push_root(desc);
    let norm = vm.heap.alloc_object(None)?;
    let norm_val = JsValue::from_handle(norm);
    vm.push_root(norm_val);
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
            "Invalid property descriptor. Cannot both specify accessors and a value or writable attribute, #<Object>"
                .into(),
        ));
    }

    let obj = vm
        .cur_realm
        .globals
        .get("Object")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    vm.push_root(obj);
    let def_fn = vm.get_prop_ic(obj, "defineProperty", u32::MAX, 0)?;
    vm.push_root(def_fn);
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
        .cur_realm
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
        .cur_realm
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
