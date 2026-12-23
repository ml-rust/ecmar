//! `Promise`, `Map`, and `Set` constructors and prototype methods.

use crate::builtins::iterator::{make_iterator_handle, next_iterator_value};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{CollectionKeyRef, HeapObject, IteratorSource, JsSet};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

fn is_object_value(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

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

fn set_to_string_tag(vm: &mut Vm, proto: Handle, tag: &str) -> EcmaResult<()> {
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
            .define_property(proto, &key, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

fn err_to_js_value(vm: &mut Vm, err: &EcmaError) -> EcmaResult<JsValue> {
    if let Some(exc) = vm.pending_exception.take() {
        return Ok(exc);
    }
    match err {
        EcmaError::TypeError(msg) => {
            crate::builtins::alloc_error_object(vm, "TypeError", msg, None)
        }
        EcmaError::RangeError(msg) => {
            crate::builtins::alloc_error_object(vm, "RangeError", msg, None)
        }
        EcmaError::ReferenceError(msg) => {
            crate::builtins::alloc_error_object(vm, "ReferenceError", msg, None)
        }
        EcmaError::SyntaxError(msg) => {
            crate::builtins::alloc_error_object(vm, "SyntaxError", msg, None)
        }
        other => vm.heap.alloc_string(other.to_string()),
    }
}

struct PromiseCapability {
    promise: JsValue,
    resolve: JsValue,
    reject: JsValue,
}

fn new_promise_capability(vm: &mut Vm, ctor: JsValue) -> EcmaResult<PromiseCapability> {
    if !is_object_value(ctor) {
        return Err(EcmaError::TypeError(
            "Promise constructor must be an object".into(),
        ));
    }
    let cap_box = vm.heap.alloc_object(None)?;
    let cap_box_val = JsValue::from_handle(cap_box);
    let _ = vm
        .heap
        .set_property(cap_box, "resolve", JsValue::undefined(), &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(cap_box, "reject", JsValue::undefined(), &mut vm.shapes)?;
    let executor = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            let cur_res = vm
                .heap
                .get_own_property(cap_box, "resolve", &vm.shapes)
                .unwrap_or_else(JsValue::undefined);
            let cur_rej = vm
                .heap
                .get_own_property(cap_box, "reject", &vm.shapes)
                .unwrap_or_else(JsValue::undefined);
            if !cur_res.is_undefined() || !cur_rej.is_undefined() {
                return Err(EcmaError::TypeError(
                    "Promise executor already called".into(),
                ));
            }
            let r = args.first().copied().unwrap_or_else(JsValue::undefined);
            let j = args.get(1).copied().unwrap_or_else(JsValue::undefined);
            let _ = vm
                .heap
                .set_property(cap_box, "resolve", r, &mut vm.shapes)?;
            let _ = vm.heap.set_property(cap_box, "reject", j, &mut vm.shapes)?;
            Ok(JsValue::undefined())
        }),
        &[cap_box_val],
    )?;
    set_fn_meta(vm, executor, "", 2)?;
    let root_mark = vm.save_roots();
    vm.push_root(cap_box_val);
    vm.push_root(executor);
    let promise_res = vm.exec_new_with_target(ctor, &[executor], None);
    vm.restore_roots(root_mark);
    let promise = promise_res?;
    let resolve = vm
        .heap
        .get_own_property(cap_box, "resolve", &vm.shapes)
        .unwrap_or_else(JsValue::undefined);
    let reject = vm
        .heap
        .get_own_property(cap_box, "reject", &vm.shapes)
        .unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(resolve) || !Vm::is_callable_value(reject) {
        return Err(EcmaError::TypeError(
            "Promise resolve or reject function is not callable".into(),
        ));
    }
    Ok(PromiseCapability {
        promise,
        resolve,
        reject,
    })
}

fn reject_abrupt(vm: &mut Vm, cap: &PromiseCapability, err: &EcmaError) -> EcmaResult<JsValue> {
    let reason = err_to_js_value(vm, err)?;
    let root_mark = vm.save_roots();
    vm.push_root(cap.promise);
    vm.push_root(cap.reject);
    vm.push_root(reason);
    let _ = vm.call_value(cap.reject, JsValue::undefined(), &[reason])?;
    vm.restore_roots(root_mark);
    Ok(cap.promise)
}

fn get_promise_resolve(vm: &mut Vm, ctor: JsValue) -> EcmaResult<JsValue> {
    let resolve = vm.get_property(ctor, "resolve")?;
    if !Vm::is_callable_value(resolve) {
        return Err(EcmaError::TypeError(
            "Promise resolve is not a function".into(),
        ));
    }
    Ok(resolve)
}

fn iterator_close_silent(vm: &mut Vm, iter_h: Handle) {
    let raw_iter = match vm.heap.get(iter_h) {
        Some(HeapObject::Iterator(it)) => match it.source {
            IteratorSource::Wrapped(val) => Some(val),
            _ => None,
        },
        _ => None,
    };
    let Some(iter_val) = raw_iter else {
        return;
    };
    let root_mark = vm.save_roots();
    vm.push_root(iter_val);
    let saved_exc = vm.pending_exception.take();
    if let Ok(ret_fn) = vm.get_property(iter_val, "return")
        && !ret_fn.is_nullish()
        && Vm::is_callable_value(ret_fn)
    {
        let _ = vm.call_value(ret_fn, iter_val, &[]);
    }
    vm.pending_exception = saved_exc;
    vm.restore_roots(root_mark);
}

pub(crate) fn install_promise(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum_writable = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let proto_methods: [(&str, crate::vm::BuiltinFn, i32); 3] = [
        ("then", promise_then, 2),
        ("catch", promise_catch, 1),
        ("finally", promise_finally, 1),
    ];
    for (name, f, len) in proto_methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum_writable, &mut vm.shapes)?;
    }
    set_to_string_tag(vm, proto, "Promise")?;

    let id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: promise_ctor,
        prototype: proto,
    });
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let ctor_val = JsValue::from_handle(ctor_handle);
    set_fn_meta(vm, ctor_val, "Promise", 1)?;

    let statics: [(&str, crate::vm::BuiltinFn, i32); 10] = [
        ("resolve", promise_resolve, 1),
        ("reject", promise_reject, 1),
        ("all", promise_all, 1),
        ("allKeyed", promise_all_keyed, 1),
        ("race", promise_race, 1),
        ("allSettled", promise_all_settled, 1),
        ("allSettledKeyed", promise_all_settled_keyed, 1),
        ("any", promise_any, 1),
        ("withResolvers", promise_with_resolvers, 0),
        ("try", promise_try, 1),
    ];
    for (name, f, len) in statics {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        vm.set_native_prop(id.0, name, val)?;
    }
    let bag = vm.resolve_prop_target(ctor_handle)?;
    let proto_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, false),
    );
    let _ = vm.heap.define_property(
        bag,
        "prototype",
        JsValue::from_handle(proto),
        proto_desc,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        proto,
        "constructor",
        ctor_val,
        non_enum_writable,
        &mut vm.shapes,
    )?;
    install_species_getter(vm, ctor_handle)?;
    vm.globals.insert("Promise".into(), ctor_val);
    Ok(())
}

fn install_species_getter(vm: &mut Vm, ctor_h: Handle) -> EcmaResult<()> {
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
        && species_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let species_key = vm.to_property_key(species_sym).into_owned();
        let species_getter = vm.alloc_builtin(collection_get_species)?;
        set_fn_meta(vm, species_getter, "get [Symbol.species]", 0)?;
        let attrs = crate::property::PropertyAttributes::new(false, false, true);
        vm.define_accessor(ctor_h, &species_key, Some(species_getter), None, attrs)?;
    }
    Ok(())
}

fn collection_get_species(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

#[inline]
fn is_builtin_fn(vm: &Vm, val: JsValue, expected: crate::vm::BuiltinFn) -> bool {
    let Some(h) = val.as_handle().filter(|h| h.kind() == HeapKind::NativeFn) else {
        return false;
    };
    let Some(HeapObject::NativeFn(id)) = vm.heap.get(h) else {
        return false;
    };
    matches!(
        vm.natives.get(id.0 as usize),
        Some(crate::vm::NativeCallable::Builtin(f, _)) if std::ptr::fn_addr_eq(*f, expected)
    )
}

#[inline]
fn is_builtin_promise_ctor(vm: &Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle().filter(|h| h.kind() == HeapKind::NativeFn) else {
        return false;
    };
    let Some(HeapObject::NativeFn(id)) = vm.heap.get(h) else {
        return false;
    };
    matches!(
        vm.natives.get(id.0 as usize),
        Some(crate::vm::NativeCallable::BuiltinCtor { ctor, .. })
            if std::ptr::fn_addr_eq(*ctor, promise_ctor as crate::vm::BuiltinFn)
    )
}

/// Formats a well-known `Symbol.<name>` property key into `buf` without heap allocation.
fn well_known_symbol_key_in_buf<'a>(
    vm: &Vm,
    name: &str,
    buf: &'a mut [u8; 32],
) -> Option<&'a str> {
    let sym_ctor_h = vm.globals.get("Symbol").copied()?.as_handle()?;
    let crate::vm::ArrayPropBag::Obj(sym_bag) = vm.array_props.get(&sym_ctor_h)?;
    let (sym_val, desc) = vm.heap.get_property_descriptor(*sym_bag, name, &vm.shapes)?;
    if !matches!(desc.kind, crate::property::PropertyKind::Data) {
        return None;
    }
    let sym_h = sym_val.as_handle()?;
    let sym_id = match vm.heap.get(sym_h) {
        Some(HeapObject::Symbol(s)) => s.id,
        _ => return None,
    };
    let prefix = crate::vm::SYMBOL_KEY_PREFIX.as_bytes();
    let mut digits = [0u8; 20];
    let mut n = sym_id;
    let mut dpos = digits.len();
    loop {
        dpos = dpos.saturating_sub(1);
        if let Some(slot) = digits.get_mut(dpos) {
            *slot = b'0' + (n % 10) as u8;
        }
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let digit_slice = digits.get(dpos..)?;
    let total = prefix.len().checked_add(digit_slice.len())?;
    if total > buf.len() {
        return None;
    }
    buf.get_mut(..prefix.len())?.copy_from_slice(prefix);
    buf.get_mut(prefix.len()..total)?
        .copy_from_slice(digit_slice);
    std::str::from_utf8(buf.get(..total)?).ok()
}

/// Returns `(ctor_is_default, then_is_default)` for `Promise.prototype`.
#[inline]
fn promise_proto_defaults(vm: &Vm, default_ctor: JsValue) -> (bool, bool) {
    let Some(pp) = vm.promise_proto else {
        return (false, false);
    };
    let ctor_ok = vm
        .heap
        .get_property_descriptor(pp, "constructor", &vm.shapes)
        .is_some_and(|(v, d)| {
            matches!(d.kind, crate::property::PropertyKind::Data)
                && v.to_bits() == default_ctor.to_bits()
        });
    let then_ok = vm
        .heap
        .get_property_descriptor(pp, "then", &vm.shapes)
        .is_some_and(|(v, d)| {
            matches!(d.kind, crate::property::PropertyKind::Data)
                && is_builtin_fn(vm, v, promise_then as crate::vm::BuiltinFn)
        });
    (ctor_ok, then_ok)
}

/// Returns `true` if `ctor` is the intrinsic `Promise` constructor with its default
/// `[Symbol.species]` getter intact.
fn promise_ctor_species_is_default(vm: &Vm, ctor: JsValue) -> bool {
    if !is_builtin_promise_ctor(vm, ctor) {
        return false;
    }
    let Some(ctor_h) = ctor.as_handle() else {
        return false;
    };
    let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&ctor_h) else {
        return false;
    };
    let mut key_buf = [0u8; 32];
    let Some(species_key) = well_known_symbol_key_in_buf(vm, "species", &mut key_buf) else {
        return false;
    };
    matches!(
        vm.heap.get_property_descriptor(*bag, species_key, &vm.shapes),
        Some((_, desc))
            if matches!(
                desc.kind,
                crate::property::PropertyKind::Accessor {
                    getter: Some(g),
                    setter: None,
                } if is_builtin_fn(vm, g, collection_get_species as crate::vm::BuiltinFn)
            )
    )
}

/// Returns `true` if `arr_h` has no own property bag and `Array.prototype[Symbol.iterator]`
/// is still the unmodified intrinsic `Array.prototype.values` function.
fn array_iter_is_default(vm: &Vm, arr_h: Handle) -> bool {
    if vm.array_props.contains_key(&arr_h) {
        return false;
    }
    let Some(ap) = vm.array_proto else {
        return false;
    };
    let mut key_buf = [0u8; 32];
    let Some(iter_key) = well_known_symbol_key_in_buf(vm, "iterator", &mut key_buf) else {
        return false;
    };
    let Some((iter_val, iter_desc)) = vm.heap.get_property_descriptor(ap, iter_key, &vm.shapes)
    else {
        return false;
    };
    if !matches!(iter_desc.kind, crate::property::PropertyKind::Data) {
        return false;
    }
    let Some((values_val, values_desc)) =
        vm.heap.get_property_descriptor(ap, "values", &vm.shapes)
    else {
        return false;
    };
    if !matches!(values_desc.kind, crate::property::PropertyKind::Data) {
        return false;
    }
    let is_native_builtin = iter_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
        .and_then(|h| match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => vm.natives.get(id.0 as usize),
            _ => None,
        })
        .is_some_and(|c| matches!(c, crate::vm::NativeCallable::Builtin(_, _)));
    is_native_builtin && iter_val.to_bits() == values_val.to_bits()
}

#[inline]
fn make_iter_result(vm: &mut Vm, value: JsValue, done: bool) -> EcmaResult<JsValue> {
    let shape = vm.iter_result_shape()?;
    let rm = vm.save_roots();
    vm.push_root(value);
    let res = vm.heap.alloc_object_with_inline(
        vm.object_proto,
        shape,
        &[value, JsValue::from_bool(done)],
    );
    vm.restore_roots(rm);
    Ok(JsValue::from_handle(res?))
}

fn promise_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let executor = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(executor) {
        return Err(EcmaError::TypeError(
            "Promise resolver is not a function".into(),
        ));
    }
    let promise = vm.heap.alloc_promise()?;
    let promise_val = JsValue::from_handle(promise);
    let already_resolved = std::rc::Rc::new(std::cell::Cell::new(false));
    let ar_res = std::rc::Rc::clone(&already_resolved);
    let res_promise = promise;
    let resolve_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            if ar_res.replace(true) {
                return Ok(JsValue::undefined());
            }
            let val = args.first().copied().unwrap_or_else(JsValue::undefined);
            if let Some(inner) = val.as_handle()
                && !matches!(
                    inner.kind(),
                    HeapKind::String
                        | HeapKind::Symbol
                        | HeapKind::BigInt
                        | HeapKind::Object
                        | HeapKind::Function
                        | HeapKind::Proxy
                        | HeapKind::Promise
                )
            {
                let is_pending = matches!(
                    vm.heap.get(res_promise),
                    Some(HeapObject::Promise(p))
                        if matches!(p.state, crate::heap::PromiseState::Pending)
                );
                if is_pending {
                    let root_mark = vm.save_roots();
                    vm.push_root(promise_val);
                    vm.push_root(val);
                    let then_res = vm.get_property(val, "then");
                    vm.restore_roots(root_mark);
                    match then_res {
                        Ok(then_val) if Vm::is_callable_value(then_val) => {
                            vm.microtasks
                                .push_back(crate::vm::Microtask::ResolveThenable {
                                    promise: res_promise,
                                    thenable: val,
                                    then_fn: then_val,
                                });
                            return Ok(JsValue::undefined());
                        }
                        Ok(_) => {}
                        Err(err) => {
                            let reason = err_to_js_value(vm, &err)?;
                            vm.reject_promise(res_promise, reason);
                            return Ok(JsValue::undefined());
                        }
                    }
                }
            }
            vm.fulfill_promise(res_promise, val);
            Ok(JsValue::undefined())
        }),
        &[promise_val],
    )?;
    set_fn_meta(vm, resolve_fn, "", 1)?;
    let ar_rej = std::rc::Rc::clone(&already_resolved);
    let rej_promise = promise;
    let reject_fn = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, args| {
            if ar_rej.replace(true) {
                return Ok(JsValue::undefined());
            }
            let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
            vm.reject_promise(rej_promise, reason);
            Ok(JsValue::undefined())
        }),
        &[promise_val],
    )?;
    set_fn_meta(vm, reject_fn, "", 1)?;
    let root_mark = vm.save_roots();
    vm.push_root(promise_val);
    vm.push_root(resolve_fn);
    vm.push_root(reject_fn);
    let call_res = vm.call_value(executor, JsValue::undefined(), &[resolve_fn, reject_fn]);
    vm.restore_roots(root_mark);
    if let Err(err) = call_res
        && !already_resolved.replace(true)
    {
        let reason = err_to_js_value(vm, &err)?;
        vm.reject_promise(promise, reason);
    }
    Ok(promise_val)
}

fn promise_resolve(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "Promise.resolve called on non-object".into(),
        ));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(val_h) = val.as_handle()
        && val_h.kind() == HeapKind::Promise
    {
        if is_builtin_promise_ctor(vm, this)
            && !vm.array_props.contains_key(&val_h)
            && promise_proto_defaults(vm, this).0
        {
            return Ok(val);
        }
        let root_mark = vm.save_roots();
        vm.push_root(this);
        vm.push_root(val);
        let x_ctor = vm.get_property(val, "constructor");
        vm.restore_roots(root_mark);
        if x_ctor?.to_bits() == this.to_bits() {
            return Ok(val);
        }
    }
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(val);
    let res = vm.call_value(cap.resolve, JsValue::undefined(), &[val]);
    vm.restore_roots(root_mark);
    res?;
    Ok(cap.promise)
}

fn promise_reject(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "Promise.reject called on non-object".into(),
        ));
    }
    let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(cap.promise);
    vm.push_root(cap.reject);
    vm.push_root(reason);
    let res = vm.call_value(cap.reject, JsValue::undefined(), &[reason]);
    vm.restore_roots(root_mark);
    res?;
    Ok(cap.promise)
}

fn promise_try(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "Promise.try called on non-object".into(),
        ));
    }
    let cap = new_promise_capability(vm, this)?;
    let callback = args.first().copied().unwrap_or_else(JsValue::undefined);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let call_res = vm.call_value(callback, JsValue::undefined(), call_args);
    match call_res {
        Ok(val) => {
            vm.push_root(val);
            if val
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Promise)
            {
                match vm.get_property(val, "constructor") {
                    Ok(c) if c.to_bits() == this.to_bits() => {
                        vm.restore_roots(root_mark);
                        return Ok(val);
                    }
                    Err(err) => {
                        let reason = err_to_js_value(vm, &err)?;
                        vm.push_root(reason);
                        let res = vm.call_value(cap.reject, JsValue::undefined(), &[reason]);
                        vm.restore_roots(root_mark);
                        res?;
                        return Ok(cap.promise);
                    }
                    _ => {}
                }
            }
            let res = vm.call_value(cap.resolve, JsValue::undefined(), &[val]);
            vm.restore_roots(root_mark);
            res?;
        }
        Err(err) => {
            let reason = err_to_js_value(vm, &err)?;
            vm.push_root(reason);
            let res = vm.call_value(cap.reject, JsValue::undefined(), &[reason]);
            vm.restore_roots(root_mark);
            res?;
        }
    }
    Ok(cap.promise)
}

fn promise_then(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    };
    if h.kind() != HeapKind::Promise {
        return Err(EcmaError::TypeError("Expected Promise receiver".into()));
    }
    let on_fulfilled = args.first().copied().filter(|v| Vm::is_callable_value(*v));
    let on_rejected = args.get(1).copied().filter(|v| Vm::is_callable_value(*v));
    let default_ctor = vm
        .globals
        .get("Promise")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    if !vm.array_props.contains_key(&h)
        && promise_proto_defaults(vm, default_ctor).0
        && promise_ctor_species_is_default(vm, default_ctor)
    {
        return vm.promise_then(h, on_fulfilled, on_rejected);
    }
    let ctor = promise_species_constructor(vm, this)?;
    if ctor.to_bits() == default_ctor.to_bits() {
        return vm.promise_then(h, on_fulfilled, on_rejected);
    }
    let cap = new_promise_capability(vm, ctor)?;
    let cap_promise = cap.promise;
    let cap_resolve = cap.resolve;
    let cap_reject = cap.reject;
    let rm = vm.save_roots();
    vm.push_root(cap_promise);
    vm.push_root(cap_resolve);
    vm.push_root(cap_reject);
    if let Some(f) = on_fulfilled {
        vm.push_root(f);
    }
    if let Some(f) = on_rejected {
        vm.push_root(f);
    }
    let fulfill_roots: Vec<JsValue> = match on_fulfilled {
        Some(f) => vec![cap_resolve, cap_reject, f],
        None => vec![cap_resolve],
    };
    let fulfill_wrapper = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            if let Some(handler) = on_fulfilled {
                let inner_rm = vm.save_roots();
                vm.push_root(val);
                let res = vm.call_value(handler, JsValue::undefined(), &[val]);
                match res {
                    Ok(v) => {
                        vm.push_root(v);
                        let call = vm.call_value(cap_resolve, JsValue::undefined(), &[v]);
                        vm.restore_roots(inner_rm);
                        call
                    }
                    Err(err) => {
                        let reason = err_to_js_value(vm, &err)?;
                        vm.push_root(reason);
                        let call = vm.call_value(cap_reject, JsValue::undefined(), &[reason]);
                        vm.restore_roots(inner_rm);
                        call
                    }
                }
            } else {
                vm.call_value(cap_resolve, JsValue::undefined(), &[val])
            }
        }),
        &fulfill_roots,
    );
    let fulfill_wrapper = match fulfill_wrapper {
        Ok(w) => w,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    vm.push_root(fulfill_wrapper);
    let reject_roots: Vec<JsValue> = match on_rejected {
        Some(f) => vec![cap_resolve, cap_reject, f],
        None => vec![cap_reject],
    };
    let reject_wrapper = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            if let Some(handler) = on_rejected {
                let inner_rm = vm.save_roots();
                vm.push_root(reason);
                let res = vm.call_value(handler, JsValue::undefined(), &[reason]);
                match res {
                    Ok(v) => {
                        vm.push_root(v);
                        let call = vm.call_value(cap_resolve, JsValue::undefined(), &[v]);
                        vm.restore_roots(inner_rm);
                        call
                    }
                    Err(err) => {
                        let next_reason = err_to_js_value(vm, &err)?;
                        vm.push_root(next_reason);
                        let call = vm.call_value(cap_reject, JsValue::undefined(), &[next_reason]);
                        vm.restore_roots(inner_rm);
                        call
                    }
                }
            } else {
                vm.call_value(cap_reject, JsValue::undefined(), &[reason])
            }
        }),
        &reject_roots,
    );
    let reject_wrapper = match reject_wrapper {
        Ok(w) => w,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    vm.push_root(reject_wrapper);
    let _ = vm.promise_then(h, Some(fulfill_wrapper), Some(reject_wrapper));
    vm.restore_roots(rm);
    Ok(cap_promise)
}

fn promise_catch(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Promise.prototype.catch called on null or undefined".into(),
        ));
    }
    let on_rejected = args.first().copied().unwrap_or_else(JsValue::undefined);
    let then_fn = vm.get_property(this, "then")?;
    vm.call_value(then_fn, this, &[JsValue::undefined(), on_rejected])
}

fn promise_species_constructor(vm: &mut Vm, obj: JsValue) -> EcmaResult<JsValue> {
    let default_ctor = vm
        .globals
        .get("Promise")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let ctor = vm.get_property(obj, "constructor")?;
    if ctor.is_undefined() {
        return Ok(default_ctor);
    }
    if !is_object_value(ctor) {
        return Err(EcmaError::TypeError(
            "Promise constructor property is not an object".into(),
        ));
    }
    let species_sym = vm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|s| vm.get_property(s, "species").ok());
    let Some(sym) =
        species_sym.filter(|s| s.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol))
    else {
        return Ok(ctor);
    };
    let key = vm.to_property_key(sym).into_owned();
    let species = vm.get_property(ctor, &key)?;
    if species.is_nullish() {
        return Ok(default_ctor);
    }
    if !Vm::is_callable_value(species) {
        return Err(EcmaError::TypeError(
            "Promise Symbol.species is not a constructor".into(),
        ));
    }
    Ok(species)
}

fn promise_finally(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_object_value(this) {
        return Err(EcmaError::TypeError(
            "Promise.prototype.finally called on non-object".into(),
        ));
    }
    let on_finally = args.first().copied().unwrap_or_else(JsValue::undefined);
    let ctor = promise_species_constructor(vm, this)?;
    let (then_arg, catch_arg) = if !Vm::is_callable_value(on_finally) {
        (on_finally, on_finally)
    } else {
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                let rm = vm.save_roots();
                vm.push_root(val);
                let result = vm.call_value(on_finally, JsValue::undefined(), &[]);
                let result = match result {
                    Ok(r) => r,
                    Err(e) => {
                        vm.restore_roots(rm);
                        return Err(e);
                    }
                };
                let p = match promise_resolve(vm, ctor, &[result]) {
                    Ok(p) => p,
                    Err(e) => {
                        vm.restore_roots(rm);
                        return Err(e);
                    }
                };
                vm.push_root(p);
                let return_val =
                    vm.alloc_host_method_rooted(Box::new(move |_vm, _this, _| Ok(val)), &[val])?;
                set_fn_meta(vm, return_val, "", 0)?;
                let res = vm
                    .get_property(p, "then")
                    .and_then(|then_fn| vm.call_value(then_fn, p, &[return_val]));
                vm.restore_roots(rm);
                res
            }),
            &[on_finally, ctor],
        )?;
        set_fn_meta(vm, on_fulfill, "", 1)?;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                let rm = vm.save_roots();
                vm.push_root(reason);
                let result = vm.call_value(on_finally, JsValue::undefined(), &[]);
                let result = match result {
                    Ok(r) => r,
                    Err(e) => {
                        vm.restore_roots(rm);
                        return Err(e);
                    }
                };
                let p = match promise_resolve(vm, ctor, &[result]) {
                    Ok(p) => p,
                    Err(e) => {
                        vm.restore_roots(rm);
                        return Err(e);
                    }
                };
                vm.push_root(p);
                let thrower = vm.alloc_host_method_rooted(
                    Box::new(move |vm, _this, _| {
                        vm.pending_exception = Some(reason);
                        Err(EcmaError::Thrown(String::new()))
                    }),
                    &[reason],
                )?;
                set_fn_meta(vm, thrower, "", 0)?;
                let res = vm
                    .get_property(p, "then")
                    .and_then(|then_fn| vm.call_value(then_fn, p, &[thrower]));
                vm.restore_roots(rm);
                res
            }),
            &[on_finally, ctor],
        )?;
        set_fn_meta(vm, on_reject, "", 1)?;
        (on_fulfill, on_reject)
    };
    let then_fn = vm.get_property(this, "then")?;
    vm.call_value(then_fn, this, &[then_arg, catch_arg])
}

fn promise_with_resolvers(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let out = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm
        .heap
        .set_property(out, "promise", cap.promise, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(out, "resolve", cap.resolve, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(out, "reject", cap.reject, &mut vm.shapes)?;
    Ok(JsValue::from_handle(out))
}

fn reject_promise_all_cap(
    vm: &mut Vm,
    cap_promise: JsValue,
    cap_default_h: Option<Handle>,
    cap_custom: &Option<PromiseCapability>,
    err: &EcmaError,
) -> EcmaResult<JsValue> {
    if let Some(cap) = cap_custom {
        reject_abrupt(vm, cap, err)
    } else {
        let rm = vm.save_roots();
        vm.push_root(cap_promise);
        let reason = err_to_js_value(vm, err);
        vm.restore_roots(rm);
        let reason = reason?;
        if let Some(p_h) = cap_default_h {
            vm.reject_promise(p_h, reason);
        }
        Ok(cap_promise)
    }
}

fn promise_all(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_default_ctor = is_builtin_promise_ctor(vm, this);
    let (cap_promise, cap_default_h, cap_custom) = if is_default_ctor {
        let h = vm.heap.alloc_promise()?;
        (JsValue::from_handle(h), Some(h), None)
    } else {
        let cap = new_promise_capability(vm, this)?;
        (cap.promise, None, Some(cap))
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap_promise);
    if let Some(cap) = &cap_custom {
        vm.push_root(cap.resolve);
        vm.push_root(cap.reject);
    }
    let resolve_fn = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_promise_all_cap(vm, cap_promise, cap_default_h, &cap_custom, &err);
        }
    };
    vm.push_root(resolve_fn);
    let is_default_resolve =
        is_default_ctor && is_builtin_fn(vm, resolve_fn, promise_resolve as crate::vm::BuiltinFn);
    let (proto_ctor_default, proto_then_default) = if is_default_resolve {
        promise_proto_defaults(vm, this)
    } else {
        (false, false)
    };
    let fast_native_promise = is_default_resolve
        && proto_ctor_default
        && proto_then_default
        && promise_ctor_species_is_default(vm, this);
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let direct_arr = if is_default_ctor
        && let Some(arr_h) = iter_arg.as_handle()
        && arr_h.kind() == HeapKind::Array
        && array_iter_is_default(vm, arr_h)
    {
        Some(arr_h)
    } else {
        None
    };
    let iter_h = if direct_arr.is_some() {
        None
    } else {
        match make_iterator_handle(vm, iter_arg) {
            Ok(h) => Some(h),
            Err(err) => {
                vm.restore_roots(root_mark);
                return reject_promise_all_cap(vm, cap_promise, cap_default_h, &cap_custom, &err);
            }
        }
    };
    if let Some(arr_h) = direct_arr {
        vm.push_root(JsValue::from_handle(arr_h));
    }
    if let Some(ih) = iter_h {
        vm.push_root(JsValue::from_handle(ih));
    }
    let initial_len = direct_arr
        .and_then(|arr_h| match vm.heap.get(arr_h) {
            Some(HeapObject::Array(a)) => Some(a.len()),
            _ => None,
        })
        .unwrap_or(0);
    let results_h = match vm.heap.alloc_array(if direct_arr.is_some() {
        vec![JsValue::undefined(); initial_len]
    } else {
        Vec::new()
    }) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    };
    let results_val = JsValue::from_handle(results_h);
    vm.push_root(results_val);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(1usize));
    let mut index = 0usize;
    let mut lazy_reject: Option<JsValue> = None;
    let mut lazy_reject_has_meta = false;
    let loop_err: Option<EcmaError> = loop {
        let next_value = if let Some(arr_h) = direct_arr {
            match vm.heap.get(arr_h) {
                Some(HeapObject::Array(a)) => match a.get(index).copied() {
                    Some(v) => v,
                    None => break None,
                },
                _ => break None,
            }
        } else if let Some(ih) = iter_h {
            match next_iterator_value(vm, ih) {
                Ok(Some(v)) => v,
                Ok(None) => break None,
                Err(err) => break Some(err),
            }
        } else {
            break None;
        };
        if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
            && index >= elems.len()
        {
            elems.push(JsValue::undefined());
        }
        let fast_p = if fast_native_promise
            && let Some(p_h) = next_value.as_handle()
            && p_h.kind() == HeapKind::Promise
            && !vm.array_props.contains_key(&p_h)
        {
            Some(p_h)
        } else {
            None
        };
        let next_promise = if fast_p.is_some() {
            next_value
        } else {
            match vm.call_value(resolve_fn, this, &[next_value]) {
                Ok(p) => p,
                Err(err) => {
                    if let Some(ih) = iter_h {
                        iterator_close_silent(vm, ih);
                    }
                    break Some(err);
                }
            }
        };
        let reject_fn = if let Some(cap) = &cap_custom {
            cap.reject
        } else {
            let rf = match lazy_reject {
                Some(f) => f,
                None => {
                    let Some(p_h) = cap_default_h else {
                        break Some(EcmaError::TypeError("Invalid promise capability".into()));
                    };
                    // Root next_promise across lazy_reject allocation (at most once per call).
                    vm.push_root(next_promise);
                    let f = match vm.alloc_host_method_rooted(
                        Box::new(move |vm, _this, rargs| {
                            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                            vm.reject_promise(p_h, reason);
                            Ok(JsValue::undefined())
                        }),
                        &[cap_promise],
                    ) {
                        Ok(f) => f,
                        Err(err) => break Some(err),
                    };
                    vm.push_root(f);
                    lazy_reject = Some(f);
                    f
                }
            };
            if fast_p.is_none() && !lazy_reject_has_meta {
                if let Err(err) = set_fn_meta(vm, rf, "", 1) {
                    break Some(err);
                }
                lazy_reject_has_meta = true;
            }
            rf
        };
        let inner_rm = vm.save_roots();
        vm.push_root(next_promise);
        let rem_rc = std::rc::Rc::clone(&remaining);
        let already_called = std::cell::Cell::new(false);
        let idx = index;
        let on_fulfill = if let Some(cap) = &cap_custom {
            let cap_resolve = cap.resolve;
            vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, fargs| {
                    if already_called.replace(true) {
                        return Ok(JsValue::undefined());
                    }
                    let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                    if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
                        && let Some(slot) = elems.get_mut(idx)
                    {
                        *slot = val;
                    }
                    let left = rem_rc.get().saturating_sub(1);
                    rem_rc.set(left);
                    if left == 0 {
                        let _ = vm.call_value(cap_resolve, JsValue::undefined(), &[results_val])?;
                    }
                    Ok(JsValue::undefined())
                }),
                &[cap_resolve, results_val],
            )
        } else {
            let Some(p_h) = cap_default_h else {
                vm.restore_roots(inner_rm);
                break Some(EcmaError::TypeError("Invalid promise capability".into()));
            };
            vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, fargs| {
                    if already_called.replace(true) {
                        return Ok(JsValue::undefined());
                    }
                    let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                    if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
                        && let Some(slot) = elems.get_mut(idx)
                    {
                        *slot = val;
                    }
                    let left = rem_rc.get().saturating_sub(1);
                    rem_rc.set(left);
                    if left == 0 {
                        vm.fulfill_promise(p_h, results_val);
                    }
                    Ok(JsValue::undefined())
                }),
                &[cap_promise, results_val],
            )
        };
        let on_fulfill = match on_fulfill {
            Ok(f) => f,
            Err(err) => {
                vm.restore_roots(inner_rm);
                break Some(err);
            }
        };
        if (fast_p.is_none() || cap_custom.is_some())
            && let Err(err) = set_fn_meta(vm, on_fulfill, "", 1)
        {
            vm.restore_roots(inner_rm);
            break Some(err);
        }
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = if let Some(p_h) = fast_p {
            vm.promise_then(p_h, Some(on_fulfill), Some(reject_fn))
        } else {
            vm.get_property(next_promise, "then")
                .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, reject_fn]))
        };
        vm.restore_roots(inner_rm);
        if let Err(err) = invoke_res {
            if let Some(ih) = iter_h {
                iterator_close_silent(vm, ih);
            }
            break Some(err);
        }
        index += 1;
    };
    vm.restore_roots(root_mark);
    if let Some(err) = loop_err {
        return reject_promise_all_cap(vm, cap_promise, cap_default_h, &cap_custom, &err);
    }
    if direct_arr.is_some()
        && let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h)
    {
        elems.truncate(index);
    }
    let left = remaining.get().saturating_sub(1);
    remaining.set(left);
    if left == 0 {
        if let Some(cap) = &cap_custom {
            let rm = vm.save_roots();
            vm.push_root(cap.promise);
            vm.push_root(cap.resolve);
            vm.push_root(results_val);
            let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
            vm.restore_roots(rm);
            if let Err(err) = res {
                return reject_abrupt(vm, cap, &err);
            }
        } else if let Some(p_h) = cap_default_h {
            vm.fulfill_promise(p_h, results_val);
        }
    }
    Ok(cap_promise)
}

fn own_enumerable_keys(vm: &mut Vm, target: JsValue) -> EcmaResult<Vec<String>> {
    if let Some(h) = target.as_handle()
        && h.kind() == HeapKind::Proxy
    {
        return crate::builtins::proxy_enumerable_own_keys(vm, h);
    }
    let mut keys = vm.own_keys(target);
    if let Some(h) = target.as_handle()
        && let Some(HeapObject::Object(o)) = vm.heap.get(h)
    {
        if let Some(dict) = o.dict.as_ref() {
            for (k, _, desc) in &dict.entries {
                if Vm::is_symbol_key(k) && desc.is_none_or(|d| d.attrs.enumerable) {
                    keys.push(k.clone());
                }
            }
        } else {
            for (idx, k) in vm.shapes.keys(o.shape).iter().enumerate() {
                if Vm::is_symbol_key(k)
                    && o.descriptors
                        .as_ref()
                        .and_then(|d| d.get(&(idx as u32)))
                        .is_none_or(|desc| desc.attrs.enumerable)
                {
                    keys.push(k.to_string());
                }
            }
        }
    }
    Ok(keys)
}

fn promise_all_keyed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let promises_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_object_value(promises_arg) {
        return reject_abrupt(
            vm,
            &cap,
            &EcmaError::TypeError("Promise.allKeyed requires an object argument".into()),
        );
    }
    let keys = match own_enumerable_keys(vm, promises_arg) {
        Ok(k) => k,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let results_h = vm.heap.alloc_object(None)?;
    let results_val = JsValue::from_handle(results_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(1usize));
    let data_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, true, true),
    );
    for key in &keys {
        let _ = vm.heap.define_property(
            results_h,
            key,
            JsValue::undefined(),
            data_desc,
            &mut vm.shapes,
        )?;
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    vm.push_root(promise_resolve);
    vm.push_root(promises_arg);
    vm.push_root(results_val);
    let mut loop_err: Option<EcmaError> = None;
    for key in keys {
        let next_value = match vm.get_property(promises_arg, &key) {
            Ok(v) => v,
            Err(err) => {
                loop_err = Some(err);
                break;
            }
        };
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                loop_err = Some(err);
                break;
            }
        };
        let rem_rc = std::rc::Rc::clone(&remaining);
        let already_called = std::rc::Rc::new(std::cell::Cell::new(false));
        let cap_resolve = cap.resolve;
        let key_owned = key;
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                if already_called.replace(true) {
                    return Ok(JsValue::undefined());
                }
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                let _ = vm.heap.define_property(
                    results_h,
                    &key_owned,
                    val,
                    data_desc,
                    &mut vm.shapes,
                )?;
                let left = rem_rc.get().saturating_sub(1);
                rem_rc.set(left);
                if left == 0 {
                    let _ = vm.call_value(cap_resolve, JsValue::undefined(), &[results_val])?;
                }
                Ok(JsValue::undefined())
            }),
            &[cap_resolve, results_val],
        )?;
        set_fn_meta(vm, on_fulfill, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, cap.reject]));
        if let Err(err) = invoke_res {
            loop_err = Some(err);
            break;
        }
    }
    vm.restore_roots(root_mark);
    if let Some(err) = loop_err {
        return reject_abrupt(vm, &cap, &err);
    }
    let left = remaining.get().saturating_sub(1);
    remaining.set(left);
    if left == 0 {
        let rm = vm.save_roots();
        vm.push_root(cap.promise);
        vm.push_root(cap.resolve);
        vm.push_root(results_val);
        let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
        vm.restore_roots(rm);
        if let Err(err) = res {
            return reject_abrupt(vm, &cap, &err);
        }
    }
    Ok(cap.promise)
}

fn promise_all_settled_keyed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let promises_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_object_value(promises_arg) {
        return reject_abrupt(
            vm,
            &cap,
            &EcmaError::TypeError("Promise.allSettledKeyed requires an object argument".into()),
        );
    }
    let keys = match own_enumerable_keys(vm, promises_arg) {
        Ok(k) => k,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let results_h = vm.heap.alloc_object(None)?;
    let results_val = JsValue::from_handle(results_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(1usize));
    let data_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, true, true),
    );
    for key in &keys {
        let _ = vm.heap.define_property(
            results_h,
            key,
            JsValue::undefined(),
            data_desc,
            &mut vm.shapes,
        )?;
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    vm.push_root(promise_resolve);
    vm.push_root(promises_arg);
    vm.push_root(results_val);
    let mut loop_err: Option<EcmaError> = None;
    for key in keys {
        let next_value = match vm.get_property(promises_arg, &key) {
            Ok(v) => v,
            Err(err) => {
                loop_err = Some(err);
                break;
            }
        };
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                loop_err = Some(err);
                break;
            }
        };
        let rem_ok = std::rc::Rc::clone(&remaining);
        let rem_err = std::rc::Rc::clone(&remaining);
        let already_called = std::rc::Rc::new(std::cell::Cell::new(false));
        let already_called_err = std::rc::Rc::clone(&already_called);
        let cap_resolve = cap.resolve;
        let key_ok = key.clone();
        let key_err = key;
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                if already_called.replace(true) {
                    return Ok(JsValue::undefined());
                }
                let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                let obj = vm.heap.alloc_object(vm.object_proto)?;
                let status = vm.heap.alloc_string("fulfilled")?;
                let _ = vm
                    .heap
                    .set_property(obj, "status", status, &mut vm.shapes)?;
                let _ = vm.heap.set_property(obj, "value", val, &mut vm.shapes)?;
                let _ = vm.heap.define_property(
                    results_h,
                    &key_ok,
                    JsValue::from_handle(obj),
                    data_desc,
                    &mut vm.shapes,
                )?;
                let left = rem_ok.get().saturating_sub(1);
                rem_ok.set(left);
                if left == 0 {
                    let _ = vm.call_value(cap_resolve, JsValue::undefined(), &[results_val])?;
                }
                Ok(JsValue::undefined())
            }),
            &[cap_resolve, results_val],
        )?;
        set_fn_meta(vm, on_fulfill, "", 1)?;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                if already_called_err.replace(true) {
                    return Ok(JsValue::undefined());
                }
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                let obj = vm.heap.alloc_object(vm.object_proto)?;
                let status = vm.heap.alloc_string("rejected")?;
                let _ = vm
                    .heap
                    .set_property(obj, "status", status, &mut vm.shapes)?;
                let _ = vm
                    .heap
                    .set_property(obj, "reason", reason, &mut vm.shapes)?;
                let _ = vm.heap.define_property(
                    results_h,
                    &key_err,
                    JsValue::from_handle(obj),
                    data_desc,
                    &mut vm.shapes,
                )?;
                let left = rem_err.get().saturating_sub(1);
                rem_err.set(left);
                if left == 0 {
                    let _ = vm.call_value(cap_resolve, JsValue::undefined(), &[results_val])?;
                }
                Ok(JsValue::undefined())
            }),
            &[cap_resolve, results_val],
        )?;
        set_fn_meta(vm, on_reject, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, on_reject]));
        if let Err(err) = invoke_res {
            loop_err = Some(err);
            break;
        }
    }
    vm.restore_roots(root_mark);
    if let Some(err) = loop_err {
        return reject_abrupt(vm, &cap, &err);
    }
    let left = remaining.get().saturating_sub(1);
    remaining.set(left);
    if left == 0 {
        let rm = vm.save_roots();
        vm.push_root(cap.promise);
        vm.push_root(cap.resolve);
        vm.push_root(results_val);
        let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
        vm.restore_roots(rm);
        if let Err(err) = res {
            return reject_abrupt(vm, &cap, &err);
        }
    }
    Ok(cap.promise)
}

fn promise_race(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let iter_h = match make_iterator_handle(vm, iter_arg) {
        Ok(h) => h,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    vm.push_root(promise_resolve);
    vm.push_root(JsValue::from_handle(iter_h));
    let loop_err: Option<EcmaError> = loop {
        let next_value = match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => v,
            Ok(None) => break None,
            Err(err) => break Some(err),
        };
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                iterator_close_silent(vm, iter_h);
                break Some(err);
            }
        };
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[cap.resolve, cap.reject]));
        if let Err(err) = invoke_res {
            iterator_close_silent(vm, iter_h);
            break Some(err);
        }
    };
    vm.restore_roots(root_mark);
    if let Some(err) = loop_err {
        return reject_abrupt(vm, &cap, &err);
    }
    Ok(cap.promise)
}

fn promise_all_settled(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let iter_h = match make_iterator_handle(vm, iter_arg) {
        Ok(h) => h,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let results_h = vm.heap.alloc_array(Vec::new())?;
    let results_val = JsValue::from_handle(results_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(1usize));
    let mut index = 0usize;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    vm.push_root(promise_resolve);
    vm.push_root(JsValue::from_handle(iter_h));
    vm.push_root(results_val);
    let loop_err: Option<EcmaError> = loop {
        let next_value = match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => v,
            Ok(None) => break None,
            Err(err) => break Some(err),
        };
        if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(results_h) {
            elems.push(JsValue::undefined());
        }
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                iterator_close_silent(vm, iter_h);
                break Some(err);
            }
        };
        let already_called = std::rc::Rc::new(std::cell::Cell::new(false));
        let ac_f = std::rc::Rc::clone(&already_called);
        let rem_f = std::rc::Rc::clone(&remaining);
        let cap_resolve_f = cap.resolve;
        let idx = index;
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                if ac_f.replace(true) {
                    return Ok(JsValue::undefined());
                }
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
                    let _ = vm.call_value(cap_resolve_f, JsValue::undefined(), &[results_val])?;
                }
                Ok(JsValue::undefined())
            }),
            &[cap_resolve_f, results_val],
        )?;
        set_fn_meta(vm, on_fulfill, "", 1)?;
        let ac_r = std::rc::Rc::clone(&already_called);
        let rem_r = std::rc::Rc::clone(&remaining);
        let cap_resolve_r = cap.resolve;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                if ac_r.replace(true) {
                    return Ok(JsValue::undefined());
                }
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
                    let _ = vm.call_value(cap_resolve_r, JsValue::undefined(), &[results_val])?;
                }
                Ok(JsValue::undefined())
            }),
            &[cap_resolve_r, results_val],
        )?;
        set_fn_meta(vm, on_reject, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, on_reject]));
        if let Err(err) = invoke_res {
            iterator_close_silent(vm, iter_h);
            break Some(err);
        }
        index += 1;
    };
    vm.restore_roots(root_mark);
    if let Some(err) = loop_err {
        return reject_abrupt(vm, &cap, &err);
    }
    let left = remaining.get().saturating_sub(1);
    remaining.set(left);
    if left == 0 {
        let rm = vm.save_roots();
        vm.push_root(cap.promise);
        vm.push_root(cap.resolve);
        vm.push_root(results_val);
        let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
        vm.restore_roots(rm);
        if let Err(err) = res {
            return reject_abrupt(vm, &cap, &err);
        }
    }
    Ok(cap.promise)
}

fn promise_any(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let iter_h = match make_iterator_handle(vm, iter_arg) {
        Ok(h) => h,
        Err(err) => return reject_abrupt(vm, &cap, &err),
    };
    let errors_h = vm.heap.alloc_array(Vec::new())?;
    let errors_val = JsValue::from_handle(errors_h);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(1usize));
    let mut index = 0usize;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    vm.push_root(promise_resolve);
    vm.push_root(JsValue::from_handle(iter_h));
    vm.push_root(errors_val);
    let loop_err: Option<EcmaError> = loop {
        let next_value = match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => v,
            Ok(None) => break None,
            Err(err) => break Some(err),
        };
        if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(errors_h) {
            elems.push(JsValue::undefined());
        }
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                iterator_close_silent(vm, iter_h);
                break Some(err);
            }
        };
        let rem_rc = std::rc::Rc::clone(&remaining);
        let already_called = std::rc::Rc::new(std::cell::Cell::new(false));
        let cap_reject = cap.reject;
        let idx = index;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                if already_called.replace(true) {
                    return Ok(JsValue::undefined());
                }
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
                    let _ = vm.call_value(cap_reject, JsValue::undefined(), &[agg])?;
                }
                Ok(JsValue::undefined())
            }),
            &[cap_reject, errors_val],
        )?;
        set_fn_meta(vm, on_reject, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[cap.resolve, on_reject]));
        if let Err(err) = invoke_res {
            iterator_close_silent(vm, iter_h);
            break Some(err);
        }
        index += 1;
    };
    vm.restore_roots(root_mark);
    if let Some(err) = loop_err {
        return reject_abrupt(vm, &cap, &err);
    }
    let left = remaining.get().saturating_sub(1);
    remaining.set(left);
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
        let rm = vm.save_roots();
        vm.push_root(cap.promise);
        vm.push_root(cap.reject);
        vm.push_root(agg);
        let res = vm.call_value(cap.reject, JsValue::undefined(), &[agg]);
        vm.restore_roots(rm);
        res?;
    }
    Ok(cap.promise)
}

pub(crate) fn install_map(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let methods: [(&str, crate::vm::BuiltinFn, i32); 11] = [
        ("set", map_set, 2),
        ("get", map_get, 1),
        ("getOrInsert", map_get_or_insert, 2),
        ("getOrInsertComputed", map_get_or_insert_computed, 2),
        ("has", map_has, 1),
        ("delete", map_delete, 1),
        ("clear", map_clear, 0),
        ("forEach", map_for_each, 1),
        ("keys", map_keys, 0),
        ("values", map_values, 0),
        ("entries", map_entries, 0),
    ];
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }
    let size_getter = vm.alloc_builtin(map_size)?;
    set_fn_meta(vm, size_getter, "get size", 0)?;
    vm.define_accessor(
        proto,
        "size",
        Some(size_getter),
        None,
        crate::property::PropertyAttributes::new(false, false, true),
    )?;
    set_to_string_tag(vm, proto, "Map")?;
    if let Some(map_iter_proto) = crate::builtins::iterator::map_iter_proto(vm) {
        let next_fn = vm.alloc_builtin(map_iter_next)?;
        set_fn_meta(vm, next_fn, "next", 0)?;
        let _ =
            vm.heap
                .define_property(map_iter_proto, "next", next_fn, non_enum, &mut vm.shapes)?;
    }
    let map_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: map_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(map_ctor_id))?);
    set_fn_meta(vm, ctor, "Map", 0)?;
    if let Some(ctor_h) = ctor.as_handle() {
        let bag = vm.resolve_prop_target(ctor_h)?;
        let proto_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, false),
        );
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            proto_desc,
            &mut vm.shapes,
        )?;
    }
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let group_by_fn = vm.alloc_builtin(map_group_by)?;
        set_fn_meta(vm, group_by_fn, "groupBy", 2)?;
        vm.set_native_prop(nid, "groupBy", group_by_fn)?;
    }
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    if let Some(ctor_h) = ctor.as_handle() {
        install_species_getter(vm, ctor_h)?;
    }
    vm.globals.insert("Map".into(), ctor);
    if let Some(gt) = vm.global_this.as_handle() {
        let attrs = crate::property::PropertyAttributes::new(true, false, true);
        let desc = crate::property::PropertyDescriptor::data(attrs);
        let _ = vm
            .heap
            .define_property(gt, "Map", ctor, desc, &mut vm.shapes)?;
    }
    Ok(())
}

fn map_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this
        .as_handle()
        .is_none_or(|h| h.kind() != HeapKind::Object)
        || this.as_handle() == vm.global_this.as_handle()
    {
        return Err(EcmaError::TypeError(
            "Constructor Map requires 'new'".into(),
        ));
    }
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

fn map_size(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let len = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m.entries.len(),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    Ok(i32::try_from(len).map_or_else(|_| JsValue::from_f64(len as f64), JsValue::from_int))
}

fn map_group_by(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let items = args.first().copied().unwrap_or_else(JsValue::undefined);
    let callback = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if items.is_nullish() {
        return Err(EcmaError::TypeError(
            "Map.groupBy requires an iterable".into(),
        ));
    }
    if !Vm::is_callable_value(callback) {
        return Err(EcmaError::TypeError(
            "Map.groupBy callback is not callable".into(),
        ));
    }
    let iter_h = make_iterator_handle(vm, items)?;
    let map_h = vm.heap.alloc(HeapObject::Map(Box::default()))?;
    let map_val = JsValue::from_handle(map_h);

    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(iter_h));
    vm.push_root(map_val);
    vm.push_root(callback);

    let mut k: u64 = 0;
    let res: EcmaResult<()> = (|| {
        loop {
            let iter_mark = vm.save_roots();
            let Some(elem) = next_iterator_value(vm, iter_h)? else {
                vm.restore_roots(iter_mark);
                break;
            };
            vm.push_root(elem);
            let idx =
                i32::try_from(k).map_or_else(|_| JsValue::from_f64(k as f64), JsValue::from_int);
            let raw_key = match vm.call_value(callback, JsValue::undefined(), &[elem, idx]) {
                Ok(v) => v,
                Err(err) => {
                    iterator_close_silent(vm, iter_h);
                    vm.restore_roots(iter_mark);
                    return Err(err);
                }
            };
            let key = canonicalize_key(raw_key);
            vm.push_root(key);
            let existing_arr = {
                let lookup = CollectionKeyRef::from_value(&vm.heap, key);
                match vm.heap.get(map_h) {
                    Some(HeapObject::Map(m)) => m.get_by_key(&lookup),
                    _ => None,
                }
            };
            if let Some(arr_val) = existing_arr {
                if let Some(arr_h) = arr_val.as_handle()
                    && let Some(HeapObject::Array(a)) = vm.heap.get_mut(arr_h)
                {
                    a.push(elem);
                }
            } else {
                let arr_h = vm.heap.alloc_array(vec![elem])?;
                let arr_val = JsValue::from_handle(arr_h);
                vm.push_root(arr_val);
                let new_key = {
                    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
                    lookup.to_owned_key()
                };
                vm.heap.grow_accounting(16)?;
                if let Some(HeapObject::Map(m)) = vm.heap.get_mut(map_h) {
                    m.insert_new_with_key(new_key, key, arr_val);
                }
            }
            vm.restore_roots(iter_mark);
            k += 1;
        }
        Ok(())
    })();

    vm.restore_roots(root_mark);
    res?;
    Ok(map_val)
}

fn populate_map_from_iterable(vm: &mut Vm, map_val: JsValue, iter: JsValue) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    vm.push_root(map_val);
    let res = (|| -> EcmaResult<()> {
        let adder = vm.get_property(map_val, "set")?;
        if !Vm::is_callable_value(adder) {
            return Err(EcmaError::TypeError("Map set is not a function".into()));
        }
        vm.push_root(adder);
        let iter_h = make_iterator_handle(vm, iter)?;
        vm.push_root(JsValue::from_handle(iter_h));
        loop {
            let iter_mark = vm.save_roots();
            let next = match next_iterator_value(vm, iter_h) {
                Ok(opt) => opt,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            let Some(item) = next else {
                vm.restore_roots(iter_mark);
                break;
            };
            vm.push_root(item);
            if !is_object_value(item) {
                iterator_close_silent(vm, iter_h);
                vm.restore_roots(iter_mark);
                return Err(EcmaError::TypeError(
                    "Iterator value is not an entry object".into(),
                ));
            }
            let k = match vm.get_prop_ic(item, "0", u32::MAX, 0) {
                Ok(val) => val,
                Err(e) => {
                    iterator_close_silent(vm, iter_h);
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            vm.push_root(k);
            let v = match vm.get_prop_ic(item, "1", u32::MAX, 0) {
                Ok(val) => val,
                Err(e) => {
                    iterator_close_silent(vm, iter_h);
                    vm.restore_roots(iter_mark);
                    return Err(e);
                }
            };
            vm.push_root(v);
            if let Err(e) = vm.call_value(adder, map_val, &[k, v]) {
                iterator_close_silent(vm, iter_h);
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
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
    let found = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m.get_by_key(&lookup),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    Ok(found.unwrap_or_else(JsValue::undefined))
}

fn canonicalize_key(val: JsValue) -> JsValue {
    if val.as_number().is_some_and(|n| n == 0.0) {
        JsValue::from_int(0)
    } else {
        val
    }
}

fn map_get_or_insert(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = canonicalize_key(args.first().copied().unwrap_or_else(JsValue::undefined));
    let default_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (existing, new_key) = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, key);
        match vm.heap.get(h) {
            Some(HeapObject::Map(m)) => match m.get_by_key(&lookup) {
                Some(v) => (Some(v), None),
                None => (None, Some(lookup.to_owned_key())),
            },
            _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
        }
    };
    if let Some(v) = existing {
        return Ok(v);
    }
    vm.heap.grow_accounting(16)?;
    if let Some(HeapObject::Map(m)) = vm.heap.get_mut(h)
        && let Some(owned) = new_key
    {
        m.insert_new_with_key(owned, key, default_val);
    }
    Ok(default_val)
}

fn map_get_or_insert_computed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    if !matches!(vm.heap.get(h), Some(HeapObject::Map(_))) {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    }
    let key = canonicalize_key(args.first().copied().unwrap_or_else(JsValue::undefined));
    let callback = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(callback) {
        return Err(EcmaError::TypeError(
            "Map.prototype.getOrInsertComputed callback is not callable".into(),
        ));
    }
    let existing = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, key);
        match vm.heap.get(h) {
            Some(HeapObject::Map(m)) => m.get_by_key(&lookup),
            _ => None,
        }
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
        if let Some(idx) = existing_idx {
            m.set_value_at(idx, value);
        } else if let Some(owned) = new_key {
            m.insert_new_with_key(owned, key, value);
        }
    }
    Ok(value)
}

fn map_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
    let has = match vm.heap.get(h) {
        Some(HeapObject::Map(m)) => m.has_key(&lookup),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    Ok(JsValue::from_bool(has))
}

fn map_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    let owned_key = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, key);
        match vm.heap.get(h) {
            Some(HeapObject::Map(m)) => m.get_slot(&lookup).map(|_| lookup.to_owned_key()),
            _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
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
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let len = match vm.heap.get_mut(h) {
        Some(HeapObject::Map(m)) => {
            let n = m.entries.len();
            m.clear();
            n
        }
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    vm.heap.shrink_accounting(len.saturating_mul(16));
    Ok(JsValue::undefined())
}

fn map_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let Some(map_h) = this
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Map(_))))
    else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Map.prototype.forEach callback is not callable".into(),
        ));
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(this_arg);
    let mut i = 0usize;
    loop {
        let entry = match vm.heap.get(map_h) {
            Some(HeapObject::Map(m)) => m.entries.get(i).copied(),
            _ => None,
        };
        let Some((k, v)) = entry else {
            break;
        };
        i += 1;
        let iter_mark = vm.save_roots();
        vm.push_root(k);
        vm.push_root(v);
        let res = vm.call_value(cb, this_arg, &[v, k, this]);
        vm.restore_roots(iter_mark);
        if let Err(err) = res {
            vm.restore_roots(root_mark);
            return Err(err);
        }
        if let Some(HeapObject::Map(m)) = vm.heap.get(map_h) {
            let at_prev = m
                .entries
                .get(i - 1)
                .is_some_and(|(ek, _)| ek.to_bits() == k.to_bits());
            if !at_prev {
                let end = i.min(m.entries.len());
                if let Some(pos) = (0..end).rev().find(|&idx| {
                    m.entries
                        .get(idx)
                        .is_some_and(|(ek, _)| ek.to_bits() == k.to_bits())
                }) {
                    i = pos + 1;
                } else {
                    i = i.saturating_sub(1);
                }
            }
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::undefined())
}

const ITERATED_MAP_SLOT: &str = "\0[[IteratedMap]]";
const ITERATED_SET_SLOT: &str = "\0[[IteratedSet]]";

#[derive(Clone, Copy)]
enum MapIterKind {
    Keys,
    Values,
    Entries,
}

struct MapIterState {
    kind: MapIterKind,
    cursor: usize,
    last_key_bits: Option<u64>,
    exhausted: bool,
}

impl crate::property::HostData for MapIterState {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn map_iter_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(iter_h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Method Map Iterator.prototype.next called on incompatible receiver".into(),
        ));
    };
    let Some((kind, cursor, last_key_bits, exhausted)) = vm
        .heap
        .host_data::<MapIterState>(iter_h)
        .map(|s| (s.kind, s.cursor, s.last_key_bits, s.exhausted))
    else {
        return Err(EcmaError::TypeError(
            "Method Map Iterator.prototype.next called on incompatible receiver".into(),
        ));
    };
    if exhausted {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let map_val = vm
        .heap
        .get_own_property(iter_h, ITERATED_MAP_SLOT, &vm.shapes)
        .unwrap_or_else(JsValue::undefined);
    let Some(map_h) = map_val
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Map(_))))
    else {
        if let Some(s) = vm.heap.host_data_mut::<MapIterState>(iter_h) {
            s.exhausted = true;
            s.last_key_bits = None;
        }
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    let mut i = cursor;
    if let Some(prev_bits) = last_key_bits
        && let Some(HeapObject::Map(m)) = vm.heap.get(map_h)
    {
        let at_prev = i > 0
            && m.entries
                .get(i - 1)
                .is_some_and(|(ek, _)| ek.to_bits() == prev_bits);
        if !at_prev {
            let end = i.min(m.entries.len());
            if let Some(pos) = (0..end).rev().find(|&idx| {
                m.entries
                    .get(idx)
                    .is_some_and(|(ek, _)| ek.to_bits() == prev_bits)
            }) {
                i = pos + 1;
            } else {
                i = i.saturating_sub(1);
            }
        }
    }
    let entry = match vm.heap.get(map_h) {
        Some(HeapObject::Map(m)) => m.entries.get(i).copied(),
        _ => None,
    };
    let Some((k, v)) = entry else {
        if let Some(s) = vm.heap.host_data_mut::<MapIterState>(iter_h) {
            s.exhausted = true;
            s.last_key_bits = None;
        }
        let _ = vm.heap.set_property(
            iter_h,
            ITERATED_MAP_SLOT,
            JsValue::undefined(),
            &mut vm.shapes,
        )?;
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    if let Some(s) = vm.heap.host_data_mut::<MapIterState>(iter_h) {
        s.cursor = i + 1;
        s.last_key_bits = Some(k.to_bits());
    }
    let value = match kind {
        MapIterKind::Keys => k,
        MapIterKind::Values => v,
        MapIterKind::Entries => {
            let pair = vm.heap.alloc_array(vec![k, v])?;
            JsValue::from_handle(pair)
        }
    };
    make_iter_result(vm, value, false)
}

fn make_live_map_iterator(vm: &mut Vm, this: JsValue, kind: MapIterKind) -> EcmaResult<JsValue> {
    if !this
        .as_handle()
        .is_some_and(|h| matches!(vm.heap.get(h), Some(HeapObject::Map(_))))
    {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    }
    let proto = crate::builtins::iterator::map_iter_proto(vm).or(vm.iterator_proto);
    let iter = vm.heap.alloc_object(proto)?;
    let slot_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, false),
    );
    let _ = vm
        .heap
        .define_property(iter, ITERATED_MAP_SLOT, this, slot_desc, &mut vm.shapes)?;
    vm.heap.set_host_data(
        iter,
        Box::new(MapIterState {
            kind,
            cursor: 0,
            last_key_bits: None,
            exhausted: false,
        }),
    )?;
    Ok(JsValue::from_handle(iter))
}

fn map_keys(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    make_live_map_iterator(vm, this, MapIterKind::Keys)
}

fn map_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    make_live_map_iterator(vm, this, MapIterKind::Values)
}

fn map_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    make_live_map_iterator(vm, this, MapIterKind::Entries)
}

pub(crate) fn install_set(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let methods: [(&str, crate::vm::BuiltinFn, i32); 14] = [
        ("add", set_add, 1),
        ("has", set_has, 1),
        ("delete", set_delete, 1),
        ("clear", set_clear, 0),
        ("forEach", set_for_each, 1),
        ("values", set_values, 0),
        ("entries", set_entries, 0),
        ("union", set_union, 1),
        ("intersection", set_intersection, 1),
        ("difference", set_difference, 1),
        ("symmetricDifference", set_symmetric_difference, 1),
        ("isSubsetOf", set_is_subset_of, 1),
        ("isSupersetOf", set_is_superset_of, 1),
        ("isDisjointFrom", set_is_disjoint_from, 1),
    ];
    let mut values_fn = JsValue::undefined();
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
        if name == "values" {
            values_fn = val;
        }
    }
    let _ = vm
        .heap
        .define_property(proto, "keys", values_fn, non_enum, &mut vm.shapes)?;
    let size_getter = vm.alloc_builtin(set_size)?;
    set_fn_meta(vm, size_getter, "get size", 0)?;
    vm.define_accessor(
        proto,
        "size",
        Some(size_getter),
        None,
        crate::property::PropertyAttributes::new(false, false, true),
    )?;
    set_to_string_tag(vm, proto, "Set")?;
    if let Some(set_iter_proto) = crate::builtins::iterator::set_iter_proto(vm) {
        let next_fn = vm.alloc_builtin(set_iter_next)?;
        set_fn_meta(vm, next_fn, "next", 0)?;
        let _ =
            vm.heap
                .define_property(set_iter_proto, "next", next_fn, non_enum, &mut vm.shapes)?;
    }
    let set_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: |vm, this, args| {
            if this
                .as_handle()
                .is_none_or(|h| h.kind() != HeapKind::Object)
                || this.as_handle() == vm.global_this.as_handle()
            {
                return Err(EcmaError::TypeError(
                    "Constructor Set requires 'new'".into(),
                ));
            }
            let h = vm.heap.alloc(HeapObject::Set(Box::default()))?;
            let set_val = JsValue::from_handle(h);
            if let Some(iter) = args.first().copied().filter(|v| !v.is_nullish()) {
                let root_mark = vm.save_roots();
                vm.push_root(set_val);
                let res = (|| -> EcmaResult<()> {
                    let adder = vm.get_property(set_val, "add")?;
                    if !Vm::is_callable_value(adder) {
                        return Err(EcmaError::TypeError("Set add is not a function".into()));
                    }
                    vm.push_root(adder);
                    let iter_h = make_iterator_handle(vm, iter)?;
                    vm.push_root(JsValue::from_handle(iter_h));
                    loop {
                        let iter_mark = vm.save_roots();
                        let next = match next_iterator_value(vm, iter_h) {
                            Ok(opt) => opt,
                            Err(e) => {
                                vm.restore_roots(iter_mark);
                                return Err(e);
                            }
                        };
                        let Some(item) = next else {
                            vm.restore_roots(iter_mark);
                            break;
                        };
                        vm.push_root(item);
                        if let Err(e) = vm.call_value(adder, set_val, &[item]) {
                            iterator_close_silent(vm, iter_h);
                            vm.restore_roots(iter_mark);
                            return Err(e);
                        }
                        vm.restore_roots(iter_mark);
                    }
                    Ok(())
                })();
                vm.restore_roots(root_mark);
                res?;
            }
            Ok(set_val)
        },
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(set_ctor_id))?);
    set_fn_meta(vm, ctor, "Set", 0)?;
    if let Some(ctor_h) = ctor.as_handle() {
        let bag = vm.resolve_prop_target(ctor_h)?;
        let proto_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, false),
        );
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            proto_desc,
            &mut vm.shapes,
        )?;
    }
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
    if let Some(ctor_h) = ctor.as_handle() {
        install_species_getter(vm, ctor_h)?;
    }
    vm.globals.insert("Set".into(), ctor);
    if let Some(gt) = vm.global_this.as_handle() {
        let attrs = crate::property::PropertyAttributes::new(true, false, true);
        let desc = crate::property::PropertyDescriptor::data(attrs);
        let _ = vm
            .heap
            .define_property(gt, "Set", ctor, desc, &mut vm.shapes)?;
    }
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

struct SetRecord {
    set_object: JsValue,
    size: f64,
    has: JsValue,
    keys: JsValue,
}

fn get_set_record(vm: &mut Vm, obj: JsValue) -> EcmaResult<SetRecord> {
    if !is_object_value(obj) {
        return Err(EcmaError::TypeError(
            "Set-like argument must be an object".into(),
        ));
    }
    let rm = vm.save_roots();
    vm.push_root(obj);
    let raw_size = match vm.get_property(obj, "size") {
        Ok(v) => v,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    let num_size = match vm.to_number_checked(raw_size) {
        Ok(n) => n,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    if num_size.is_nan() {
        vm.restore_roots(rm);
        return Err(EcmaError::TypeError("Set-like size cannot be NaN".into()));
    }
    let int_size = if num_size == 0.0 || !num_size.is_finite() {
        if num_size == 0.0 { 0.0 } else { num_size }
    } else {
        num_size.trunc()
    };
    if int_size < 0.0 {
        vm.restore_roots(rm);
        return Err(EcmaError::RangeError(
            "Set-like size must be non-negative".into(),
        ));
    }
    let has = match vm.get_property(obj, "has") {
        Ok(v) => v,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    if !Vm::is_callable_value(has) {
        vm.restore_roots(rm);
        return Err(EcmaError::TypeError(
            "Set-like has property is not callable".into(),
        ));
    }
    vm.push_root(has);
    let keys = match vm.get_property(obj, "keys") {
        Ok(v) => v,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    vm.restore_roots(rm);
    if !Vm::is_callable_value(keys) {
        return Err(EcmaError::TypeError(
            "Set-like keys property is not callable".into(),
        ));
    }
    Ok(SetRecord {
        set_object: obj,
        size: int_size,
        has,
        keys,
    })
}

fn require_set_receiver(vm: &Vm, this: JsValue) -> EcmaResult<()> {
    match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(_)) => Ok(()),
        _ => Err(EcmaError::TypeError("Expected Set receiver".into())),
    }
}

fn get_keys_iterator(vm: &mut Vm, rec: &SetRecord) -> EcmaResult<(JsValue, JsValue)> {
    let raw_iter = vm.call_value(rec.keys, rec.set_object, &[])?;
    if !is_object_value(raw_iter) {
        return Err(EcmaError::TypeError(
            "keys() did not return an object".into(),
        ));
    }
    let rm = vm.save_roots();
    vm.push_root(raw_iter);
    let next_fn = vm.get_property(raw_iter, "next");
    vm.restore_roots(rm);
    let next_fn = next_fn?;
    Ok((raw_iter, next_fn))
}

fn next_keys_iter_value(
    vm: &mut Vm,
    raw_iter: JsValue,
    next_fn: JsValue,
) -> EcmaResult<Option<JsValue>> {
    let rm = vm.save_roots();
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    let step = match vm.call_value(next_fn, raw_iter, &[]) {
        Ok(s) => s,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    if !is_object_value(step) {
        vm.restore_roots(rm);
        return Err(EcmaError::TypeError(
            "Iterator result is not an object".into(),
        ));
    }
    vm.push_root(step);
    let done_val = match vm.get_property(step, "done") {
        Ok(d) => d,
        Err(e) => {
            vm.restore_roots(rm);
            return Err(e);
        }
    };
    if vm.is_truthy(done_val) {
        vm.restore_roots(rm);
        return Ok(None);
    }
    let value = vm.get_property(step, "value");
    vm.restore_roots(rm);
    value.map(Some)
}

fn close_keys_iterator_silent(vm: &mut Vm, raw_iter: JsValue) {
    if let Ok(ret_fn) = vm.get_property(raw_iter, "return")
        && Vm::is_callable_value(ret_fn)
    {
        let _ = vm.call_value(ret_fn, raw_iter, &[]);
    }
}

fn set_union(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
    let mut set = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let root_mark = vm.save_roots();
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    let res = (|| -> EcmaResult<()> {
        while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
            let norm = canonicalize_key(v);
            let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
            if !set.has_key(&lookup) {
                set.insert_new_with_key(lookup.to_owned_key(), norm);
            }
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res?;
    let h = vm.heap.alloc(HeapObject::Set(set))?;
    Ok(JsValue::from_handle(h))
}

fn set_intersection(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let a = clone_set_entries(vm, this)?;
    let mut set = JsSet::default();
    if (a.len() as f64) <= other_rec.size {
        for v in a {
            let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
            if vm.is_truthy(in_other) {
                let norm = canonicalize_key(v);
                let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
                if !set.has_key(&lookup) {
                    set.insert_new_with_key(lookup.to_owned_key(), norm);
                }
            }
        }
    } else {
        let this_set = match this.as_handle().and_then(|h| vm.heap.get(h)) {
            Some(HeapObject::Set(s)) => s.clone(),
            _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
        };
        let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
        let root_mark = vm.save_roots();
        vm.push_root(raw_iter);
        vm.push_root(next_fn);
        let res = (|| -> EcmaResult<()> {
            while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
                let norm = canonicalize_key(v);
                let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
                if this_set.has_key(&lookup) && !set.has_key(&lookup) {
                    set.insert_new_with_key(lookup.to_owned_key(), norm);
                }
            }
            Ok(())
        })();
        vm.restore_roots(root_mark);
        res?;
    }
    let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
    Ok(JsValue::from_handle(h))
}

fn set_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let mut set = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let a = clone_set_entries(vm, this)?;
    if (a.len() as f64) <= other_rec.size {
        for v in a {
            let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
            if vm.is_truthy(in_other) {
                let owned_key = CollectionKeyRef::from_value(&vm.heap, v).to_owned_key();
                let _ = set.remove_by_owned_key(&owned_key);
            }
        }
    } else {
        let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
        let root_mark = vm.save_roots();
        vm.push_root(raw_iter);
        vm.push_root(next_fn);
        let res = (|| -> EcmaResult<()> {
            while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
                let owned_key = CollectionKeyRef::from_value(&vm.heap, v).to_owned_key();
                let _ = set.remove_by_owned_key(&owned_key);
            }
            Ok(())
        })();
        vm.restore_roots(root_mark);
        res?;
    }
    let h = vm.heap.alloc(HeapObject::Set(set))?;
    Ok(JsValue::from_handle(h))
}

fn set_symmetric_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let Some(this_h) = this
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Set(_))))
    else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
    let mut set = match vm.heap.get(this_h) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    let res = (|| -> EcmaResult<()> {
        while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
            let norm = canonicalize_key(v);
            let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
            let in_result = set.has_key(&lookup);
            let in_this = match vm.heap.get(this_h) {
                Some(HeapObject::Set(s)) => s.has_key(&lookup),
                _ => false,
            };
            if in_this {
                if in_result {
                    let owned_key = lookup.to_owned_key();
                    let _ = set.remove_by_owned_key(&owned_key);
                }
            } else if !in_result {
                set.insert_new_with_key(lookup.to_owned_key(), norm);
            }
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res?;
    let h = vm.heap.alloc(HeapObject::Set(set))?;
    Ok(JsValue::from_handle(h))
}

fn set_is_subset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let Some(this_h) = this
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Set(_))))
    else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let this_len = match vm.heap.get(this_h) {
        Some(HeapObject::Set(s)) => s.entries.len(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    if (this_len as f64) > other_rec.size {
        return Ok(JsValue::from_bool(false));
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(other_rec.has);
    vm.push_root(other_rec.set_object);
    let mut i = 0usize;
    let mut ok = true;
    let res = (|| -> EcmaResult<()> {
        loop {
            let entry = match vm.heap.get(this_h) {
                Some(HeapObject::Set(s)) => s.entries.get(i).copied(),
                _ => None,
            };
            let Some(v) = entry else {
                break;
            };
            i += 1;
            let iter_mark = vm.save_roots();
            vm.push_root(v);
            let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
            vm.restore_roots(iter_mark);
            if !vm.is_truthy(in_other) {
                ok = false;
                break;
            }
            if let Some(HeapObject::Set(s)) = vm.heap.get(this_h) {
                let at_prev = s
                    .entries
                    .get(i - 1)
                    .is_some_and(|ev| ev.to_bits() == v.to_bits());
                if !at_prev {
                    let end = i.min(s.entries.len());
                    if let Some(pos) = (0..end).rev().find(|&idx| {
                        s.entries
                            .get(idx)
                            .is_some_and(|ev| ev.to_bits() == v.to_bits())
                    }) {
                        i = pos + 1;
                    } else {
                        i = i.saturating_sub(1);
                    }
                }
            }
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res?;
    Ok(JsValue::from_bool(ok))
}

fn set_is_superset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let a = match this.as_handle().and_then(|h| vm.heap.get(h)) {
        Some(HeapObject::Set(s)) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    if (a.entries.len() as f64) < other_rec.size {
        return Ok(JsValue::from_bool(false));
    }
    let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
    let root_mark = vm.save_roots();
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    let mut ok = true;
    let res = (|| -> EcmaResult<()> {
        while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
            let lookup = CollectionKeyRef::from_value(&vm.heap, v);
            if !a.has_key(&lookup) {
                close_keys_iterator_silent(vm, raw_iter);
                ok = false;
                break;
            }
        }
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res?;
    Ok(JsValue::from_bool(ok))
}

fn set_is_disjoint_from(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let Some(this_h) = this
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Set(_))))
    else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let this_len = match vm.heap.get(this_h) {
        Some(HeapObject::Set(s)) => s.entries.len(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    if (this_len as f64) <= other_rec.size {
        let root_mark = vm.save_roots();
        vm.push_root(this);
        vm.push_root(other_rec.has);
        vm.push_root(other_rec.set_object);
        let mut i = 0usize;
        let mut ok = true;
        let res = (|| -> EcmaResult<()> {
            loop {
                let entry = match vm.heap.get(this_h) {
                    Some(HeapObject::Set(s)) => s.entries.get(i).copied(),
                    _ => None,
                };
                let Some(v) = entry else {
                    break;
                };
                i += 1;
                let iter_mark = vm.save_roots();
                vm.push_root(v);
                let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
                vm.restore_roots(iter_mark);
                if vm.is_truthy(in_other) {
                    ok = false;
                    break;
                }
                if let Some(HeapObject::Set(s)) = vm.heap.get(this_h) {
                    let at_prev = s
                        .entries
                        .get(i - 1)
                        .is_some_and(|ev| ev.to_bits() == v.to_bits());
                    if !at_prev {
                        let end = i.min(s.entries.len());
                        if let Some(pos) = (0..end).rev().find(|&idx| {
                            s.entries
                                .get(idx)
                                .is_some_and(|ev| ev.to_bits() == v.to_bits())
                        }) {
                            i = pos + 1;
                        } else {
                            i = i.saturating_sub(1);
                        }
                    }
                }
            }
            Ok(())
        })();
        vm.restore_roots(root_mark);
        res?;
        Ok(JsValue::from_bool(ok))
    } else {
        let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
        let root_mark = vm.save_roots();
        vm.push_root(this);
        vm.push_root(raw_iter);
        vm.push_root(next_fn);
        let mut ok = true;
        let res = (|| -> EcmaResult<()> {
            while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
                let lookup = CollectionKeyRef::from_value(&vm.heap, v);
                let in_this = match vm.heap.get(this_h) {
                    Some(HeapObject::Set(s)) => s.has_key(&lookup),
                    _ => false,
                };
                if in_this {
                    close_keys_iterator_silent(vm, raw_iter);
                    ok = false;
                    break;
                }
            }
            Ok(())
        })();
        vm.restore_roots(root_mark);
        res?;
        Ok(JsValue::from_bool(ok))
    }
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

fn set_size(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let len = match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => s.entries.len(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    Ok(i32::try_from(len).map_or_else(|_| JsValue::from_f64(len as f64), JsValue::from_int))
}

fn set_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let lookup = CollectionKeyRef::from_value(&vm.heap, val);
    let has = match vm.heap.get(h) {
        Some(HeapObject::Set(s)) => s.has_key(&lookup),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    Ok(JsValue::from_bool(has))
}

fn set_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let owned_key = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, val);
        match vm.heap.get(h) {
            Some(HeapObject::Set(s)) => {
                if s.has_key(&lookup) {
                    Some(lookup.to_owned_key())
                } else {
                    None
                }
            }
            _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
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
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let len = match vm.heap.get_mut(h) {
        Some(HeapObject::Set(s)) => {
            let n = s.entries.len();
            s.clear();
            n
        }
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    vm.heap.shrink_accounting(len.saturating_mul(8));
    Ok(JsValue::undefined())
}

fn set_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args.first().copied().unwrap_or_else(JsValue::undefined);
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let Some(set_h) = this
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Set(_))))
    else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "Set.prototype.forEach callback is not callable".into(),
        ));
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(this_arg);
    let mut i = 0usize;
    loop {
        let entry = match vm.heap.get(set_h) {
            Some(HeapObject::Set(s)) => s.entries.get(i).copied(),
            _ => None,
        };
        let Some(v) = entry else {
            break;
        };
        i += 1;
        let iter_mark = vm.save_roots();
        vm.push_root(v);
        let res = vm.call_value(cb, this_arg, &[v, v, this]);
        vm.restore_roots(iter_mark);
        if let Err(err) = res {
            vm.restore_roots(root_mark);
            return Err(err);
        }
        if let Some(HeapObject::Set(s)) = vm.heap.get(set_h) {
            let at_prev = s
                .entries
                .get(i - 1)
                .is_some_and(|ev| ev.to_bits() == v.to_bits());
            if !at_prev {
                let end = i.min(s.entries.len());
                if let Some(pos) = (0..end).rev().find(|&idx| {
                    s.entries
                        .get(idx)
                        .is_some_and(|ev| ev.to_bits() == v.to_bits())
                }) {
                    i = pos + 1;
                } else {
                    i = i.saturating_sub(1);
                }
            }
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::undefined())
}

#[derive(Clone, Copy)]
enum SetIterKind {
    Values,
    Entries,
}

struct SetIterState {
    kind: SetIterKind,
    cursor: usize,
    last_val_bits: Option<u64>,
    exhausted: bool,
}

impl crate::property::HostData for SetIterState {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn set_iter_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(iter_h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Method Set Iterator.prototype.next called on incompatible receiver".into(),
        ));
    };
    let Some((kind, cursor, last_val_bits, exhausted)) = vm
        .heap
        .host_data::<SetIterState>(iter_h)
        .map(|s| (s.kind, s.cursor, s.last_val_bits, s.exhausted))
    else {
        return Err(EcmaError::TypeError(
            "Method Set Iterator.prototype.next called on incompatible receiver".into(),
        ));
    };
    if exhausted {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let set_val = vm
        .heap
        .get_own_property(iter_h, ITERATED_SET_SLOT, &vm.shapes)
        .unwrap_or_else(JsValue::undefined);
    let Some(set_h) = set_val
        .as_handle()
        .filter(|h| matches!(vm.heap.get(*h), Some(HeapObject::Set(_))))
    else {
        if let Some(s) = vm.heap.host_data_mut::<SetIterState>(iter_h) {
            s.exhausted = true;
            s.last_val_bits = None;
        }
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    let mut i = cursor;
    if let Some(prev_bits) = last_val_bits
        && let Some(HeapObject::Set(s)) = vm.heap.get(set_h)
    {
        let at_prev = i > 0
            && s.entries
                .get(i - 1)
                .is_some_and(|ev| ev.to_bits() == prev_bits);
        if !at_prev {
            let end = i.min(s.entries.len());
            if let Some(pos) = (0..end).rev().find(|&idx| {
                s.entries
                    .get(idx)
                    .is_some_and(|ev| ev.to_bits() == prev_bits)
            }) {
                i = pos + 1;
            } else {
                i = i.saturating_sub(1);
            }
        }
    }
    let entry = match vm.heap.get(set_h) {
        Some(HeapObject::Set(s)) => s.entries.get(i).copied(),
        _ => None,
    };
    let Some(v) = entry else {
        if let Some(s) = vm.heap.host_data_mut::<SetIterState>(iter_h) {
            s.exhausted = true;
            s.last_val_bits = None;
        }
        let _ = vm.heap.set_property(
            iter_h,
            ITERATED_SET_SLOT,
            JsValue::undefined(),
            &mut vm.shapes,
        )?;
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    if let Some(s) = vm.heap.host_data_mut::<SetIterState>(iter_h) {
        s.cursor = i + 1;
        s.last_val_bits = Some(v.to_bits());
    }
    let value = match kind {
        SetIterKind::Values => v,
        SetIterKind::Entries => {
            let pair = vm.heap.alloc_array(vec![v, v])?;
            JsValue::from_handle(pair)
        }
    };
    make_iter_result(vm, value, false)
}

fn make_live_set_iterator(vm: &mut Vm, this: JsValue, kind: SetIterKind) -> EcmaResult<JsValue> {
    if !this
        .as_handle()
        .is_some_and(|h| matches!(vm.heap.get(h), Some(HeapObject::Set(_))))
    {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    }
    let proto = crate::builtins::iterator::set_iter_proto(vm).or(vm.iterator_proto);
    let iter = vm.heap.alloc_object(proto)?;
    let slot_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, false),
    );
    let _ = vm
        .heap
        .define_property(iter, ITERATED_SET_SLOT, this, slot_desc, &mut vm.shapes)?;
    vm.heap.set_host_data(
        iter,
        Box::new(SetIterState {
            kind,
            cursor: 0,
            last_val_bits: None,
            exhausted: false,
        }),
    )?;
    Ok(JsValue::from_handle(iter))
}

fn set_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    make_live_set_iterator(vm, this, SetIterKind::Values)
}

fn set_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    make_live_set_iterator(vm, this, SetIterKind::Entries)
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
