//! `Promise`, `Map`, and `Set` constructors and prototype methods.

use std::borrow::Cow;

use crate::atom::PropertyKey;
use crate::builtins::iterator::{make_iterator_handle, next_iterator_value};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{CollectionKeyRef, HeapObject, IteratorSource, JsSet, PromiseReaction};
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
    let root_mark = vm.save_roots();
    vm.push_root(fn_val);
    let bag = match vm.resolve_prop_target(h) {
        Ok(b) => b,
        Err(e) => {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    };
    vm.push_root(JsValue::from_handle(bag));
    let desc = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        false, false, true,
    ));
    let res = (|| -> EcmaResult<()> {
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
    })();
    vm.restore_roots(root_mark);
    res
}

fn set_to_string_tag(vm: &mut Vm, proto: Handle, tag: &str) -> EcmaResult<()> {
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
        EcmaError::Host { name, message } => vm.host_error_to_js_value(name, message),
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
    let root_mark = vm.save_roots();
    vm.push_root(ctor);
    vm.push_root(cap_box_val);
    vm.push_root(executor);
    if let Err(err) = set_fn_meta(vm, executor, "", 2) {
        vm.restore_roots(root_mark);
        return Err(err);
    }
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
    if matches!(err, EcmaError::Timeout) {
        return Err(EcmaError::Timeout);
    }
    let root_mark = vm.save_roots();
    vm.push_root(cap.promise);
    vm.push_root(cap.reject);
    let reason = match err_to_js_value(vm, err) {
        Ok(r) => r,
        Err(e) => {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    };
    vm.push_root(reason);
    let res = vm.call_value(cap.reject, JsValue::undefined(), &[reason]);
    vm.restore_roots(root_mark);
    let _ = res?;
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
    let raw_iter = match vm.heap.iterator(iter_h) {
        Some(it) => match it.source {
            IteratorSource::Wrapped(val) | IteratorSource::Record { iter: val, .. } => Some(val),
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
    if let Some(exc) = saved_exc {
        vm.push_root(exc);
    }
    if let Ok(ret_fn) = vm.get_property(iter_val, "return")
        && !ret_fn.is_nullish()
        && Vm::is_callable_value(ret_fn)
    {
        vm.push_root(ret_fn);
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

    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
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
    let proto_cell = vm.validity_cell_for(proto);
    let ctor_cell = vm.validity_cell_for(ctor_handle);
    // Mark both `Promise.prototype` and `%Promise%`'s static property bag as prototype
    // cells so ops.rs calls `on_proto_mutated` on writes/defines/deletes to either.
    vm.heap.mark_as_prototype(proto);
    vm.heap.mark_as_prototype(bag);
    vm.cur_realm.promise_ctor = Some(ctor_handle);
    vm.cur_realm.promise_proto_init_ver = proto_cell.version();
    vm.cur_realm.promise_ctor_bag_init_ver = ctor_cell.version();
    vm.cur_realm.promise_proto_cell = Some(proto_cell);
    vm.cur_realm.promise_ctor_bag_cell = Some(ctor_cell);
    vm.cur_realm.globals.insert("Promise".into(), ctor_val);
    Ok(())
}

fn install_species_getter(vm: &mut Vm, ctor_h: Handle) -> EcmaResult<()> {
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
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
    let Some(id) = vm.heap.native_fn(h) else {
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
    let Some(id) = vm.heap.native_fn(h) else {
        return false;
    };
    matches!(
        vm.natives.get(id.0 as usize),
        Some(crate::vm::NativeCallable::BuiltinCtor { ctor, .. })
            if std::ptr::fn_addr_eq(*ctor, promise_ctor as crate::vm::BuiltinFn)
    )
}

/// Reads an own data property by interned key, with a by-name fallback for objects
/// outside shape mode.
#[inline]
fn own_data_value(vm: &Vm, h: Handle, key: PropertyKey, name: &str) -> Option<JsValue> {
    vm.own_data_fast(h, key).or_else(|| {
        vm.heap
            .get_property_descriptor(h, name, &vm.shapes)
            .filter(|(_, d)| matches!(d.kind, crate::property::PropertyKind::Data))
            .map(|(v, _)| v)
    })
}

/// Returns `true` when calling the intrinsic `then` on `source` runs no user code: it is a
/// native promise with no own properties, the default prototype, `constructor` and species.
pub(crate) fn is_plain_native_promise(vm: &Vm, source: Handle) -> bool {
    if source.kind() != HeapKind::Promise
        || vm.array_props.contains_key(&source)
        || vm.effective_builtin_proto(source, vm.cur_realm.promise_proto)
            != vm.cur_realm.promise_proto
    {
        return false;
    }
    let proto_ok = vm
        .cur_realm
        .promise_proto_cell
        .as_ref()
        .is_some_and(|c| c.version() == vm.cur_realm.promise_proto_init_ver);
    let ctor_ok = vm
        .cur_realm
        .promise_ctor_bag_cell
        .as_ref()
        .is_some_and(|c| c.version() == vm.cur_realm.promise_ctor_bag_init_ver);
    if proto_ok && ctor_ok {
        return true;
    }
    let Some(ctor_h) = vm.cur_realm.promise_ctor else {
        return false;
    };
    let default_ctor = JsValue::from_handle(ctor_h);
    promise_proto_defaults(vm, default_ctor).0 && promise_ctor_species_is_default(vm, default_ctor)
}

/// Mutable variant of [`is_plain_native_promise`] that refreshes the cached
/// `ValidityCell` versions after the slow check succeeds (e.g. after late
/// realm initialization installs `Promise.prototype[Symbol.toStringTag]`).
#[inline]
fn is_plain_native_promise_cached(vm: &mut Vm, source: Handle) -> bool {
    if source.kind() != HeapKind::Promise
        || vm.array_props.contains_key(&source)
        || vm.effective_builtin_proto(source, vm.cur_realm.promise_proto)
            != vm.cur_realm.promise_proto
    {
        return false;
    }
    let proto_ok = vm
        .cur_realm
        .promise_proto_cell
        .as_ref()
        .is_some_and(|c| c.version() == vm.cur_realm.promise_proto_init_ver);
    let ctor_ok = vm
        .cur_realm
        .promise_ctor_bag_cell
        .as_ref()
        .is_some_and(|c| c.version() == vm.cur_realm.promise_ctor_bag_init_ver);
    if proto_ok && ctor_ok {
        return true;
    }
    let Some(ctor_h) = vm.cur_realm.promise_ctor else {
        return false;
    };
    let default_ctor = JsValue::from_handle(ctor_h);
    if promise_proto_defaults(vm, default_ctor).0
        && promise_ctor_species_is_default(vm, default_ctor)
    {
        if let Some(c) = vm.cur_realm.promise_proto_cell.as_ref() {
            vm.cur_realm.promise_proto_init_ver = c.version();
        }
        if let Some(c) = vm.cur_realm.promise_ctor_bag_cell.as_ref() {
            vm.cur_realm.promise_ctor_bag_init_ver = c.version();
        }
        true
    } else {
        false
    }
}

/// Returns `true` if a `PromiseResolveThenableJob` calling `then_fn` on `source` can
/// register an internal reaction in place of two resolving functions.
pub(crate) fn then_is_unobservable(vm: &Vm, source: Handle, then_fn: JsValue) -> bool {
    is_builtin_fn(vm, then_fn, promise_then as crate::vm::BuiltinFn)
        && is_plain_native_promise(vm, source)
}

/// Returns `true` when iterating the `Map` or `Set` `source` with the engine's internal
/// iterator is unobservable: `@@iterator` resolves to the intrinsic method and the `next`
/// of its iterator prototype is intrinsic. The check reads two prototype slots.
pub(crate) fn has_default_iteration(vm: &Vm, source: Handle) -> bool {
    let (bit, default_proto) = match source.kind() {
        HeapKind::Map => (Vm::ITER_INTACT_MAP, vm.cur_realm.map_proto),
        HeapKind::Set => (Vm::ITER_INTACT_SET, vm.cur_realm.set_proto),
        _ => return false,
    };
    if vm.array_props.contains_key(&source)
        || vm.effective_builtin_proto(source, default_proto) != default_proto
    {
        return false;
    }
    vm.cur_realm.iteration_intact & bit != 0
}

/// Returns `(ctor_is_default, then_is_default)` for `Promise.prototype`.
#[inline]
fn promise_proto_defaults(vm: &Vm, default_ctor: JsValue) -> (bool, bool) {
    let Some(pp) = vm.cur_realm.promise_proto else {
        return (false, false);
    };
    let ctor_ok = own_data_value(vm, pp, vm.wk.constructor, "constructor")
        .is_some_and(|v| v.to_bits() == default_ctor.to_bits());
    let then_ok = own_data_value(vm, pp, vm.wk.then, "then")
        .is_some_and(|v| is_builtin_fn(vm, v, promise_then as crate::vm::BuiltinFn));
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
    let Some(bag) = vm
        .heap
        .native_fn(ctor_h)
        .and_then(|id| vm.native_props.get(&id.0).copied())
    else {
        return false;
    };
    let Some(PropertyKey::Symbol(species)) = vm.wk.symbol_species else {
        return false;
    };
    matches!(
        vm.heap
            .get_property_descriptor_key(bag, PropertyKey::Symbol(species), &vm.shapes),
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
    if (vm.cur_realm.iteration_intact & Vm::ITER_INTACT_ARRAY) == 0 {
        return false;
    }
    !vm.array_props.contains_key(&arr_h)
        && vm.effective_builtin_proto(arr_h, vm.cur_realm.array_proto) == vm.cur_realm.array_proto
}

#[inline]
fn make_iter_result(vm: &mut Vm, value: JsValue, done: bool) -> EcmaResult<JsValue> {
    let shape = vm.iter_result_shape()?;
    let rm = vm.save_roots();
    vm.push_root(value);
    let res = vm.heap.alloc_object_with_inline(
        vm.cur_realm.object_proto,
        shape,
        &[value, JsValue::from_bool(done)],
    );
    vm.restore_roots(rm);
    Ok(JsValue::from_handle(res?))
}

fn promise_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.active_new_target.is_none_or(|nt| nt.is_undefined()) {
        return Err(EcmaError::TypeError(
            "Constructor Promise requires 'new'".into(),
        ));
    }
    let executor = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(executor) {
        return Err(EcmaError::TypeError(
            "Promise resolver is not a function".into(),
        ));
    }
    let promise = vm.heap.alloc_promise()?;
    let promise_val = JsValue::from_handle(promise);
    let already_resolved = std::rc::Rc::new(std::cell::Cell::new(false));
    let root_mark = vm.save_roots();
    vm.push_root(promise_val);
    let resolve_id = vm.alloc_native(crate::vm::NativeCallable::PromiseResolve {
        promise,
        resolved: std::rc::Rc::clone(&already_resolved),
    })?;
    let resolve_fn = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(resolve_id))?);
    vm.push_root(resolve_fn);
    set_fn_meta(vm, resolve_fn, "", 1)?;
    let reject_id = vm.alloc_native(crate::vm::NativeCallable::PromiseReject {
        promise,
        resolved: std::rc::Rc::clone(&already_resolved),
    })?;
    let reject_fn = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(reject_id))?);
    vm.push_root(reject_fn);
    set_fn_meta(vm, reject_fn, "", 1)?;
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
            && vm.effective_builtin_proto(val_h, vm.cur_realm.promise_proto)
                == vm.cur_realm.promise_proto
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
    if is_builtin_promise_ctor(vm, this) {
        // NewPromiseCapability(%Promise%) is unobservable: resolve the promise directly.
        let root_mark = vm.save_roots();
        vm.push_root(val);
        let promise = vm.heap.alloc_promise();
        if let Ok(p) = promise {
            vm.push_root(JsValue::from_handle(p));
            vm.fulfill_promise(p, val);
        }
        vm.restore_roots(root_mark);
        return Ok(JsValue::from_handle(promise?));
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
    if is_builtin_promise_ctor(vm, this) {
        let root_mark = vm.save_roots();
        vm.push_root(reason);
        let promise = vm.heap.alloc_promise();
        if let Ok(p) = promise {
            vm.push_root(JsValue::from_handle(p));
            vm.reject_promise(p, reason);
        }
        vm.restore_roots(root_mark);
        return Ok(JsValue::from_handle(promise?));
    }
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
        .cur_realm
        .promise_ctor
        .map_or_else(JsValue::undefined, JsValue::from_handle);
    if is_plain_native_promise_cached(vm, h) {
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
        .cur_realm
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
    let rm = vm.save_roots();
    vm.push_root(ctor);
    let species_sym = vm
        .cur_realm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|s| vm.get_property(s, "species").ok());
    let Some(sym) =
        species_sym.filter(|s| s.as_handle().is_some_and(|h| h.kind() == HeapKind::Symbol))
    else {
        vm.restore_roots(rm);
        return Ok(ctor);
    };
    vm.push_root(sym);
    let key = vm.to_property_key(sym).into_owned();
    let species_res = vm.get_property(ctor, &key);
    vm.restore_roots(rm);
    let species = species_res?;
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
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(on_finally);
    let res = (|| -> EcmaResult<JsValue> {
        let ctor = promise_species_constructor(vm, this)?;
        vm.push_root(ctor);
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
                    let return_val = vm
                        .alloc_host_method_rooted(Box::new(move |_vm, _this, _| Ok(val)), &[val])?;
                    vm.push_root(return_val);
                    set_fn_meta(vm, return_val, "", 0)?;
                    let res = vm
                        .get_property(p, "then")
                        .and_then(|then_fn| vm.call_value(then_fn, p, &[return_val]));
                    vm.restore_roots(rm);
                    res
                }),
                &[on_finally, ctor],
            )?;
            vm.push_root(on_fulfill);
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
                    vm.push_root(thrower);
                    set_fn_meta(vm, thrower, "", 0)?;
                    let res = vm
                        .get_property(p, "then")
                        .and_then(|then_fn| vm.call_value(then_fn, p, &[thrower]));
                    vm.restore_roots(rm);
                    res
                }),
                &[on_finally, ctor],
            )?;
            vm.push_root(on_reject);
            set_fn_meta(vm, on_reject, "", 1)?;
            (on_fulfill, on_reject)
        };
        let then_fn = vm.get_property(this, "then")?;
        vm.call_value(then_fn, this, &[then_arg, catch_arg])
    })();
    vm.restore_roots(root_mark);
    res
}

fn promise_with_resolvers(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let out = vm.heap.alloc_object(vm.cur_realm.object_proto);
    vm.restore_roots(root_mark);
    let out = out?;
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
    vm.ensure_iteration_guard();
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
        .and_then(|arr_h| vm.heap.array_len(arr_h))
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
        if index & 0x3FF == 0
            && let Err(err) = vm.check_stop_signal()
        {
            break Some(err);
        }
        let next_value = if let Some(arr_h) = direct_arr {
            match vm.heap.array(arr_h) {
                Some(a) => match a.get(index).copied() {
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
        if let Some(mut elems) = vm.heap.array_mut(results_h)
            && index >= elems.len()
        {
            elems.push(JsValue::undefined());
        }
        let fast_p = if fast_native_promise
            && let Some(p_h) = next_value.as_handle()
            && p_h.kind() == HeapKind::Promise
            && !vm.array_props.contains_key(&p_h)
            && vm.effective_builtin_proto(p_h, vm.cur_realm.promise_proto)
                == vm.cur_realm.promise_proto
        {
            Some(p_h)
        } else {
            None
        };
        // Intrinsic `then` on a native element: the handlers and the derived promise are
        // unobservable, so register a typed reaction.
        if let Some(p_h) = fast_p
            && let Some(cap_h) = cap_default_h
            && let Ok(slot) = u32::try_from(index)
        {
            remaining.set(remaining.get().saturating_add(1));
            vm.promise_react(
                p_h,
                PromiseReaction::AllElement {
                    cap_promise: cap_h,
                    results: results_h,
                    index: slot,
                    remaining: std::rc::Rc::clone(&remaining),
                },
            );
            index += 1;
            continue;
        }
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
                    let nid = match vm.alloc_native(crate::vm::NativeCallable::PromiseAllReject {
                        cap_promise: p_h,
                    }) {
                        Ok(id) => id,
                        Err(err) => break Some(err),
                    };
                    let f = match vm.heap.alloc(HeapObject::NativeFn(nid)) {
                        Ok(h) => JsValue::from_handle(h),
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
                    if let Some(mut elems) = vm.heap.array_mut(results_h)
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
            if let Ok(index_u32) = u32::try_from(idx) {
                vm.alloc_native(crate::vm::NativeCallable::PromiseAllFulfill {
                    cap_promise: p_h,
                    results_arr: results_h,
                    index: index_u32,
                    remaining: rem_rc,
                    already_called,
                })
                .and_then(|nid| {
                    vm.heap
                        .alloc(HeapObject::NativeFn(nid))
                        .map(JsValue::from_handle)
                })
            } else {
                vm.alloc_host_method_rooted(
                    Box::new(move |vm, _this, fargs| {
                        if already_called.replace(true) {
                            return Ok(JsValue::undefined());
                        }
                        let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                        let mut wrote = false;
                        if let Some(mut elems) = vm.heap.array_mut(results_h)
                            && let Some(slot) = elems.get_mut(idx)
                        {
                            *slot = val;
                            wrote = true;
                        }
                        if wrote && val.as_handle().is_some() {
                            vm.heap.write_barrier(results_h.index() as usize);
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
            }
        };
        let on_fulfill = match on_fulfill {
            Ok(f) => f,
            Err(err) => {
                vm.restore_roots(inner_rm);
                break Some(err);
            }
        };
        vm.push_root(on_fulfill);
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
        && let Some(mut elems) = vm.heap.array_mut(results_h)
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
        && let Some(o) = vm.heap.obj(h)
    {
        if let Some(dict) = o.dict() {
            for (k, _, desc) in &dict.entries {
                if k.is_symbol() && desc.is_none_or(|d| d.attrs.enumerable) {
                    keys.push(vm.shapes.key_name(*k).into_owned());
                }
            }
        } else {
            for (k, a) in vm
                .shapes
                .keys(o.shape())
                .iter()
                .zip(vm.shapes.attrs(o.shape()))
            {
                if k.is_symbol() && a.enumerable() {
                    keys.push(vm.shapes.key_name(*k).into_owned());
                }
            }
        }
    }
    Ok(keys)
}

fn promise_all_keyed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(promise_resolve);
    let promises_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_object_value(promises_arg) {
        vm.restore_roots(root_mark);
        return reject_abrupt(
            vm,
            &cap,
            &EcmaError::TypeError("Promise.allKeyed requires an object argument".into()),
        );
    }
    vm.push_root(promises_arg);
    let keys = match own_enumerable_keys(vm, promises_arg) {
        Ok(k) => k,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    let results_h = match vm.heap.alloc_object(None) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    };
    let results_val = JsValue::from_handle(results_h);
    vm.push_root(results_val);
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
    let mut loop_err: Option<EcmaError> = None;
    for key in keys {
        let iter_rm = vm.save_roots();
        let next_value = match vm.get_property(promises_arg, &key) {
            Ok(v) => v,
            Err(err) => {
                vm.restore_roots(iter_rm);
                loop_err = Some(err);
                break;
            }
        };
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                vm.restore_roots(iter_rm);
                loop_err = Some(err);
                break;
            }
        };
        vm.push_root(next_promise);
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
        vm.push_root(on_fulfill);
        set_fn_meta(vm, on_fulfill, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, cap.reject]));
        vm.restore_roots(iter_rm);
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
        vm.push_root(cap.reject);
        vm.push_root(results_val);
        let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
        if let Err(err) = res {
            let out = reject_abrupt(vm, &cap, &err);
            vm.restore_roots(rm);
            return out;
        }
        vm.restore_roots(rm);
    }
    Ok(cap.promise)
}

fn promise_all_settled_keyed(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(promise_resolve);
    let promises_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_object_value(promises_arg) {
        vm.restore_roots(root_mark);
        return reject_abrupt(
            vm,
            &cap,
            &EcmaError::TypeError("Promise.allSettledKeyed requires an object argument".into()),
        );
    }
    vm.push_root(promises_arg);
    let keys = match own_enumerable_keys(vm, promises_arg) {
        Ok(k) => k,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    let results_h = match vm.heap.alloc_object(None) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    };
    let results_val = JsValue::from_handle(results_h);
    vm.push_root(results_val);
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
    let mut loop_err: Option<EcmaError> = None;
    for key in keys {
        let iter_rm = vm.save_roots();
        let next_value = match vm.get_property(promises_arg, &key) {
            Ok(v) => v,
            Err(err) => {
                vm.restore_roots(iter_rm);
                loop_err = Some(err);
                break;
            }
        };
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                vm.restore_roots(iter_rm);
                loop_err = Some(err);
                break;
            }
        };
        vm.push_root(next_promise);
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
                let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                let rm = vm.save_roots();
                vm.push_root(JsValue::from_handle(obj));
                vm.push_root(val);
                let status = vm.heap.alloc_string("fulfilled");
                vm.restore_roots(rm);
                let status = status?;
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
        vm.push_root(on_fulfill);
        set_fn_meta(vm, on_fulfill, "", 1)?;
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                if already_called_err.replace(true) {
                    return Ok(JsValue::undefined());
                }
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                let obj = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                let rm = vm.save_roots();
                vm.push_root(JsValue::from_handle(obj));
                vm.push_root(reason);
                let status = vm.heap.alloc_string("rejected");
                vm.restore_roots(rm);
                let status = status?;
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
        vm.push_root(on_reject);
        set_fn_meta(vm, on_reject, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, on_reject]));
        vm.restore_roots(iter_rm);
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
        vm.push_root(cap.reject);
        vm.push_root(results_val);
        let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
        if let Err(err) = res {
            let out = reject_abrupt(vm, &cap, &err);
            vm.restore_roots(rm);
            return out;
        }
        vm.restore_roots(rm);
    }
    Ok(cap.promise)
}

fn promise_race(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(promise_resolve);
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let iter_h = match make_iterator_handle(vm, iter_arg) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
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
        let iter_rm = vm.save_roots();
        vm.push_root(next_promise);
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[cap.resolve, cap.reject]));
        vm.restore_roots(iter_rm);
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
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(promise_resolve);
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let iter_h = match make_iterator_handle(vm, iter_arg) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(JsValue::from_handle(iter_h));
    let results_h = match vm.heap.alloc_array(Vec::new()) {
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
    let loop_err: Option<EcmaError> = loop {
        let next_value = match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => v,
            Ok(None) => break None,
            Err(err) => break Some(err),
        };
        if let Some(mut elems) = vm.heap.array_mut(results_h) {
            elems.push(JsValue::undefined());
        }
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                iterator_close_silent(vm, iter_h);
                break Some(err);
            }
        };
        let iter_rm = vm.save_roots();
        vm.push_root(next_promise);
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
                let entry = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                let rm = vm.save_roots();
                vm.push_root(JsValue::from_handle(entry));
                vm.push_root(val);
                let status = vm.heap.alloc_string("fulfilled");
                vm.restore_roots(rm);
                let status = status?;
                let _ = vm
                    .heap
                    .set_property(entry, "status", status, &mut vm.shapes)?;
                let _ = vm.heap.set_property(entry, "value", val, &mut vm.shapes)?;
                if let Some(mut elems) = vm.heap.array_mut(results_h)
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
        vm.push_root(on_fulfill);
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
                let entry = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
                let rm = vm.save_roots();
                vm.push_root(JsValue::from_handle(entry));
                vm.push_root(reason);
                let status = vm.heap.alloc_string("rejected");
                vm.restore_roots(rm);
                let status = status?;
                let _ = vm
                    .heap
                    .set_property(entry, "status", status, &mut vm.shapes)?;
                let _ = vm
                    .heap
                    .set_property(entry, "reason", reason, &mut vm.shapes)?;
                if let Some(mut elems) = vm.heap.array_mut(results_h)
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
        vm.push_root(on_reject);
        set_fn_meta(vm, on_reject, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[on_fulfill, on_reject]));
        vm.restore_roots(iter_rm);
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
        vm.push_root(cap.reject);
        vm.push_root(results_val);
        let res = vm.call_value(cap.resolve, JsValue::undefined(), &[results_val]);
        if let Err(err) = res {
            let out = reject_abrupt(vm, &cap, &err);
            vm.restore_roots(rm);
            return out;
        }
        vm.restore_roots(rm);
    }
    Ok(cap.promise)
}

fn promise_any(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cap = new_promise_capability(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cap.promise);
    vm.push_root(cap.resolve);
    vm.push_root(cap.reject);
    let promise_resolve = match get_promise_resolve(vm, this) {
        Ok(f) => f,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(promise_resolve);
    let iter_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let iter_h = match make_iterator_handle(vm, iter_arg) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return reject_abrupt(vm, &cap, &err);
        }
    };
    vm.push_root(JsValue::from_handle(iter_h));
    let errors_h = match vm.heap.alloc_array(Vec::new()) {
        Ok(h) => h,
        Err(err) => {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    };
    let errors_val = JsValue::from_handle(errors_h);
    vm.push_root(errors_val);
    let remaining = std::rc::Rc::new(std::cell::Cell::new(1usize));
    let mut index = 0usize;
    let loop_err: Option<EcmaError> = loop {
        let next_value = match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => v,
            Ok(None) => break None,
            Err(err) => break Some(err),
        };
        if let Some(mut elems) = vm.heap.array_mut(errors_h) {
            elems.push(JsValue::undefined());
        }
        let next_promise = match vm.call_value(promise_resolve, this, &[next_value]) {
            Ok(p) => p,
            Err(err) => {
                iterator_close_silent(vm, iter_h);
                break Some(err);
            }
        };
        let iter_rm = vm.save_roots();
        vm.push_root(next_promise);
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
                if let Some(mut elems) = vm.heap.array_mut(errors_h)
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
        vm.push_root(on_reject);
        set_fn_meta(vm, on_reject, "", 1)?;
        remaining.set(remaining.get().saturating_add(1));
        let invoke_res = vm
            .get_property(next_promise, "then")
            .and_then(|then_fn| vm.call_value(then_fn, next_promise, &[cap.resolve, on_reject]));
        vm.restore_roots(iter_rm);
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
        vm.push_root(cap.reject);
        vm.push_root(errors_val);
        let agg = crate::builtins::alloc_error_object(
            vm,
            "AggregateError",
            "All promises were rejected",
            None,
        );
        let agg = match agg {
            Ok(a) => a,
            Err(e) => {
                vm.restore_roots(rm);
                return Err(e);
            }
        };
        if let Some(ah) = agg.as_handle() {
            let _ = vm
                .heap
                .set_property(ah, "errors", errors_val, &mut vm.shapes)?;
        }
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
        match name {
            "get" => vm.tag_builtin(val, crate::ic::BuiltinId::MapGet),
            "set" => vm.tag_builtin(val, crate::ic::BuiltinId::MapSet),
            "has" => vm.tag_builtin(val, crate::ic::BuiltinId::MapHas),
            _ => {}
        }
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
    let map_ctor_id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: map_ctor,
        prototype: proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(map_ctor_id))?);
    {
        let bits = ctor.to_bits();
        let idx = crate::ic::BuiltinId::MapCtor.index();
        vm.cur_realm.builtin_fn_bits[idx] = bits;
        #[cfg(feature = "jit")]
        if let Some(ctx) = vm.jit_ctx.as_deref_mut() {
            ctx.builtin_fn_bits[idx] = bits;
        }
    }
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
    if let Some(nid) = ctor
        .as_handle()
        .and_then(|h| vm.heap.native_fn(h).map(|id| id.0))
    {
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
    vm.cur_realm.globals.insert("Map".into(), ctor);
    if let Some(gt) = vm.cur_realm.global_this.as_handle() {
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
        || this.as_handle() == vm.cur_realm.global_this.as_handle()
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
    let len = match vm.heap.map(h) {
        Some(m) => m.entries.len(),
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
                match vm.heap.map(map_h) {
                    Some(m) => m.get_by_key(&lookup),
                    _ => None,
                }
            };
            if let Some(arr_val) = existing_arr {
                if let Some(arr_h) = arr_val.as_handle() {
                    vm.heap.update_array_elems(arr_h, |a| a.push(elem));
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
                if let Some(m) = vm.heap.map_mut(map_h) {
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

/// Flattens a rope key in place, so this and later lookups borrow its bytes.
#[inline]
fn flatten_key(vm: &mut Vm, key: JsValue) {
    if let Some(h) = key.as_handle().filter(|h| h.kind() == HeapKind::String) {
        let _ = vm.heap.flatten_string(h);
    }
}

/// Moves a lookup key off the heap borrow, so the collection can be borrowed mutably.
/// String bytes go into the reusable `scratch` buffer.
fn detach_key<'a>(key: CollectionKeyRef<'_>, scratch: &'a mut String) -> CollectionKeyRef<'a> {
    match key {
        CollectionKeyRef::String(s) => {
            scratch.clear();
            scratch.push_str(&s);
            CollectionKeyRef::String(Cow::Borrowed(scratch.as_str()))
        }
        CollectionKeyRef::Number(bits) => CollectionKeyRef::Number(bits),
        CollectionKeyRef::BigInt(b) => CollectionKeyRef::BigInt(b),
        CollectionKeyRef::Bits(bits) => CollectionKeyRef::Bits(bits),
    }
}

pub(crate) fn map_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = canonicalize_key(args.first().copied().unwrap_or_else(JsValue::undefined));
    flatten_key(vm, key);
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (existing_idx, new_key) = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, key);
        match vm.heap.map(h) {
            Some(m) => match m.get_slot(&lookup) {
                Some(idx) => (Some(idx), None),
                None => (None, Some(lookup.to_owned_key())),
            },
            _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
        }
    };
    if existing_idx.is_none() {
        vm.heap.grow_accounting(16)?;
    }
    if let Some(m) = vm.heap.map_mut(h) {
        if let Some(i) = existing_idx {
            m.set_value_at(i, val);
        } else if let Some(owned) = new_key {
            m.insert_new_with_key(owned, key, val);
        }
    }
    Ok(this)
}

pub(crate) fn map_get(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    flatten_key(vm, key);
    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
    let found = match vm.heap.map(h) {
        Some(m) => m.get_by_key(&lookup),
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
        match vm.heap.map(h) {
            Some(m) => match m.get_by_key(&lookup) {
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
    if let Some(m) = vm.heap.map_mut(h)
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
    if vm.heap.map(h).is_none() {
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
        match vm.heap.map(h) {
            Some(m) => m.get_by_key(&lookup),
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
        match vm.heap.map(h) {
            Some(m) => match m.get_slot(&lookup) {
                Some(idx) => (Some(idx), None),
                None => (None, Some(lookup.to_owned_key())),
            },
            _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
        }
    };
    if existing_idx.is_none() {
        vm.heap.grow_accounting(16)?;
    }
    if let Some(m) = vm.heap.map_mut(h) {
        if let Some(idx) = existing_idx {
            m.set_value_at(idx, value);
        } else if let Some(owned) = new_key {
            m.insert_new_with_key(owned, key, value);
        }
    }
    Ok(value)
}

pub(crate) fn map_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    flatten_key(vm, key);
    let lookup = CollectionKeyRef::from_value(&vm.heap, key);
    let has = match vm.heap.map(h) {
        Some(m) => m.has_key(&lookup),
        _ => return Err(EcmaError::TypeError("Expected Map receiver".into())),
    };
    Ok(JsValue::from_bool(has))
}

fn map_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let key = args.first().copied().unwrap_or_else(JsValue::undefined);
    flatten_key(vm, key);
    let mut scratch = std::mem::take(&mut vm.key_scratch);
    let lookup = detach_key(CollectionKeyRef::from_value(&vm.heap, key), &mut scratch);
    let removed = vm.heap.map_mut(h).map(|m| m.remove_by_key(&lookup));
    vm.key_scratch = scratch;
    let Some(removed) = removed else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    if removed {
        vm.heap.shrink_accounting(16);
    }
    Ok(JsValue::from_bool(removed))
}

fn map_clear(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    };
    let len = match vm.heap.map_mut(h) {
        Some(m) => {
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
    let Some(map_h) = this.as_handle().filter(|h| vm.heap.map(*h).is_some()) else {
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
        if let Err(err) = vm.check_stop_signal() {
            vm.restore_roots(root_mark);
            return Err(err);
        }
        let entry = match vm.heap.map(map_h) {
            Some(m) => m.entries.next_from(i).map(|(next, &e)| (next, e)),
            _ => None,
        };
        let Some((next, (k, v))) = entry else {
            break;
        };
        i = next;
        let iter_mark = vm.save_roots();
        vm.push_root(k);
        vm.push_root(v);
        let res = vm.call_value(cb, this_arg, &[v, k, this]);
        vm.restore_roots(iter_mark);
        if let Err(err) = res {
            vm.restore_roots(root_mark);
            return Err(err);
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
    /// Next iteration position of the iterated map.
    cursor: usize,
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

pub(crate) fn map_iter_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(iter_h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Method Map Iterator.prototype.next called on incompatible receiver".into(),
        ));
    };
    let Some((kind, cursor, exhausted)) = vm
        .heap
        .host_data::<MapIterState>(iter_h)
        .map(|s| (s.kind, s.cursor, s.exhausted))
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
    let Some(map_h) = map_val.as_handle().filter(|h| vm.heap.map(*h).is_some()) else {
        if let Some(s) = vm.heap.host_data_mut::<MapIterState>(iter_h) {
            s.exhausted = true;
        }
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    let entry = match vm.heap.map(map_h) {
        Some(m) => m.entries.next_from(cursor).map(|(next, &e)| (next, e)),
        _ => None,
    };
    let Some((next, (k, v))) = entry else {
        if let Some(s) = vm.heap.host_data_mut::<MapIterState>(iter_h) {
            s.exhausted = true;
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
        s.cursor = next;
    }
    let value = match kind {
        MapIterKind::Keys => k,
        MapIterKind::Values => v,
        MapIterKind::Entries => {
            let pair = vm
                .heap
                .alloc_inline_array_bits(&[k.to_bits(), v.to_bits()])?;
            JsValue::from_handle(pair)
        }
    };
    make_iter_result(vm, value, false)
}

fn make_live_map_iterator(vm: &mut Vm, this: JsValue, kind: MapIterKind) -> EcmaResult<JsValue> {
    if !this.as_handle().is_some_and(|h| vm.heap.map(h).is_some()) {
        return Err(EcmaError::TypeError("Expected Map receiver".into()));
    }
    let proto = crate::builtins::iterator::map_iter_proto(vm).or(vm.cur_realm.iterator_proto);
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

pub(crate) fn map_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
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
        match name {
            "has" => vm.tag_builtin(val, crate::ic::BuiltinId::SetHas),
            "add" => vm.tag_builtin(val, crate::ic::BuiltinId::SetAdd),
            _ => {}
        }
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
    let set_ctor_id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: |vm, this, args| {
            if this
                .as_handle()
                .is_none_or(|h| h.kind() != HeapKind::Object)
                || this.as_handle() == vm.cur_realm.global_this.as_handle()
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
    vm.cur_realm.globals.insert("Set".into(), ctor);
    if let Some(gt) = vm.cur_realm.global_this.as_handle() {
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
    match vm.heap.js_set(h) {
        Some(s) => Ok(s.entries.iter().copied().collect()),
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
    match this.as_handle().and_then(|h| vm.heap.js_set(h)) {
        Some(_) => Ok(()),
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
    vm.check_stop_signal()?;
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
    let mut set = match this.as_handle().and_then(|h| vm.heap.js_set(h)) {
        Some(s) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    for &v in set.entries.iter() {
        vm.push_root(v);
    }
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
            let norm = canonicalize_key(v);
            let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
            if !set.has_key(&lookup) {
                let owned = lookup.to_owned_key();
                vm.push_root(norm);
                set.insert_new_with_key(owned, norm);
            }
        }
        let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
        Ok(JsValue::from_handle(h))
    })();
    vm.restore_roots(root_mark);
    res
}

fn set_intersection(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let a = clone_set_entries(vm, this)?;
    let mut set = JsSet::default();
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(other_rec.set_object);
    vm.push_root(other_rec.has);
    vm.push_root(other_rec.keys);
    let res = (|| -> EcmaResult<JsValue> {
        if (a.len() as f64) <= other_rec.size {
            for &v in &a {
                vm.push_root(v);
            }
            for v in a {
                vm.check_stop_signal()?;
                let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
                if vm.is_truthy(in_other) {
                    let norm = canonicalize_key(v);
                    let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
                    if !set.has_key(&lookup) {
                        let owned = lookup.to_owned_key();
                        vm.push_root(norm);
                        set.insert_new_with_key(owned, norm);
                    }
                }
            }
        } else {
            let this_set = match this.as_handle().and_then(|h| vm.heap.js_set(h)) {
                Some(s) => s.clone(),
                _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
            };
            for &v in this_set.entries.iter() {
                vm.push_root(v);
            }
            let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
            vm.push_root(raw_iter);
            vm.push_root(next_fn);
            while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
                let norm = canonicalize_key(v);
                let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
                if this_set.has_key(&lookup) && !set.has_key(&lookup) {
                    let owned = lookup.to_owned_key();
                    vm.push_root(norm);
                    set.insert_new_with_key(owned, norm);
                }
            }
        }
        let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
        Ok(JsValue::from_handle(h))
    })();
    vm.restore_roots(root_mark);
    res
}

fn set_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let mut set = match this.as_handle().and_then(|h| vm.heap.js_set(h)) {
        Some(s) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let a = clone_set_entries(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(other_rec.set_object);
    vm.push_root(other_rec.has);
    vm.push_root(other_rec.keys);
    for &v in set.entries.iter() {
        vm.push_root(v);
    }
    let res = (|| -> EcmaResult<JsValue> {
        if (a.len() as f64) <= other_rec.size {
            for &v in &a {
                vm.push_root(v);
            }
            for v in a {
                vm.check_stop_signal()?;
                let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
                if vm.is_truthy(in_other) {
                    let lookup = CollectionKeyRef::from_value(&vm.heap, v);
                    let _ = set.remove_by_key(&lookup);
                }
            }
        } else {
            let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
            vm.push_root(raw_iter);
            vm.push_root(next_fn);
            while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
                let lookup = CollectionKeyRef::from_value(&vm.heap, v);
                let _ = set.remove_by_key(&lookup);
            }
        }
        let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
        Ok(JsValue::from_handle(h))
    })();
    vm.restore_roots(root_mark);
    res
}

fn set_symmetric_difference(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let Some(this_h) = this.as_handle().filter(|h| vm.heap.js_set(*h).is_some()) else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
    let mut set = match vm.heap.js_set(this_h) {
        Some(s) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    for &v in set.entries.iter() {
        vm.push_root(v);
    }
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = next_keys_iter_value(vm, raw_iter, next_fn)? {
            let norm = canonicalize_key(v);
            let lookup = CollectionKeyRef::from_value(&vm.heap, norm);
            let in_result = set.has_key(&lookup);
            let in_this = match vm.heap.js_set(this_h) {
                Some(s) => s.has_key(&lookup),
                _ => false,
            };
            if in_this {
                if in_result {
                    let _ = set.remove_by_key(&lookup);
                }
            } else if !in_result {
                let owned = lookup.to_owned_key();
                vm.push_root(norm);
                set.insert_new_with_key(owned, norm);
            }
        }
        let h = vm.heap.alloc(HeapObject::Set(Box::new(set)))?;
        Ok(JsValue::from_handle(h))
    })();
    vm.restore_roots(root_mark);
    res
}

fn set_is_subset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let Some(this_h) = this.as_handle().filter(|h| vm.heap.js_set(*h).is_some()) else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let this_len = match vm.heap.js_set(this_h) {
        Some(s) => s.entries.len(),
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
            vm.check_stop_signal()?;
            let entry = match vm.heap.js_set(this_h) {
                Some(s) => s.entries.next_from(i).map(|(next, &v)| (next, v)),
                _ => None,
            };
            let Some((next, v)) = entry else {
                break;
            };
            i = next;
            let iter_mark = vm.save_roots();
            vm.push_root(v);
            let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
            vm.restore_roots(iter_mark);
            if !vm.is_truthy(in_other) {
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

fn set_is_superset_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    require_set_receiver(vm, this)?;
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let a = match this.as_handle().and_then(|h| vm.heap.js_set(h)) {
        Some(s) => s.clone(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    if (a.entries.len() as f64) < other_rec.size {
        return Ok(JsValue::from_bool(false));
    }
    let (raw_iter, next_fn) = get_keys_iterator(vm, &other_rec)?;
    let root_mark = vm.save_roots();
    vm.push_root(raw_iter);
    vm.push_root(next_fn);
    for &v in a.entries.iter() {
        vm.push_root(v);
    }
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
    let Some(this_h) = this.as_handle().filter(|h| vm.heap.js_set(*h).is_some()) else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let other_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let other_rec = get_set_record(vm, other_arg)?;
    let this_len = match vm.heap.js_set(this_h) {
        Some(s) => s.entries.len(),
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
                vm.check_stop_signal()?;
                let entry = match vm.heap.js_set(this_h) {
                    Some(s) => s.entries.next_from(i).map(|(next, &v)| (next, v)),
                    _ => None,
                };
                let Some((next, v)) = entry else {
                    break;
                };
                i = next;
                let iter_mark = vm.save_roots();
                vm.push_root(v);
                let in_other = vm.call_value(other_rec.has, other_rec.set_object, &[v])?;
                vm.restore_roots(iter_mark);
                if vm.is_truthy(in_other) {
                    ok = false;
                    break;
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
                let in_this = match vm.heap.js_set(this_h) {
                    Some(s) => s.has_key(&lookup),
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

pub(crate) fn set_add(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    flatten_key(vm, val);
    let new_key = {
        let lookup = CollectionKeyRef::from_value(&vm.heap, val);
        match vm.heap.js_set(h) {
            Some(s) => {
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
        if let Some(s) = vm.heap.js_set_mut(h) {
            s.insert_new_with_key(owned, val);
        }
    }
    Ok(this)
}

fn set_size(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let len = match vm.heap.js_set(h) {
        Some(s) => s.entries.len(),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    Ok(i32::try_from(len).map_or_else(|_| JsValue::from_f64(len as f64), JsValue::from_int))
}

pub(crate) fn set_has(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    flatten_key(vm, val);
    let lookup = CollectionKeyRef::from_value(&vm.heap, val);
    let has = match vm.heap.js_set(h) {
        Some(s) => s.has_key(&lookup),
        _ => return Err(EcmaError::TypeError("Expected Set receiver".into())),
    };
    Ok(JsValue::from_bool(has))
}

fn set_delete(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    flatten_key(vm, val);
    let mut scratch = std::mem::take(&mut vm.key_scratch);
    let lookup = detach_key(CollectionKeyRef::from_value(&vm.heap, val), &mut scratch);
    let removed = vm.heap.js_set_mut(h).map(|s| s.remove_by_key(&lookup));
    vm.key_scratch = scratch;
    let Some(removed) = removed else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    if removed {
        vm.heap.shrink_accounting(8);
    }
    Ok(JsValue::from_bool(removed))
}

fn set_clear(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    };
    let len = match vm.heap.js_set_mut(h) {
        Some(s) => {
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
    let Some(set_h) = this.as_handle().filter(|h| vm.heap.js_set(*h).is_some()) else {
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
        if let Err(err) = vm.check_stop_signal() {
            vm.restore_roots(root_mark);
            return Err(err);
        }
        let entry = match vm.heap.js_set(set_h) {
            Some(s) => s.entries.next_from(i).map(|(next, &v)| (next, v)),
            _ => None,
        };
        let Some((next, v)) = entry else {
            break;
        };
        i = next;
        let iter_mark = vm.save_roots();
        vm.push_root(v);
        let res = vm.call_value(cb, this_arg, &[v, v, this]);
        vm.restore_roots(iter_mark);
        if let Err(err) = res {
            vm.restore_roots(root_mark);
            return Err(err);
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
    /// Next iteration position of the iterated set.
    cursor: usize,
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

pub(crate) fn set_iter_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(iter_h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Method Set Iterator.prototype.next called on incompatible receiver".into(),
        ));
    };
    let Some((kind, cursor, exhausted)) = vm
        .heap
        .host_data::<SetIterState>(iter_h)
        .map(|s| (s.kind, s.cursor, s.exhausted))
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
    let Some(set_h) = set_val.as_handle().filter(|h| vm.heap.js_set(*h).is_some()) else {
        if let Some(s) = vm.heap.host_data_mut::<SetIterState>(iter_h) {
            s.exhausted = true;
        }
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    let entry = match vm.heap.js_set(set_h) {
        Some(s) => s.entries.next_from(cursor).map(|(next, &v)| (next, v)),
        _ => None,
    };
    let Some((next, v)) = entry else {
        if let Some(s) = vm.heap.host_data_mut::<SetIterState>(iter_h) {
            s.exhausted = true;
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
        s.cursor = next;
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
        .is_some_and(|h| vm.heap.js_set(h).is_some())
    {
        return Err(EcmaError::TypeError("Expected Set receiver".into()));
    }
    let proto = crate::builtins::iterator::set_iter_proto(vm).or(vm.cur_realm.iterator_proto);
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
            exhausted: false,
        }),
    )?;
    Ok(JsValue::from_handle(iter))
}

pub(crate) fn set_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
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
