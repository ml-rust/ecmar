//! `DisposableStack` and `AsyncDisposableStack` built-ins (Explicit Resource Management).

use std::any::Any;

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, PromiseReaction, PromiseState};
use crate::property::{HostData, PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{BuiltinFn, NativeCallable, Vm};

/// Internal slot data for `DisposableStack` instances.
struct DisposableStackData {
    disposed: bool,
    /// `(value, method, is_adopt)`:
    /// - `use(value)` pushes `(value, method, false)` -> calls `method.call(value)`
    /// - `adopt(value, onDispose)` pushes `(value, onDispose, true)` -> calls `onDispose.call(undefined, value)`
    /// - `defer(onDispose)` pushes `(undefined, onDispose, false)` -> calls `onDispose.call(undefined)`
    stack: Vec<(JsValue, JsValue, bool)>,
}

impl HostData for DisposableStackData {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for &(val, method, _) in &self.stack {
            visitor(val);
            visitor(method);
        }
    }
}

/// Internal slot data for `AsyncDisposableStack` instances.
struct AsyncDisposableStackData {
    disposed: bool,
    /// `true` when `use(null)` or `use(undefined)` was registered (ECMA-262 `DisposeResources`).
    needs_await: bool,
    /// Same tuple layout as `DisposableStackData`.
    stack: Vec<(JsValue, JsValue, bool)>,
}

impl HostData for AsyncDisposableStackData {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        for &(val, method, _) in &self.stack {
            visitor(val);
            visitor(method);
        }
    }
}

fn is_object_value(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::BigInt | HeapKind::Symbol
        )
    })
}

fn well_known_symbol_key(vm: &mut Vm, name: &str) -> Option<String> {
    let sym_ctor = vm.cur_realm.globals.get("Symbol").copied()?;
    let sym = vm.get_property(sym_ctor, name).ok()?;
    sym.as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
        .then(|| vm.to_property_key(sym).into_owned())
}

pub(super) fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = fn_val.as_handle() else {
        return Ok(());
    };
    let target = vm.resolve_prop_target(h)?;
    let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
    let name_val = vm.heap.alloc_string(name)?;
    let _ = vm.heap.define_property(
        target,
        "length",
        JsValue::from_int(length),
        desc,
        &mut vm.shapes,
    )?;
    let _ = vm
        .heap
        .define_property(target, "name", name_val, desc, &mut vm.shapes)?;
    Ok(())
}

pub(super) fn set_to_string_tag(vm: &mut Vm, proto: Handle, tag: &str) -> EcmaResult<()> {
    if let Some(key) = well_known_symbol_key(vm, "toStringTag") {
        let tag_val = vm.heap.alloc_string(tag)?;
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(proto, &key, tag_val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

fn attach_getter(vm: &mut Vm, proto: Handle, name: &str, getter_fn: BuiltinFn) -> EcmaResult<()> {
    let getter = vm.alloc_builtin(getter_fn)?;
    set_fn_meta(vm, getter, &format!("get {name}"), 0)?;
    let desc = PropertyDescriptor::accessor(
        Some(getter),
        None,
        PropertyAttributes::new(false, false, true),
    );
    let _ = vm
        .heap
        .define_property(proto, name, JsValue::undefined(), desc, &mut vm.shapes)?;
    Ok(())
}

fn attach_method(
    vm: &mut Vm,
    proto: Handle,
    name: &str,
    func: BuiltinFn,
    length: i32,
) -> EcmaResult<JsValue> {
    let fn_val = vm.alloc_builtin(func)?;
    set_fn_meta(vm, fn_val, name, length)?;
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(proto, name, fn_val, desc, &mut vm.shapes)?;
    Ok(fn_val)
}

pub(super) fn attach_proto_and_ctor(
    vm: &mut Vm,
    ctor_handle: Handle,
    proto: Handle,
    name: &str,
    length: i32,
) -> EcmaResult<()> {
    let ctor_val = JsValue::from_handle(ctor_handle);
    set_fn_meta(vm, ctor_val, name, length)?;
    let ctor_target = vm.resolve_prop_target(ctor_handle)?;
    let proto_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, false));
    let _ = vm.heap.define_property(
        ctor_target,
        "prototype",
        JsValue::from_handle(proto),
        proto_desc,
        &mut vm.shapes,
    )?;
    let back_desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(proto, "constructor", ctor_val, back_desc, &mut vm.shapes)?;
    Ok(())
}

fn ecma_error_to_js_value(vm: &mut Vm, err: EcmaError) -> EcmaResult<JsValue> {
    if let Some(v) = vm.pending_exception.take() {
        return Ok(v);
    }
    match err {
        EcmaError::TypeError(msg) => {
            crate::builtins::alloc_error_object(vm, "TypeError", &msg, None)
        }
        EcmaError::ReferenceError(msg) => {
            crate::builtins::alloc_error_object(vm, "ReferenceError", &msg, None)
        }
        EcmaError::RangeError(msg) => {
            crate::builtins::alloc_error_object(vm, "RangeError", &msg, None)
        }
        EcmaError::SyntaxError(msg) => {
            crate::builtins::alloc_error_object(vm, "SyntaxError", &msg, None)
        }
        EcmaError::Thrown(msg) => vm.heap.alloc_string(&msg),
        EcmaError::Host { name, message } => vm.host_error_to_js_value(&name, &message),
        other => Err(other),
    }
}

fn alloc_suppressed_error(vm: &mut Vm, new_err: JsValue, prev_err: JsValue) -> EcmaResult<JsValue> {
    vm.ensure_lazy_global("SuppressedError")?;
    let Some(ctor) = vm.cur_realm.globals.get("SuppressedError").copied() else {
        return Ok(new_err);
    };
    let root_mark = vm.save_roots();
    vm.push_root(ctor);
    vm.push_root(new_err);
    vm.push_root(prev_err);
    let res = vm.call_value(ctor, JsValue::undefined(), &[new_err, prev_err]);
    vm.restore_roots(root_mark);
    res
}

fn record_dispose_error(
    vm: &mut Vm,
    err: EcmaError,
    current_error: &mut Option<JsValue>,
) -> EcmaResult<()> {
    let new_err = ecma_error_to_js_value(vm, err)?;
    *current_error = match current_error.take() {
        None => Some(new_err),
        Some(prev_err) => Some(alloc_suppressed_error(vm, new_err, prev_err)?),
    };
    Ok(())
}

fn alloc_promise_settled(vm: &mut Vm, state: PromiseState) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    match &state {
        PromiseState::Fulfilled(v) | PromiseState::Rejected(v) => vm.push_root(*v),
        PromiseState::Pending => {}
    }
    let ph = vm.heap.alloc_promise();
    vm.restore_roots(root_mark);
    let ph = ph?;
    match state {
        PromiseState::Fulfilled(v) => vm.fulfill_promise(ph, v),
        PromiseState::Rejected(r) => vm.reject_promise(ph, r),
        PromiseState::Pending => {}
    }
    Ok(JsValue::from_handle(ph))
}

fn alloc_promise_settled_deferred(
    vm: &mut Vm,
    value: JsValue,
    is_fulfill: bool,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(value);
    let ph = vm.heap.alloc_promise();
    vm.restore_roots(root_mark);
    let ph = ph?;
    vm.microtasks.push_back(crate::vm::Microtask::RunReaction {
        result_promise: ph,
        handler: None,
        value,
        is_fulfill,
        realm: vm.current_realm,
    });
    Ok(JsValue::from_handle(ph))
}

fn get_sync_stack_handle(vm: &Vm, this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "DisposableStack method called on non-object".into(),
        ));
    };
    match vm.heap.obj(h) {
        Some(o)
            if o.host_data()
                .and_then(|d| d.as_any().downcast_ref::<DisposableStackData>())
                .is_some() =>
        {
            Ok(h)
        }
        _ => Err(EcmaError::TypeError(
            "Method called on incompatible receiver (expected DisposableStack)".into(),
        )),
    }
}

fn get_async_stack_handle(vm: &Vm, this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "AsyncDisposableStack method called on non-object".into(),
        ));
    };
    match vm.heap.obj(h) {
        Some(o)
            if o.host_data()
                .and_then(|d| d.as_any().downcast_ref::<AsyncDisposableStackData>())
                .is_some() =>
        {
            Ok(h)
        }
        _ => Err(EcmaError::TypeError(
            "Method called on incompatible receiver (expected AsyncDisposableStack)".into(),
        )),
    }
}

fn is_sync_disposed(vm: &Vm, h: Handle) -> bool {
    match vm.heap.obj(h) {
        Some(o) => o
            .host_data()
            .and_then(|d| d.as_any().downcast_ref::<DisposableStackData>())
            .is_some_and(|d| d.disposed),
        _ => false,
    }
}

fn is_async_disposed(vm: &Vm, h: Handle) -> bool {
    match vm.heap.obj(h) {
        Some(o) => o
            .host_data()
            .and_then(|d| d.as_any().downcast_ref::<AsyncDisposableStackData>())
            .is_some_and(|d| d.disposed),
        _ => false,
    }
}

fn async_from_sync_dispose(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(method) = args.first().copied() else {
        return Ok(JsValue::undefined());
    };
    // CreateAsyncFromSyncDisposeMethod discards the sync return value (even a Promise).
    let _ = vm.call_value(method, this, &[])?;
    Ok(JsValue::undefined())
}

fn get_dispose_method(vm: &mut Vm, val: JsValue, async_hint: bool) -> EcmaResult<JsValue> {
    if async_hint && let Some(async_key) = well_known_symbol_key(vm, "asyncDispose") {
        let method = vm.get_property(val, &async_key)?;
        if !method.is_undefined() && !method.is_null() {
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.asyncDispose is not a function".into(),
                ));
            }
            return Ok(method);
        }
    }
    let Some(sync_key) = well_known_symbol_key(vm, "dispose") else {
        return Err(EcmaError::TypeError(
            "Object is not disposable (Symbol.dispose missing)".into(),
        ));
    };
    let method = vm.get_property(val, &sync_key)?;
    if method.is_undefined() || method.is_null() || !Vm::is_callable_value(method) {
        return Err(EcmaError::TypeError(
            "Object is not disposable (Symbol.dispose is not a function)".into(),
        ));
    }
    if async_hint {
        let root_mark = vm.save_roots();
        vm.push_root(val);
        vm.push_root(method);
        let res = (|| -> EcmaResult<JsValue> {
            let target = vm.alloc_builtin(async_from_sync_dispose)?;
            vm.push_root(target);
            let wrapped_id = vm.alloc_native(NativeCallable::Bound {
                target,
                this_arg: val,
                bound_args: vec![method],
            })?;
            Ok(JsValue::from_handle(
                vm.heap.alloc(HeapObject::NativeFn(wrapped_id))?,
            ))
        })();
        vm.restore_roots(root_mark);
        return res;
    }
    Ok(method)
}

fn alloc_sync_stack(
    vm: &mut Vm,
    proto: Handle,
    stack: Vec<(JsValue, JsValue, bool)>,
) -> EcmaResult<Handle> {
    let h = vm.heap.alloc_object(Some(proto))?;
    if let Some(mut o) = vm.heap.obj_mut(h) {
        o.replace_host_data(Some(Box::new(DisposableStackData {
            disposed: false,
            stack,
        })));
    }
    Ok(h)
}

fn alloc_async_stack(
    vm: &mut Vm,
    proto: Handle,
    stack: Vec<(JsValue, JsValue, bool)>,
    needs_await: bool,
) -> EcmaResult<Handle> {
    let h = vm.heap.alloc_object(Some(proto))?;
    if let Some(mut o) = vm.heap.obj_mut(h) {
        o.replace_host_data(Some(Box::new(AsyncDisposableStackData {
            disposed: false,
            needs_await,
            stack,
        })));
    }
    Ok(h)
}

/// Installs `DisposableStack` and `AsyncDisposableStack` onto `vm`.
pub(crate) fn install(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    install_disposable_stack(vm, object_proto)?;
    install_async_disposable_stack(vm, object_proto)?;
    Ok(())
}

/// Installs `%AsyncIteratorPrototype%[Symbol.asyncDispose]`.
pub(crate) fn install_async_iterator_dispose(
    vm: &mut Vm,
    async_gen_proto: Handle,
) -> EcmaResult<()> {
    let Some(async_iter_proto) = (match vm.heap.obj(async_gen_proto) {
        Some(o) => o.proto(),
        _ => None,
    }) else {
        return Ok(());
    };
    let Some(sym_key) = well_known_symbol_key(vm, "asyncDispose") else {
        return Ok(());
    };
    let method = vm.alloc_builtin(async_iterator_async_dispose)?;
    if let Some(h) = method.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
        let ro_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm.heap.define_property(
            bag,
            "length",
            JsValue::from_int(0),
            ro_desc,
            &mut vm.shapes,
        )?;
        let name_val = vm.heap.alloc_string("[Symbol.asyncDispose]")?;
        let _ = vm
            .heap
            .define_property(bag, "name", name_val, ro_desc, &mut vm.shapes)?;
    }
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(async_iter_proto, &sym_key, method, desc, &mut vm.shapes)?;
    Ok(())
}

fn async_iterator_async_dispose_unwrap(
    _vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    Ok(JsValue::undefined())
}

fn async_iterator_async_dispose(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let ret_val = match vm.get_property(this, "return") {
        Ok(v) => v,
        Err(e) => {
            let reason = ecma_error_to_js_value(vm, e)?;
            return alloc_promise_settled(vm, PromiseState::Rejected(reason));
        }
    };
    if ret_val.is_nullish() {
        return alloc_promise_settled(vm, PromiseState::Fulfilled(JsValue::undefined()));
    }
    if !Vm::is_callable_value(ret_val) {
        let reason =
            ecma_error_to_js_value(vm, EcmaError::TypeError("return is not a function".into()))?;
        return alloc_promise_settled(vm, PromiseState::Rejected(reason));
    }
    let result = match vm.call_value(ret_val, this, &[]) {
        Ok(v) => v,
        Err(e) => {
            let reason = ecma_error_to_js_value(vm, e)?;
            return alloc_promise_settled(vm, PromiseState::Rejected(reason));
        }
    };
    if let Some(rh) = result.as_handle()
        && let Some(p) = vm.heap.promise(rh)
    {
        return match p.state {
            PromiseState::Rejected(reason) => {
                alloc_promise_settled(vm, PromiseState::Rejected(reason))
            }
            PromiseState::Fulfilled(_) => {
                alloc_promise_settled(vm, PromiseState::Fulfilled(JsValue::undefined()))
            }
            PromiseState::Pending => {
                let root_mark = vm.save_roots();
                vm.push_root(result);
                let unwrap_fn = match vm.alloc_builtin(async_iterator_async_dispose_unwrap) {
                    Ok(f) => f,
                    Err(e) => {
                        vm.restore_roots(root_mark);
                        return Err(e);
                    }
                };
                vm.push_root(unwrap_fn);
                let then_fn = match vm.get_property(result, "then") {
                    Ok(v) => v,
                    Err(e) => {
                        vm.restore_roots(root_mark);
                        let reason = ecma_error_to_js_value(vm, e)?;
                        return alloc_promise_settled(vm, PromiseState::Rejected(reason));
                    }
                };
                let res = vm.call_value(then_fn, result, &[unwrap_fn]);
                vm.restore_roots(root_mark);
                match res {
                    Ok(p) => Ok(p),
                    Err(e) => {
                        let reason = ecma_error_to_js_value(vm, e)?;
                        alloc_promise_settled(vm, PromiseState::Rejected(reason))
                    }
                }
            }
        };
    }
    alloc_promise_settled(vm, PromiseState::Fulfilled(JsValue::undefined()))
}

// ---------------------------------------------------------------------------
// DisposableStack
// ---------------------------------------------------------------------------

fn install_disposable_stack(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.heap.mark_as_prototype(proto);

    attach_getter(vm, proto, "disposed", ds_get_disposed)?;
    let _ = attach_method(vm, proto, "use", ds_use, 1)?;
    let _ = attach_method(vm, proto, "adopt", ds_adopt, 2)?;
    let _ = attach_method(vm, proto, "defer", ds_defer, 1)?;
    let dispose_fn = attach_method(vm, proto, "dispose", ds_dispose, 0)?;
    let _ = attach_method(vm, proto, "move", ds_move, 0)?;

    if let Some(sym_dispose_key) = well_known_symbol_key(vm, "dispose") {
        let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ =
            vm.heap
                .define_property(proto, &sym_dispose_key, dispose_fn, desc, &mut vm.shapes)?;
    }
    set_to_string_tag(vm, proto, "DisposableStack")?;

    let id = vm.alloc_native_id(NativeCallable::BuiltinCtor {
        ctor: ds_ctor,
        prototype: proto,
    });
    vm.cur_realm
        .named_protos
        .insert("DisposableStack".into(), proto);
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    attach_proto_and_ctor(vm, ctor_handle, proto, "DisposableStack", 0)?;
    vm.cur_realm
        .globals
        .insert("DisposableStack".into(), JsValue::from_handle(ctor_handle));
    Ok(())
}

fn ds_ctor(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Constructor DisposableStack requires 'new'".into(),
        ));
    };
    if this == vm.cur_realm.global_this {
        return Err(EcmaError::TypeError(
            "Constructor DisposableStack requires 'new'".into(),
        ));
    }
    if let Some(mut o) = vm.heap.obj_mut(h) {
        if o.has_host_data() {
            return Err(EcmaError::TypeError(
                "Constructor DisposableStack requires 'new'".into(),
            ));
        }
        o.replace_host_data(Some(Box::new(DisposableStackData {
            disposed: false,
            stack: Vec::new(),
        })));
    }
    Ok(this)
}

fn ds_get_disposed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_sync_stack_handle(vm, this)?;
    Ok(JsValue::from_bool(is_sync_disposed(vm, h)))
}

fn ds_use(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_sync_stack_handle(vm, this)?;
    if is_sync_disposed(vm, h) {
        return Err(EcmaError::ReferenceError(
            "DisposableStack has already been disposed".into(),
        ));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if val.is_null() || val.is_undefined() {
        return Ok(val);
    }
    if !is_object_value(val) {
        return Err(EcmaError::TypeError(
            "DisposableStack.prototype.use requires an object, null, or undefined".into(),
        ));
    }
    let method = get_dispose_method(vm, val, false)?;
    if let Some(mut o) = vm.heap.obj_mut(h)
        && let Some(data) = o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<DisposableStackData>())
    {
        data.stack.push((val, method, false));
    }
    Ok(val)
}

fn ds_adopt(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_sync_stack_handle(vm, this)?;
    if is_sync_disposed(vm, h) {
        return Err(EcmaError::ReferenceError(
            "DisposableStack has already been disposed".into(),
        ));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let on_dispose = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(on_dispose) {
        return Err(EcmaError::TypeError(
            "DisposableStack.prototype.adopt requires a callable onDispose".into(),
        ));
    }
    if let Some(mut o) = vm.heap.obj_mut(h)
        && let Some(data) = o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<DisposableStackData>())
    {
        data.stack.push((val, on_dispose, true));
    }
    Ok(val)
}

fn ds_defer(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_sync_stack_handle(vm, this)?;
    if is_sync_disposed(vm, h) {
        return Err(EcmaError::ReferenceError(
            "DisposableStack has already been disposed".into(),
        ));
    }
    let on_dispose = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(on_dispose) {
        return Err(EcmaError::TypeError(
            "DisposableStack.prototype.defer requires a callable onDispose".into(),
        ));
    }
    if let Some(mut o) = vm.heap.obj_mut(h)
        && let Some(data) = o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<DisposableStackData>())
    {
        data.stack.push((JsValue::undefined(), on_dispose, false));
    }
    Ok(JsValue::undefined())
}

fn ds_dispose(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_sync_stack_handle(vm, this)?;
    let entries = match vm.heap.obj_mut(h) {
        Some(mut o) => match o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<DisposableStackData>())
        {
            Some(data) => {
                if data.disposed {
                    return Ok(JsValue::undefined());
                }
                data.disposed = true;
                std::mem::take(&mut data.stack)
            }
            None => return Ok(JsValue::undefined()),
        },
        _ => return Ok(JsValue::undefined()),
    };
    let root_mark = vm.save_roots();
    for &(val, method, _) in &entries {
        vm.push_root(val);
        vm.push_root(method);
    }
    let mut current_error: Option<JsValue> = None;
    for (val, method, is_adopt) in entries.into_iter().rev() {
        let res = if is_adopt {
            vm.call_value(method, JsValue::undefined(), &[val])
        } else {
            vm.call_value(method, val, &[])
        };
        if let Err(err) = res {
            if let Err(e) = record_dispose_error(vm, err, &mut current_error) {
                vm.restore_roots(root_mark);
                return Err(e);
            }
            if let Some(err_val) = current_error {
                vm.push_root(err_val);
            }
        }
    }
    vm.restore_roots(root_mark);
    if let Some(err_val) = current_error {
        vm.pending_exception = Some(err_val);
        let msg = vm.format_value(err_val);
        return Err(EcmaError::Thrown(msg));
    }
    Ok(JsValue::undefined())
}

fn ds_move(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_sync_stack_handle(vm, this)?;
    let entries = match vm.heap.obj_mut(h) {
        Some(mut o) => match o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<DisposableStackData>())
        {
            Some(data) => {
                if data.disposed {
                    return Err(EcmaError::ReferenceError(
                        "DisposableStack has already been disposed".into(),
                    ));
                }
                data.disposed = true;
                std::mem::take(&mut data.stack)
            }
            None => {
                return Err(EcmaError::TypeError(
                    "Method called on incompatible receiver".into(),
                ));
            }
        },
        _ => {
            return Err(EcmaError::TypeError(
                "Method called on incompatible receiver".into(),
            ));
        }
    };
    let root_mark = vm.save_roots();
    for &(val, method, _) in &entries {
        vm.push_root(val);
        vm.push_root(method);
    }
    let ctor = vm
        .cur_realm
        .globals
        .get("DisposableStack")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let res = (|| -> EcmaResult<JsValue> {
        let proto = vm
            .get_property(ctor, "prototype")?
            .as_handle()
            .unwrap_or_else(|| vm.cur_realm.object_proto.unwrap_or(h));
        let new_h = alloc_sync_stack(vm, proto, entries)?;
        Ok(JsValue::from_handle(new_h))
    })();
    vm.restore_roots(root_mark);
    res
}

// ---------------------------------------------------------------------------
// AsyncDisposableStack
// ---------------------------------------------------------------------------

fn install_async_disposable_stack(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let proto = vm.heap.alloc_object(Some(object_proto))?;
    vm.heap.mark_as_prototype(proto);

    attach_getter(vm, proto, "disposed", ads_get_disposed)?;
    let _ = attach_method(vm, proto, "use", ads_use, 1)?;
    let _ = attach_method(vm, proto, "adopt", ads_adopt, 2)?;
    let _ = attach_method(vm, proto, "defer", ads_defer, 1)?;
    let dispose_fn = attach_method(vm, proto, "disposeAsync", ads_dispose_async, 0)?;
    let _ = attach_method(vm, proto, "move", ads_move, 0)?;

    if let Some(sym_async_dispose_key) = well_known_symbol_key(vm, "asyncDispose") {
        let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ = vm.heap.define_property(
            proto,
            &sym_async_dispose_key,
            dispose_fn,
            desc,
            &mut vm.shapes,
        )?;
    }
    set_to_string_tag(vm, proto, "AsyncDisposableStack")?;

    let id = vm.alloc_native_id(NativeCallable::BuiltinCtor {
        ctor: ads_ctor,
        prototype: proto,
    });
    vm.cur_realm
        .named_protos
        .insert("AsyncDisposableStack".into(), proto);
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    attach_proto_and_ctor(vm, ctor_handle, proto, "AsyncDisposableStack", 0)?;
    vm.cur_realm.globals.insert(
        "AsyncDisposableStack".into(),
        JsValue::from_handle(ctor_handle),
    );
    Ok(())
}

fn ads_ctor(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Constructor AsyncDisposableStack requires 'new'".into(),
        ));
    };
    if this == vm.cur_realm.global_this {
        return Err(EcmaError::TypeError(
            "Constructor AsyncDisposableStack requires 'new'".into(),
        ));
    }
    if let Some(mut o) = vm.heap.obj_mut(h) {
        if o.has_host_data() {
            return Err(EcmaError::TypeError(
                "Constructor AsyncDisposableStack requires 'new'".into(),
            ));
        }
        o.replace_host_data(Some(Box::new(AsyncDisposableStackData {
            disposed: false,
            needs_await: false,
            stack: Vec::new(),
        })));
    }
    Ok(this)
}

fn ads_get_disposed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_async_stack_handle(vm, this)?;
    Ok(JsValue::from_bool(is_async_disposed(vm, h)))
}

fn ads_use(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_async_stack_handle(vm, this)?;
    if is_async_disposed(vm, h) {
        return Err(EcmaError::ReferenceError(
            "AsyncDisposableStack has already been disposed".into(),
        ));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if val.is_null() || val.is_undefined() {
        if let Some(mut o) = vm.heap.obj_mut(h)
            && let Some(data) = o
                .host_data_mut()
                .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposableStackData>())
        {
            data.needs_await = true;
        }
        return Ok(val);
    }
    if !is_object_value(val) {
        return Err(EcmaError::TypeError(
            "AsyncDisposableStack.prototype.use requires an object, null, or undefined".into(),
        ));
    }
    let method = get_dispose_method(vm, val, true)?;
    if let Some(mut o) = vm.heap.obj_mut(h)
        && let Some(data) = o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposableStackData>())
    {
        data.stack.push((val, method, false));
    }
    Ok(val)
}

fn ads_adopt(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_async_stack_handle(vm, this)?;
    if is_async_disposed(vm, h) {
        return Err(EcmaError::ReferenceError(
            "AsyncDisposableStack has already been disposed".into(),
        ));
    }
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let on_dispose = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(on_dispose) {
        return Err(EcmaError::TypeError(
            "AsyncDisposableStack.prototype.adopt requires a callable onDispose".into(),
        ));
    }
    if let Some(mut o) = vm.heap.obj_mut(h)
        && let Some(data) = o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposableStackData>())
    {
        data.stack.push((val, on_dispose, true));
    }
    Ok(val)
}

fn ads_defer(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_async_stack_handle(vm, this)?;
    if is_async_disposed(vm, h) {
        return Err(EcmaError::ReferenceError(
            "AsyncDisposableStack has already been disposed".into(),
        ));
    }
    let on_dispose = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(on_dispose) {
        return Err(EcmaError::TypeError(
            "AsyncDisposableStack.prototype.defer requires a callable onDispose".into(),
        ));
    }
    if let Some(mut o) = vm.heap.obj_mut(h)
        && let Some(data) = o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposableStackData>())
    {
        data.stack.push((JsValue::undefined(), on_dispose, false));
    }
    Ok(JsValue::undefined())
}

struct AsyncDisposeState {
    result_promise: Handle,
    current_error: Option<JsValue>,
    remaining: Vec<(JsValue, JsValue, bool)>,
}

impl HostData for AsyncDisposeState {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn trace(&self, visitor: &mut dyn FnMut(JsValue)) {
        visitor(JsValue::from_handle(self.result_promise));
        if let Some(err) = self.current_error {
            visitor(err);
        }
        for &(val, method, _) in &self.remaining {
            visitor(val);
            visitor(method);
        }
    }
}

fn dispose_async_attach(vm: &mut Vm, promise: Handle, state_h: Handle) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(promise));
    vm.push_root(JsValue::from_handle(state_h));
    let res = (|| -> EcmaResult<()> {
        let target = vm.alloc_builtin(dispose_async_step)?;
        vm.push_root(target);
        let on_fulfilled_id = vm.alloc_native(NativeCallable::Bound {
            target,
            this_arg: JsValue::from_handle(state_h),
            bound_args: vec![JsValue::from_bool(false)],
        })?;
        let on_fulfilled =
            JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(on_fulfilled_id))?);
        vm.push_root(on_fulfilled);
        let on_rejected_id = vm.alloc_native(NativeCallable::Bound {
            target,
            this_arg: JsValue::from_handle(state_h),
            bound_args: vec![JsValue::from_bool(true)],
        })?;
        let on_rejected =
            JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(on_rejected_id))?);
        vm.push_root(on_rejected);
        let dummy = vm.heap.alloc_promise()?;
        vm.promise_react(
            promise,
            PromiseReaction::Then {
                result_promise: dummy,
                on_fulfilled: Some(on_fulfilled),
                on_rejected: Some(on_rejected),
                realm: vm.current_realm,
            },
        );
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res
}

fn dispose_async_step(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(state_h) = this.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let is_reject = args
        .first()
        .copied()
        .is_some_and(|v| v.as_bool() == Some(true));
    let settled_val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (result_promise, mut current_error, mut remaining) = match vm.heap.obj_mut(state_h) {
        Some(mut o) => match o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposeState>())
        {
            Some(state) => (
                state.result_promise,
                state.current_error.take(),
                std::mem::take(&mut state.remaining),
            ),
            None => return Ok(JsValue::undefined()),
        },
        None => return Ok(JsValue::undefined()),
    };
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(state_h));
    vm.push_root(JsValue::from_handle(result_promise));
    if let Some(err) = current_error {
        vm.push_root(err);
    }
    for &(val, method, _) in &remaining {
        vm.push_root(val);
        vm.push_root(method);
    }
    let res = (|| -> EcmaResult<JsValue> {
        if is_reject {
            current_error = match current_error.take() {
                None => Some(settled_val),
                Some(prev) => Some(alloc_suppressed_error(vm, settled_val, prev)?),
            };
            if let Some(err_val) = current_error {
                vm.push_root(err_val);
            }
        }
        while let Some((val, method, is_adopt)) = remaining.pop() {
            let res = if is_adopt {
                vm.call_value(method, JsValue::undefined(), &[val])
            } else {
                vm.call_value(method, val, &[])
            };
            match res {
                Ok(ret) => {
                    if let Some(rh) = ret.as_handle()
                        && let Some(p) = vm.heap.promise(rh)
                    {
                        match p.state {
                            PromiseState::Pending => {
                                if let Some(mut o) = vm.heap.obj_mut(state_h)
                                    && let Some(state) = o.host_data_mut().and_then(|d| {
                                        d.as_any_mut().downcast_mut::<AsyncDisposeState>()
                                    })
                                {
                                    state.current_error = current_error;
                                    state.remaining = remaining;
                                }
                                dispose_async_attach(vm, rh, state_h)?;
                                return Ok(JsValue::undefined());
                            }
                            PromiseState::Rejected(reason) => {
                                current_error = match current_error.take() {
                                    None => Some(reason),
                                    Some(prev) => Some(alloc_suppressed_error(vm, reason, prev)?),
                                };
                                if let Some(err_val) = current_error {
                                    vm.push_root(err_val);
                                }
                            }
                            PromiseState::Fulfilled(_) => {}
                        }
                    }
                }
                Err(err) => {
                    record_dispose_error(vm, err, &mut current_error)?;
                    if let Some(err_val) = current_error {
                        vm.push_root(err_val);
                    }
                }
            }
        }
        if let Some(err_val) = current_error {
            vm.reject_promise(result_promise, err_val);
        } else {
            vm.fulfill_promise(result_promise, JsValue::undefined());
        }
        Ok(JsValue::undefined())
    })();
    vm.restore_roots(root_mark);
    res
}

fn ads_dispose_async(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = match get_async_stack_handle(vm, this) {
        Ok(h) => h,
        Err(err) => {
            let reason = ecma_error_to_js_value(vm, err)?;
            return alloc_promise_settled(vm, PromiseState::Rejected(reason));
        }
    };
    let (mut remaining, needs_await) = match vm.heap.obj_mut(h) {
        Some(mut o) => match o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposableStackData>())
        {
            Some(data) => {
                if data.disposed {
                    return alloc_promise_settled(
                        vm,
                        PromiseState::Fulfilled(JsValue::undefined()),
                    );
                }
                data.disposed = true;
                let na = std::mem::take(&mut data.needs_await);
                (std::mem::take(&mut data.stack), na)
            }
            None => {
                return alloc_promise_settled(vm, PromiseState::Fulfilled(JsValue::undefined()));
            }
        },
        _ => {
            return alloc_promise_settled(vm, PromiseState::Fulfilled(JsValue::undefined()));
        }
    };
    let root_mark = vm.save_roots();
    for &(val, method, _) in &remaining {
        vm.push_root(val);
        vm.push_root(method);
    }
    let mut current_error: Option<JsValue> = None;
    let mut has_awaited = false;
    let res = (|| -> EcmaResult<JsValue> {
        while let Some((val, method, is_adopt)) = remaining.pop() {
            let res = if is_adopt {
                vm.call_value(method, JsValue::undefined(), &[val])
            } else {
                vm.call_value(method, val, &[])
            };
            match res {
                Ok(ret) => {
                    if let Some(rh) = ret.as_handle()
                        && let Some(p) = vm.heap.promise(rh)
                    {
                        has_awaited = true;
                        match p.state {
                            PromiseState::Pending => {
                                vm.push_root(JsValue::from_handle(rh));
                                let result_promise = vm.heap.alloc_promise()?;
                                vm.push_root(JsValue::from_handle(result_promise));
                                let state_h = vm.heap.alloc_object(None)?;
                                if let Some(mut o) = vm.heap.obj_mut(state_h) {
                                    o.replace_host_data(Some(Box::new(AsyncDisposeState {
                                        result_promise,
                                        current_error,
                                        remaining,
                                    })));
                                }
                                dispose_async_attach(vm, rh, state_h)?;
                                return Ok(JsValue::from_handle(result_promise));
                            }
                            PromiseState::Rejected(reason) => {
                                current_error = match current_error.take() {
                                    None => Some(reason),
                                    Some(prev) => Some(alloc_suppressed_error(vm, reason, prev)?),
                                };
                                if let Some(err_val) = current_error {
                                    vm.push_root(err_val);
                                }
                            }
                            PromiseState::Fulfilled(_) => {}
                        }
                    }
                }
                Err(err) => {
                    record_dispose_error(vm, err, &mut current_error)?;
                    if let Some(err_val) = current_error {
                        vm.push_root(err_val);
                    }
                }
            }
        }
        if needs_await && !has_awaited {
            match current_error {
                Some(err_val) => alloc_promise_settled_deferred(vm, err_val, false),
                None => alloc_promise_settled_deferred(vm, JsValue::undefined(), true),
            }
        } else if let Some(err_val) = current_error {
            alloc_promise_settled(vm, PromiseState::Rejected(err_val))
        } else {
            alloc_promise_settled(vm, PromiseState::Fulfilled(JsValue::undefined()))
        }
    })();
    vm.restore_roots(root_mark);
    res
}

fn ads_move(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = get_async_stack_handle(vm, this)?;
    let (entries, needs_await) = match vm.heap.obj_mut(h) {
        Some(mut o) => match o
            .host_data_mut()
            .and_then(|d| d.as_any_mut().downcast_mut::<AsyncDisposableStackData>())
        {
            Some(data) => {
                if data.disposed {
                    return Err(EcmaError::ReferenceError(
                        "AsyncDisposableStack has already been disposed".into(),
                    ));
                }
                data.disposed = true;
                let na = std::mem::take(&mut data.needs_await);
                (std::mem::take(&mut data.stack), na)
            }
            None => {
                return Err(EcmaError::TypeError(
                    "Method called on incompatible receiver".into(),
                ));
            }
        },
        _ => {
            return Err(EcmaError::TypeError(
                "Method called on incompatible receiver".into(),
            ));
        }
    };
    let root_mark = vm.save_roots();
    for &(val, method, _) in &entries {
        vm.push_root(val);
        vm.push_root(method);
    }
    let ctor = vm
        .cur_realm
        .globals
        .get("AsyncDisposableStack")
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let res = (|| -> EcmaResult<JsValue> {
        let proto = vm
            .get_property(ctor, "prototype")?
            .as_handle()
            .unwrap_or_else(|| vm.cur_realm.object_proto.unwrap_or(h));
        let new_h = alloc_async_stack(vm, proto, entries, needs_await)?;
        Ok(JsValue::from_handle(new_h))
    })();
    vm.restore_roots(root_mark);
    res
}
