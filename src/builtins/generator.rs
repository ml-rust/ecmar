//! Generator and async generator prototype methods (`.next`, `.return`, `.throw`).

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{GeneratorState, HeapObject, PromiseState};
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

fn define_method(
    vm: &mut Vm,
    proto: Handle,
    name: &str,
    len: f64,
    func: crate::vm::BuiltinFn,
) -> EcmaResult<()> {
    let method = vm.alloc_builtin(func)?;
    if let Some(h) = method.as_handle() {
        let bag = vm.resolve_prop_target(h)?;
        let meta_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let len_val = JsValue::from_f64(len);
        let _ = vm
            .heap
            .define_property(bag, "length", len_val, meta_desc, &mut vm.shapes)?;
        let name_val = vm.heap.alloc_string(name)?;
        let _ = vm
            .heap
            .define_property(bag, "name", name_val, meta_desc, &mut vm.shapes)?;
    }
    let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
    let _ = vm
        .heap
        .define_property(proto, name, method, desc, &mut vm.shapes)?;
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
        let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
        let _ = vm
            .heap
            .define_property(proto, &key, val, desc, &mut vm.shapes)?;
    }
    Ok(())
}

/// Installs methods on `Generator.prototype` and `AsyncGenerator.prototype`.
pub(crate) fn install(vm: &mut Vm, gen_proto: Handle, async_gen_proto: Handle) -> EcmaResult<()> {
    let ro_desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));

    define_method(vm, gen_proto, "next", 1.0, gen_next)?;
    define_method(vm, gen_proto, "return", 1.0, gen_return)?;
    define_method(vm, gen_proto, "throw", 1.0, gen_throw)?;
    set_to_string_tag(vm, gen_proto, "Generator")?;

    let gen_fn_proto = vm.heap.alloc_object(vm.function_proto)?;
    vm.heap.mark_as_prototype(gen_fn_proto);
    vm.generator_fn_proto = Some(gen_fn_proto);
    let _ = vm.heap.define_property(
        gen_fn_proto,
        "prototype",
        JsValue::from_handle(gen_proto),
        ro_desc,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        gen_proto,
        "constructor",
        JsValue::from_handle(gen_fn_proto),
        ro_desc,
        &mut vm.shapes,
    )?;
    set_to_string_tag(vm, gen_fn_proto, "GeneratorFunction")?;

    define_method(vm, async_gen_proto, "next", 1.0, gen_next)?;
    define_method(vm, async_gen_proto, "return", 1.0, gen_return)?;
    define_method(vm, async_gen_proto, "throw", 1.0, gen_throw)?;
    set_to_string_tag(vm, async_gen_proto, "AsyncGenerator")?;

    let async_iter_proto = vm.heap.alloc_object(vm.object_proto)?;
    vm.heap.mark_as_prototype(async_iter_proto);
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(async_iter_sym) = vm.get_property(sym_ctor, "asyncIterator")
        && async_iter_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(async_iter_sym).into_owned();
        let method = vm.alloc_builtin(async_iterator_this)?;
        if let Some(h) = method.as_handle() {
            let bag = vm.resolve_prop_target(h)?;
            let _ = vm.heap.define_property(
                bag,
                "length",
                JsValue::from_int(0),
                ro_desc,
                &mut vm.shapes,
            )?;
            let name_val = vm.heap.alloc_string("[Symbol.asyncIterator]")?;
            let _ = vm
                .heap
                .define_property(bag, "name", name_val, ro_desc, &mut vm.shapes)?;
        }
        let desc = PropertyDescriptor::data(PropertyAttributes::new(true, false, true));
        let _ = vm
            .heap
            .define_property(async_iter_proto, &key, method, desc, &mut vm.shapes)?;
    }
    if let Some(HeapObject::Object(o)) = vm.heap.get_mut(async_gen_proto) {
        o.proto = Some(async_iter_proto);
    }

    let async_gen_fn_proto = vm.heap.alloc_object(vm.function_proto)?;
    vm.heap.mark_as_prototype(async_gen_fn_proto);
    vm.async_generator_fn_proto = Some(async_gen_fn_proto);
    let _ = vm.heap.define_property(
        async_gen_fn_proto,
        "prototype",
        JsValue::from_handle(async_gen_proto),
        ro_desc,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        async_gen_proto,
        "constructor",
        JsValue::from_handle(async_gen_fn_proto),
        ro_desc,
        &mut vm.shapes,
    )?;
    set_to_string_tag(vm, async_gen_fn_proto, "AsyncGeneratorFunction")?;
    Ok(())
}

fn async_iterator_this(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

/// Allocates a standard `{ value, done }` iterator result object.
pub(crate) fn make_iter_result(vm: &mut Vm, value: JsValue, done: bool) -> EcmaResult<JsValue> {
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let _ = vm.heap.set_property(obj, "value", value, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(obj, "done", JsValue::from_bool(done), &mut vm.shapes)?;
    Ok(JsValue::from_handle(obj))
}

fn require_generator(this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Generator receiver".into()));
    };
    if h.kind() != HeapKind::Generator {
        return Err(EcmaError::TypeError("Expected Generator receiver".into()));
    }
    Ok(h)
}

fn require_not_executing(vm: &Vm, gen_h: Handle) -> EcmaResult<bool> {
    match vm.heap.get(gen_h) {
        Some(HeapObject::Generator(g)) => {
            if g.state == GeneratorState::Executing {
                return Err(EcmaError::TypeError(
                    "Generator is already executing".into(),
                ));
            }
            Ok(g.is_async)
        }
        _ => Err(EcmaError::TypeError("Expected Generator receiver".into())),
    }
}

fn gen_next(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let is_async = require_not_executing(vm, gen_h)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let res = vm.resume_generator(gen_h, arg, None)?;
    if !is_async {
        return Ok(res);
    }
    unwrap_async_gen_result(vm, gen_h, res)
}

fn gen_return(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let is_async = require_not_executing(vm, gen_h)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let res = vm.resume_generator_return(gen_h, arg)?;
    if !is_async {
        return Ok(res);
    }
    unwrap_async_gen_result(vm, gen_h, res)
}

fn gen_throw(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let is_async = require_not_executing(vm, gen_h)?;
    let err_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let res = vm.resume_generator(gen_h, JsValue::undefined(), Some(err_val))?;
    if !is_async {
        return Ok(res);
    }
    unwrap_async_gen_result(vm, gen_h, res)
}

/// Awaits yielded promises/thenables before settling an async generator step promise
/// (ES2024 §27.6.3.8 `AsyncGeneratorYield`).
fn unwrap_async_gen_result(vm: &mut Vm, gen_h: Handle, res: JsValue) -> EcmaResult<JsValue> {
    let Some(p_h) = res.as_handle().filter(|h| h.kind() == HeapKind::Promise) else {
        return Ok(res);
    };
    let state = match vm.heap.get(p_h) {
        Some(HeapObject::Promise(p)) => p.state.clone(),
        _ => return Ok(res),
    };
    match state {
        PromiseState::Rejected(_) => Ok(res),
        PromiseState::Fulfilled(step) => {
            if let Some(unwrapped) = try_unwrap_async_gen_step(vm, gen_h, step)? {
                Ok(unwrapped)
            } else {
                Ok(res)
            }
        }
        PromiseState::Pending => {
            let on_step = vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, args| {
                    let step = args.first().copied().unwrap_or_else(JsValue::undefined);
                    if let Some(unwrapped) = try_unwrap_async_gen_step(vm, gen_h, step)? {
                        Ok(unwrapped)
                    } else {
                        Ok(step)
                    }
                }),
                &[JsValue::from_handle(gen_h)],
            )?;
            vm.promise_then(p_h, Some(on_step), None)
        }
    }
}

/// Returns `Some(promise)` if `step.value` is a promise or thenable that must be awaited,
/// or `None` if `step` can settle as-is.
fn try_unwrap_async_gen_step(
    vm: &mut Vm,
    gen_h: Handle,
    step: JsValue,
) -> EcmaResult<Option<JsValue>> {
    let Some(step_h) = step.as_handle() else {
        return Ok(None);
    };
    if !matches!(step_h.kind(), HeapKind::Object | HeapKind::Proxy) {
        return Ok(None);
    }
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(step);
    let inner_res = (|| -> EcmaResult<Option<JsValue>> {
        let value = vm.get_property(step, "value")?;
        vm.push_root(value);
        let done_val = vm.get_property(step, "done")?;
        let done = done_val.as_bool().unwrap_or(false);
        let Some(inner_p) = wrap_awaited_value(vm, value)? else {
            return Ok(None);
        };
        vm.push_root(JsValue::from_handle(inner_p));
        let on_val = vm.alloc_host_method(Box::new(move |vm, _this, vargs| {
            let v = vargs.first().copied().unwrap_or_else(JsValue::undefined);
            make_iter_result(vm, v, done)
        }))?;
        let on_rej = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                let res = vm.resume_generator(gen_h, JsValue::undefined(), Some(reason))?;
                unwrap_async_gen_result(vm, gen_h, res)
            }),
            &[JsValue::from_handle(gen_h)],
        )?;
        Ok(Some(vm.promise_then(
            inner_p,
            Some(on_val),
            Some(on_rej),
        )?))
    })();
    vm.restore_roots(root_mark);
    inner_res
}

/// Returns `Some(promise_handle)` if `value` is a `Promise` or a thenable with a callable
/// `.then` method (returning a rejected promise if reading `.then` throws).
fn wrap_awaited_value(vm: &mut Vm, value: JsValue) -> EcmaResult<Option<Handle>> {
    let Some(h) = value.as_handle() else {
        return Ok(None);
    };
    if h.kind() == HeapKind::Promise {
        return Ok(Some(h));
    }
    if matches!(
        h.kind(),
        HeapKind::Object | HeapKind::Function | HeapKind::Proxy
    ) {
        let root_mark = vm.save_roots();
        vm.push_root(value);
        let then_res = vm.get_property(value, "then");
        vm.restore_roots(root_mark);
        match then_res {
            Ok(then_val) if Vm::is_callable_value(then_val) => {
                let p = vm.heap.alloc_promise()?;
                vm.fulfill_promise(p, value);
                return Ok(Some(p));
            }
            Ok(_) => {}
            Err(err) => {
                let reason = vm
                    .pending_exception
                    .take()
                    .or_else(|| vm.error_to_js_value(&err).ok())
                    .unwrap_or_else(JsValue::undefined);
                let p = vm.heap.alloc_promise()?;
                vm.reject_promise(p, reason);
                return Ok(Some(p));
            }
        }
    }
    Ok(None)
}
