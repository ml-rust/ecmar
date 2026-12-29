//! Generator and async generator prototype methods (`.next`, `.return`, `.throw`).

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{AsyncGenJob, GeneratorState, HeapObject, PromiseReaction, PromiseState};
use crate::property::{PropertyAttributes, PropertyDescriptor};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{NativeCallable, Vm};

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
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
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

    let gen_fn_proto = vm.heap.alloc_object(vm.cur_realm.function_proto)?;
    vm.heap.mark_as_prototype(gen_fn_proto);
    vm.cur_realm.generator_fn_proto = Some(gen_fn_proto);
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
    let gen_fn_ctor_id = vm.alloc_native_id(NativeCallable::BuiltinCtor {
        ctor: crate::builtins::eval_fn::generator_fn_ctor,
        prototype: gen_fn_proto,
    });
    let gen_fn_ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(gen_fn_ctor_id))?);
    if let Some(ctor_h) = gen_fn_ctor.as_handle() {
        let ctor_bag = vm.resolve_prop_target(ctor_h)?;
        let _ = vm.heap.define_property(
            ctor_bag,
            "prototype",
            JsValue::from_handle(gen_fn_proto),
            PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.define_property(
            ctor_bag,
            "length",
            JsValue::from_int(1),
            ro_desc,
            &mut vm.shapes,
        )?;
        let name_val = vm.heap.alloc_string("GeneratorFunction")?;
        let _ = vm
            .heap
            .define_property(ctor_bag, "name", name_val, ro_desc, &mut vm.shapes)?;
    }
    let _ = vm.heap.define_property(
        gen_fn_proto,
        "constructor",
        gen_fn_ctor,
        ro_desc,
        &mut vm.shapes,
    )?;
    set_to_string_tag(vm, gen_fn_proto, "GeneratorFunction")?;

    define_method(vm, async_gen_proto, "next", 1.0, async_gen_next)?;
    define_method(vm, async_gen_proto, "return", 1.0, async_gen_return)?;
    define_method(vm, async_gen_proto, "throw", 1.0, async_gen_throw)?;
    set_to_string_tag(vm, async_gen_proto, "AsyncGenerator")?;

    let async_iter_proto = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
    vm.heap.mark_as_prototype(async_iter_proto);
    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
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
    if let Some(mut o) = vm.heap.obj_mut(async_gen_proto) {
        o.set_proto(Some(async_iter_proto));
    }

    let async_gen_fn_proto = vm.heap.alloc_object(vm.cur_realm.function_proto)?;
    vm.heap.mark_as_prototype(async_gen_fn_proto);
    vm.cur_realm.async_generator_fn_proto = Some(async_gen_fn_proto);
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
    let async_gen_fn_ctor_id = vm.alloc_native_id(NativeCallable::BuiltinCtor {
        ctor: crate::builtins::eval_fn::async_generator_fn_ctor,
        prototype: async_gen_fn_proto,
    });
    let async_gen_fn_ctor =
        JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(async_gen_fn_ctor_id))?);
    if let Some(ctor_h) = async_gen_fn_ctor.as_handle() {
        let ctor_bag = vm.resolve_prop_target(ctor_h)?;
        let _ = vm.heap.define_property(
            ctor_bag,
            "prototype",
            JsValue::from_handle(async_gen_fn_proto),
            PropertyDescriptor::data(PropertyAttributes::new(false, false, false)),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.define_property(
            ctor_bag,
            "length",
            JsValue::from_int(1),
            ro_desc,
            &mut vm.shapes,
        )?;
        let name_val = vm.heap.alloc_string("AsyncGeneratorFunction")?;
        let _ = vm
            .heap
            .define_property(ctor_bag, "name", name_val, ro_desc, &mut vm.shapes)?;
    }
    let _ = vm.heap.define_property(
        async_gen_fn_proto,
        "constructor",
        async_gen_fn_ctor,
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
    let shape = vm.iter_result_shape()?;
    let root_mark = vm.save_roots();
    vm.push_root(value);
    let obj = vm.heap.alloc_object_with_inline(
        vm.cur_realm.object_proto,
        shape,
        &[value, JsValue::from_bool(done)],
    );
    vm.restore_roots(root_mark);
    Ok(JsValue::from_handle(obj?))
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
    match vm.heap.generator(gen_h) {
        Some(g) => {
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

fn reject_with_type_error(vm: &mut Vm, msg: &str) -> EcmaResult<JsValue> {
    let err = vm.error_to_js_value(&EcmaError::TypeError(msg.into()))?;
    let root_mark = vm.save_roots();
    vm.push_root(err);
    let p = vm.heap.alloc_promise();
    vm.restore_roots(root_mark);
    let p = p?;
    vm.reject_promise(p, err);
    Ok(JsValue::from_handle(p))
}

fn require_async_generator(vm: &Vm, this: JsValue) -> Option<Handle> {
    let h = this.as_handle()?;
    match vm.heap.generator(h) {
        Some(g) if g.is_async => Some(h),
        _ => None,
    }
}

const ASYNC_REQ_NEXT: u8 = 0;
const ASYNC_REQ_RETURN: u8 = 1;
const ASYNC_REQ_THROW: u8 = 2;

fn async_gen_exec_step(vm: &mut Vm, gen_h: Handle, kind: u8, arg: JsValue) -> EcmaResult<JsValue> {
    let this = JsValue::from_handle(gen_h);
    let args = [arg];
    match kind {
        ASYNC_REQ_NEXT => gen_next(vm, this, &args),
        ASYNC_REQ_RETURN => gen_return(vm, this, &args),
        _ => gen_throw(vm, this, &args),
    }
}

/// Takes the next queued request, or marks the generator idle.
fn async_gen_pop_request(vm: &mut Vm, gen_h: Handle) -> Option<(u8, JsValue, Handle)> {
    let g = vm.heap.generator_mut(gen_h)?;
    let next = g.requests.pop_front();
    if next.is_none() {
        g.busy = false;
    }
    next
}

/// Runs the next queued request after the running one settled.
pub(crate) fn async_gen_drain_next(vm: &mut Vm, gen_h: Handle) {
    if let Some((kind, arg, next_p)) = async_gen_pop_request(vm, gen_h) {
        async_gen_start_request(vm, gen_h, kind, arg, next_p);
    }
}

/// Runs a request, then every queued request that settles at once. A request that
/// suspends leaves a step link that settles it later.
fn async_gen_start_request(
    vm: &mut Vm,
    gen_h: Handle,
    mut kind: u8,
    mut arg: JsValue,
    mut out_p: Handle,
) {
    loop {
        let root_mark = vm.save_roots();
        vm.push_root(JsValue::from_handle(gen_h));
        vm.push_root(arg);
        vm.push_root(JsValue::from_handle(out_p));
        match async_gen_exec_step(vm, gen_h, kind, arg) {
            Ok(step_val) => {
                vm.push_root(step_val);
                let step_p = step_val
                    .as_handle()
                    .filter(|h| h.kind() == HeapKind::Promise);
                let state = step_p
                    .and_then(|p| vm.heap.promise(p).map(|p| p.state.clone()))
                    .unwrap_or(PromiseState::Fulfilled(step_val));
                match (state, step_p) {
                    (PromiseState::Pending, Some(p)) => {
                        vm.promise_react(
                            p,
                            PromiseReaction::AsyncGen {
                                result: None,
                                generator: gen_h,
                                job: AsyncGenJob::Settle { out: out_p },
                            },
                        );
                        vm.restore_roots(root_mark);
                        return;
                    }
                    (PromiseState::Rejected(reason), _) => {
                        vm.unhandled_rejections.retain(|(h, _)| Some(*h) != step_p);
                        vm.reject_promise(out_p, reason);
                    }
                    (PromiseState::Fulfilled(step), _) => vm.fulfill_promise(out_p, step),
                    (PromiseState::Pending, None) => {}
                }
            }
            Err(err) => {
                let reason = vm
                    .pending_exception
                    .take()
                    .or_else(|| vm.error_to_js_value(&err).ok())
                    .unwrap_or_else(JsValue::undefined);
                vm.reject_promise(out_p, reason);
            }
        }
        vm.restore_roots(root_mark);
        let Some(next) = async_gen_pop_request(vm, gen_h) else {
            return;
        };
        (kind, arg, out_p) = next;
    }
}

fn async_gen_enqueue(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    kind: u8,
) -> EcmaResult<JsValue> {
    let Some(gen_h) = require_async_generator(vm, this) else {
        return reject_with_type_error(vm, "Expected AsyncGenerator receiver");
    };
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let out_p = vm.heap.alloc_promise()?;
    if let Some(g) = vm.heap.generator_mut(gen_h) {
        if g.busy || g.state == GeneratorState::Executing {
            g.requests.push_back((kind, arg, out_p));
            return Ok(JsValue::from_handle(out_p));
        }
        g.busy = true;
    }
    async_gen_start_request(vm, gen_h, kind, arg, out_p);
    Ok(JsValue::from_handle(out_p))
}

fn async_gen_next(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    async_gen_enqueue(vm, this, args, ASYNC_REQ_NEXT)
}

fn async_gen_return(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    async_gen_enqueue(vm, this, args, ASYNC_REQ_RETURN)
}

fn async_gen_throw(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    async_gen_enqueue(vm, this, args, ASYNC_REQ_THROW)
}

pub(crate) fn gen_next(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    require_not_executing(vm, gen_h)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    vm.resume_generator(gen_h, arg, None)
}

fn is_callable(v: JsValue) -> bool {
    v.as_handle().is_some_and(|h| {
        matches!(
            h.kind(),
            HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
        )
    })
}

fn set_gen_state(vm: &mut Vm, gen_h: Handle, state: GeneratorState) {
    if let Some(g) = vm.heap.generator_mut(gen_h) {
        g.state = state;
    }
}

fn get_method(vm: &mut Vm, target: JsValue, prop: &str) -> EcmaResult<Option<JsValue>> {
    let func = vm.get_prop_ic(target, prop, u32::MAX, 0)?;
    if func.is_nullish() {
        return Ok(None);
    }
    if !is_callable(func) {
        return Err(EcmaError::TypeError(format!("{prop} is not a function")));
    }
    Ok(Some(func))
}

fn throw_into_generator(vm: &mut Vm, gen_h: Handle, err: EcmaError) -> EcmaResult<JsValue> {
    set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
    let err_val = match vm.pending_exception.take() {
        Some(v) => v,
        None => vm.error_to_js_value(&err)?,
    };
    vm.resume_generator(gen_h, JsValue::undefined(), Some(err_val))
}

fn gen_return_yield_star(
    vm: &mut Vm,
    gen_h: Handle,
    iter_v: JsValue,
    arg: JsValue,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(iter_v);
    vm.push_root(arg);
    set_gen_state(vm, gen_h, GeneratorState::Executing);
    let res = (|| -> EcmaResult<JsValue> {
        let ret_method = match get_method(vm, iter_v, "return") {
            Ok(Some(m)) => m,
            Ok(None) => {
                set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                return vm.resume_generator_return(gen_h, arg);
            }
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        let inner_res = match vm.call_value(ret_method, iter_v, &[arg]) {
            Ok(v) => v,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        if !Vm::is_js_object(inner_res) {
            return throw_into_generator(
                vm,
                gen_h,
                EcmaError::TypeError("Iterator result is not an object".into()),
            );
        }
        vm.push_root(inner_res);
        let done_val = match vm.get_property(inner_res, "done") {
            Ok(v) => v,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        let done = vm.is_truthy(done_val) && !vm.is_html_dda_value(done_val);
        if done {
            let value = match vm.get_property(inner_res, "value") {
                Ok(v) => v,
                Err(e) => return throw_into_generator(vm, gen_h, e),
            };
            set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
            return vm.resume_generator_return(gen_h, value);
        }
        set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
        Ok(inner_res)
    })();
    vm.restore_roots(root_mark);
    res
}

fn gen_throw_yield_star(
    vm: &mut Vm,
    gen_h: Handle,
    iter_v: JsValue,
    step_reg: u16,
    done_pc: u32,
    err_val: JsValue,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(iter_v);
    vm.push_root(err_val);
    set_gen_state(vm, gen_h, GeneratorState::Executing);
    let res = (|| -> EcmaResult<JsValue> {
        let throw_method = match get_method(vm, iter_v, "throw") {
            Ok(m) => m,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        if let Some(throw_fn) = throw_method {
            let inner_res = match vm.call_value(throw_fn, iter_v, &[err_val]) {
                Ok(v) => v,
                Err(e) => return throw_into_generator(vm, gen_h, e),
            };
            if !Vm::is_js_object(inner_res) {
                return throw_into_generator(
                    vm,
                    gen_h,
                    EcmaError::TypeError("Iterator result is not an object".into()),
                );
            }
            vm.push_root(inner_res);
            let done_val = match vm.get_property(inner_res, "done") {
                Ok(v) => v,
                Err(e) => return throw_into_generator(vm, gen_h, e),
            };
            let done = vm.is_truthy(done_val) && !vm.is_html_dda_value(done_val);
            if done {
                vm.heap.update_generator(gen_h, |g| {
                    let idx = step_reg as usize;
                    if g.regs.len() <= idx {
                        g.regs.resize(idx + 1, JsValue::undefined());
                    }
                    if let Some(slot) = g.regs.get_mut(idx) {
                        *slot = inner_res;
                    }
                    g.ip = done_pc as usize;
                    g.state = GeneratorState::SuspendedYield;
                });
                return vm.resume_generator(gen_h, JsValue::undefined(), None);
            }
            set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
            return Ok(inner_res);
        }
        // ES2024 §15.5.5 step 7.b.iii: no `throw` method — close iterator then throw TypeError.
        if let Err(e) = (|| -> EcmaResult<()> {
            if let Some(ret_fn) = get_method(vm, iter_v, "return")? {
                let close_res = vm.call_value(ret_fn, iter_v, &[])?;
                if !Vm::is_js_object(close_res) {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                }
            }
            Ok(())
        })() {
            return throw_into_generator(vm, gen_h, e);
        }
        throw_into_generator(
            vm,
            gen_h,
            EcmaError::TypeError("The iterator does not provide a 'throw' method.".into()),
        )
    })();
    vm.restore_roots(root_mark);
    res
}

/// Awaits the result of a delegated iterator method, throwing into the generator when the
/// `await` itself fails.
fn await_delegate(
    vm: &mut Vm,
    gen_h: Handle,
    val: JsValue,
    job: AsyncGenJob,
) -> EcmaResult<JsValue> {
    match vm.async_gen_await(val, gen_h, job) {
        Ok(step) => Ok(step),
        Err(e) => throw_into_generator(vm, gen_h, e),
    }
}

fn async_gen_return_yield_star(
    vm: &mut Vm,
    gen_h: Handle,
    iter_v: JsValue,
    arg: JsValue,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(iter_v);
    vm.push_root(arg);
    set_gen_state(vm, gen_h, GeneratorState::Executing);
    let res = (|| -> EcmaResult<JsValue> {
        let ret_method = match get_method(vm, iter_v, "return") {
            Ok(Some(m)) => m,
            // The value is awaited a second time before the generator returns.
            Ok(None) => {
                set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                return await_delegate(vm, gen_h, arg, AsyncGenJob::FinishReturn);
            }
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        let inner_res = match vm.call_value(ret_method, iter_v, &[arg]) {
            Ok(v) => v,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
        await_delegate(vm, gen_h, inner_res, AsyncGenJob::ReturnDelegate)
    })();
    vm.restore_roots(root_mark);
    res
}

fn async_gen_throw_yield_star(
    vm: &mut Vm,
    gen_h: Handle,
    iter_v: JsValue,
    step_reg: u16,
    done_pc: u32,
    err_val: JsValue,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(iter_v);
    vm.push_root(err_val);
    set_gen_state(vm, gen_h, GeneratorState::Executing);
    let res = (|| -> EcmaResult<JsValue> {
        let throw_method = match get_method(vm, iter_v, "throw") {
            Ok(m) => m,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        if let Some(throw_fn) = throw_method {
            let inner_res = match vm.call_value(throw_fn, iter_v, &[err_val]) {
                Ok(v) => v,
                Err(e) => return throw_into_generator(vm, gen_h, e),
            };
            set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
            let job = AsyncGenJob::ThrowDelegate { step_reg, done_pc };
            return await_delegate(vm, gen_h, inner_res, job);
        }
        // ES2024 §15.5.5 step 7.b.iii: no `throw` method — close iterator then throw TypeError.
        let close_res = match get_method(vm, iter_v, "return") {
            Ok(Some(ret_fn)) => match vm.call_value(ret_fn, iter_v, &[]) {
                Ok(v) => Some(v),
                Err(e) => return throw_into_generator(vm, gen_h, e),
            },
            Ok(None) => None,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        if let Some(cv) = close_res {
            set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
            return await_delegate(vm, gen_h, cv, AsyncGenJob::CloseThenThrow);
        }
        throw_into_generator(
            vm,
            gen_h,
            EcmaError::TypeError("The iterator does not provide a 'throw' method.".into()),
        )
    })();
    vm.restore_roots(root_mark);
    res
}

fn gen_return(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let is_async = require_not_executing(vm, gen_h)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    if is_async {
        let suspended_in_body = vm
            .heap
            .generator(gen_h)
            .is_some_and(|g| g.state == GeneratorState::SuspendedYield);
        if suspended_in_body {
            // AsyncGeneratorUnwrapYieldResumption: await the value at the `yield`.
            return await_delegate(vm, gen_h, arg, AsyncGenJob::ResumeReturn);
        }
        // AsyncGeneratorAwaitReturn: the body never runs again.
        vm.complete_generator(gen_h);
        return vm.async_gen_await(arg, gen_h, AsyncGenJob::AwaitReturn);
    }
    if let Some((site, iter_v)) = vm.detect_yield_star_suspended(gen_h)
        && !site.is_async
    {
        return gen_return_yield_star(vm, gen_h, iter_v, arg);
    }
    vm.resume_generator_return(gen_h, arg)
}

fn gen_throw(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let is_async = require_not_executing(vm, gen_h)?;
    let err_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some((site, iter_v)) = vm.detect_yield_star_suspended(gen_h) {
        if is_async {
            return async_gen_throw_yield_star(
                vm,
                gen_h,
                iter_v,
                site.step_reg,
                site.done_pc,
                err_val,
            );
        }
        if !site.is_async {
            return gen_throw_yield_star(vm, gen_h, iter_v, site.step_reg, site.done_pc, err_val);
        }
    }
    vm.resume_generator(gen_h, JsValue::undefined(), Some(err_val))
}

/// Runs one queued [`AsyncGenJob`]. The result is the value of the job's derived promise:
/// an iterator result object, or the next step promise. For
/// [`AsyncGenJob::FromSync`], `gen_h` is the sync iterator.
pub(crate) fn run_async_gen_job(
    vm: &mut Vm,
    gen_h: Handle,
    job: AsyncGenJob,
    value: JsValue,
    is_fulfill: bool,
) -> EcmaResult<JsValue> {
    match job {
        AsyncGenJob::FromSync { done, close } => {
            if is_fulfill {
                return make_iter_result(vm, value, done);
            }
            if !done && close {
                let root_mark = vm.save_roots();
                vm.push_root(value);
                vm.close_sync_iterator(JsValue::from_handle(gen_h));
                vm.restore_roots(root_mark);
            }
            vm.pending_exception = Some(value);
            Err(EcmaError::Thrown(vm.format_value(value)))
        }
        AsyncGenJob::AwaitReturn => {
            if is_fulfill {
                return make_iter_result(vm, value, true);
            }
            vm.pending_exception = Some(value);
            Err(EcmaError::Thrown(vm.format_value(value)))
        }
        // Rejected `Await` inside a delegation or at a `yield`: throw at the suspension.
        _ if !is_fulfill => {
            set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
            vm.resume_generator(gen_h, JsValue::undefined(), Some(value))
        }
        AsyncGenJob::ResumeReturn => match vm.detect_yield_star_suspended(gen_h) {
            Some((_, iter_v)) => async_gen_return_yield_star(vm, gen_h, iter_v, value),
            None => vm.resume_generator_return(gen_h, value),
        },
        AsyncGenJob::FinishReturn => vm.resume_generator_return(gen_h, value),
        AsyncGenJob::CloseThenThrow => {
            let msg = if Vm::is_js_object(value) {
                "The iterator does not provide a 'throw' method."
            } else {
                "Iterator result is not an object"
            };
            throw_into_generator(vm, gen_h, EcmaError::TypeError(msg.into()))
        }
        AsyncGenJob::ReturnDelegate => delegate_step(vm, gen_h, value, None),
        AsyncGenJob::ThrowDelegate { step_reg, done_pc } => {
            delegate_step(vm, gen_h, value, Some((step_reg, done_pc)))
        }
        // Step links run when their promise settles and are never queued.
        AsyncGenJob::Settle { .. } | AsyncGenJob::Chain { .. } => Ok(JsValue::undefined()),
    }
}

/// Handles the awaited result of a delegated `return` (`resume` is `None`) or `throw`
/// (`resume` names the `yield*` step register and exit) in an async generator.
fn delegate_step(
    vm: &mut Vm,
    gen_h: Handle,
    awaited: JsValue,
    resume: Option<(u16, u32)>,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(awaited);
    let res = (|| -> EcmaResult<JsValue> {
        if !Vm::is_js_object(awaited) {
            return throw_into_generator(
                vm,
                gen_h,
                EcmaError::TypeError("Iterator result is not an object".into()),
            );
        }
        let done_val = match vm.get_property(awaited, "done") {
            Ok(v) => v,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        let done = vm.is_truthy(done_val) && !vm.is_html_dda_value(done_val);
        if done && let Some((step_reg, done_pc)) = resume {
            vm.heap.update_generator(gen_h, |g| {
                let idx = step_reg as usize;
                if g.regs.len() <= idx {
                    g.regs.resize(idx + 1, JsValue::undefined());
                }
                if let Some(slot) = g.regs.get_mut(idx) {
                    *slot = awaited;
                }
                g.ip = done_pc as usize;
                g.state = GeneratorState::SuspendedYield;
            });
            return vm.resume_generator(gen_h, JsValue::undefined(), None);
        }
        let value = match vm.get_property(awaited, "value") {
            Ok(v) => v,
            Err(e) => return throw_into_generator(vm, gen_h, e),
        };
        set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
        if done {
            return vm.resume_generator_return(gen_h, value);
        }
        // `AsyncGeneratorYield` of a delegated value takes no further `await`.
        make_iter_result(vm, value, false)
    })();
    vm.restore_roots(root_mark);
    res
}
