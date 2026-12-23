//! Generator and async generator prototype methods (`.next`, `.return`, `.throw`).

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{GeneratorState, HeapObject, PromiseState};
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
    let gen_fn_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(NativeCallable::BuiltinCtor {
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
    let async_gen_fn_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(NativeCallable::BuiltinCtor {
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
    let obj = vm.heap.alloc_object_with_inline(
        vm.object_proto,
        shape,
        &[value, JsValue::from_bool(done)],
    )?;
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

fn reject_with_type_error(vm: &mut Vm, msg: &str) -> EcmaResult<JsValue> {
    let err = vm.error_to_js_value(&EcmaError::TypeError(msg.into()))?;
    let p = vm.heap.alloc_promise()?;
    vm.reject_promise(p, err);
    Ok(JsValue::from_handle(p))
}

fn require_async_generator(vm: &Vm, this: JsValue) -> Option<Handle> {
    let h = this.as_handle()?;
    match vm.heap.get(h) {
        Some(HeapObject::Generator(g)) if g.is_async => Some(h),
        _ => None,
    }
}

const ASYNC_GEN_BUSY_KEY: &str = "\0[[AsyncGenBusy]]";
const ASYNC_GEN_QUEUE_KEY: &str = "\0[[AsyncGenQueue]]";
const ASYNC_REQ_NEXT: i32 = 0;
const ASYNC_REQ_RETURN: i32 = 1;
const ASYNC_REQ_THROW: i32 = 2;

fn async_gen_state_bag(vm: &mut Vm, gen_h: Handle) -> EcmaResult<Handle> {
    if let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&gen_h).copied() {
        return Ok(bag);
    }
    let bag = vm.heap.alloc_object(vm.object_proto)?;
    vm.array_props
        .insert(gen_h, crate::vm::ArrayPropBag::Obj(bag));
    vm.array_props_len = vm.array_props.len() as u64;
    vm.heap.write_barrier(gen_h.index() as usize);
    Ok(bag)
}

fn async_gen_is_busy(vm: &Vm, gen_h: Handle) -> bool {
    if vm.array_props_len == 0 {
        return false;
    }
    let Some(crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&gen_h).copied() else {
        return false;
    };
    vm.heap
        .get_own_property(bag, ASYNC_GEN_BUSY_KEY, &vm.shapes)
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
}

fn async_gen_set_busy(vm: &mut Vm, gen_h: Handle, busy: bool) -> EcmaResult<()> {
    let bag = async_gen_state_bag(vm, gen_h)?;
    let _ = vm.heap.set_property(
        bag,
        ASYNC_GEN_BUSY_KEY,
        JsValue::from_bool(busy),
        &mut vm.shapes,
    )?;
    Ok(())
}

fn async_gen_push_request(
    vm: &mut Vm,
    gen_h: Handle,
    kind: i32,
    arg: JsValue,
    out_p: Handle,
) -> EcmaResult<()> {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(arg);
    vm.push_root(JsValue::from_handle(out_p));
    let res = (|| -> EcmaResult<()> {
        let bag = async_gen_state_bag(vm, gen_h)?;
        let queue_h = match vm
            .heap
            .get_own_property(bag, ASYNC_GEN_QUEUE_KEY, &vm.shapes)
            .and_then(|v| v.as_handle())
            .filter(|h| h.kind() == HeapKind::Array)
        {
            Some(q) => q,
            None => {
                let q = vm.heap.alloc_array(Vec::new())?;
                let _ = vm.heap.set_property(
                    bag,
                    ASYNC_GEN_QUEUE_KEY,
                    JsValue::from_handle(q),
                    &mut vm.shapes,
                )?;
                q
            }
        };
        let entry = vm.heap.alloc_array(vec![
            JsValue::from_int(kind),
            arg,
            JsValue::from_handle(out_p),
        ])?;
        if let Some(HeapObject::Array(arr)) = vm.heap.get_mut(queue_h) {
            arr.push(JsValue::from_handle(entry));
        }
        vm.heap.write_barrier(queue_h.index() as usize);
        Ok(())
    })();
    vm.restore_roots(root_mark);
    res
}

fn async_gen_pop_request(vm: &mut Vm, gen_h: Handle) -> Option<(i32, JsValue, Handle)> {
    if vm.array_props_len == 0 {
        return None;
    }
    let crate::vm::ArrayPropBag::Obj(bag) = vm.array_props.get(&gen_h).copied()?;
    let queue_h = vm
        .heap
        .get_own_property(bag, ASYNC_GEN_QUEUE_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
        .filter(|h| h.kind() == HeapKind::Array)?;
    let entry_v = match vm.heap.get_mut(queue_h) {
        Some(HeapObject::Array(arr)) if !arr.is_empty() => arr.remove(0),
        _ => return None,
    };
    let entry_h = entry_v.as_handle()?;
    match vm.heap.get(entry_h) {
        Some(HeapObject::Array(arr)) if arr.len() == 3 => {
            let kind = arr[0].as_int()?;
            let arg = arr[1];
            let out_p = arr[2].as_handle()?;
            Some((kind, arg, out_p))
        }
        _ => None,
    }
}

fn async_gen_exec_step(vm: &mut Vm, gen_h: Handle, kind: i32, arg: JsValue) -> EcmaResult<JsValue> {
    let this = JsValue::from_handle(gen_h);
    let args = [arg];
    match kind {
        ASYNC_REQ_NEXT => gen_next(vm, this, &args),
        ASYNC_REQ_RETURN => gen_return(vm, this, &args),
        _ => gen_throw(vm, this, &args),
    }
}

fn async_gen_drain_next(vm: &mut Vm, gen_h: Handle) {
    if let Some((kind, arg, next_p)) = async_gen_pop_request(vm, gen_h) {
        async_gen_start_request(vm, gen_h, kind, arg, next_p);
    } else {
        let _ = async_gen_set_busy(vm, gen_h, false);
    }
}

fn async_gen_start_request(vm: &mut Vm, gen_h: Handle, kind: i32, arg: JsValue, out_p: Handle) {
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(gen_h));
    vm.push_root(arg);
    vm.push_root(JsValue::from_handle(out_p));
    let step_res = async_gen_exec_step(vm, gen_h, kind, arg);
    let step_val = match step_res {
        Ok(v) => v,
        Err(err) => {
            let reason = vm
                .pending_exception
                .take()
                .or_else(|| vm.error_to_js_value(&err).ok())
                .unwrap_or_else(JsValue::undefined);
            vm.reject_promise(out_p, reason);
            vm.restore_roots(root_mark);
            async_gen_drain_next(vm, gen_h);
            return;
        }
    };
    vm.push_root(step_val);
    let step_p = match step_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Promise)
    {
        Some(p) => p,
        None => match vm.heap.alloc_promise() {
            Ok(p) => {
                vm.fulfill_promise(p, step_val);
                p
            }
            Err(_) => {
                vm.fulfill_promise(out_p, step_val);
                vm.restore_roots(root_mark);
                async_gen_drain_next(vm, gen_h);
                return;
            }
        },
    };
    vm.push_root(JsValue::from_handle(step_p));
    let on_fulfill = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, fargs| {
            let val = fargs.first().copied().unwrap_or_else(JsValue::undefined);
            vm.fulfill_promise(out_p, val);
            async_gen_drain_next(vm, gen_h);
            Ok(JsValue::undefined())
        }),
        &[JsValue::from_handle(gen_h), JsValue::from_handle(out_p)],
    );
    let on_fulfill = match on_fulfill {
        Ok(f) => f,
        Err(_) => {
            vm.restore_roots(root_mark);
            async_gen_drain_next(vm, gen_h);
            return;
        }
    };
    vm.push_root(on_fulfill);
    let on_reject = vm.alloc_host_method_rooted(
        Box::new(move |vm, _this, rargs| {
            let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
            vm.reject_promise(out_p, reason);
            async_gen_drain_next(vm, gen_h);
            Ok(JsValue::undefined())
        }),
        &[JsValue::from_handle(gen_h), JsValue::from_handle(out_p)],
    );
    if let Ok(rej_fn) = on_reject {
        let _ = vm.promise_then(step_p, Some(on_fulfill), Some(rej_fn));
    } else {
        let _ = vm.promise_then(step_p, Some(on_fulfill), None);
    }
    vm.restore_roots(root_mark);
}

fn async_gen_enqueue(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    kind: i32,
) -> EcmaResult<JsValue> {
    let Some(gen_h) = require_async_generator(vm, this) else {
        return reject_with_type_error(vm, "Expected AsyncGenerator receiver");
    };
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let out_p = vm.heap.alloc_promise()?;
    let executing = matches!(
        vm.heap.get(gen_h),
        Some(HeapObject::Generator(g)) if g.state == GeneratorState::Executing
    );
    if executing || async_gen_is_busy(vm, gen_h) {
        async_gen_push_request(vm, gen_h, kind, arg, out_p)?;
        return Ok(JsValue::from_handle(out_p));
    }
    async_gen_set_busy(vm, gen_h, true)?;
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
    let is_async = require_not_executing(vm, gen_h)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let res = vm.resume_generator(gen_h, arg, None)?;
    if !is_async {
        return Ok(res);
    }
    unwrap_async_gen_result(vm, gen_h, res)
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
    if let Some(HeapObject::Generator(g)) = vm.heap.get_mut(gen_h) {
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
                if let Some(HeapObject::Generator(g)) = vm.heap.get_mut(gen_h) {
                    if let Some(slot) = g.regs.get_mut(step_reg as usize) {
                        *slot = inner_res;
                    }
                    g.ip = done_pc as usize;
                    g.state = GeneratorState::SuspendedYield;
                }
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

fn async_throw_into_generator(vm: &mut Vm, gen_h: Handle, err: EcmaError) -> EcmaResult<JsValue> {
    let res = throw_into_generator(vm, gen_h, err)?;
    unwrap_async_gen_result(vm, gen_h, res)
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
            Ok(None) => {
                set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                let r = vm.resume_generator_return(gen_h, arg)?;
                return unwrap_async_gen_result(vm, gen_h, r);
            }
            Err(e) => return async_throw_into_generator(vm, gen_h, e),
        };
        let inner_res = match vm.call_value(ret_method, iter_v, &[arg]) {
            Ok(v) => v,
            Err(e) => return async_throw_into_generator(vm, gen_h, e),
        };
        vm.push_root(inner_res);
        let awaited_p = vm.heap.alloc_promise()?;
        vm.push_root(JsValue::from_handle(awaited_p));
        vm.fulfill_promise(awaited_p, inner_res);
        let on_fulfill = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, fargs| {
                let awaited = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                if !Vm::is_js_object(awaited) {
                    return async_throw_into_generator(
                        vm,
                        gen_h,
                        EcmaError::TypeError("Iterator result is not an object".into()),
                    );
                }
                let rmark = vm.save_roots();
                vm.push_root(JsValue::from_handle(gen_h));
                vm.push_root(awaited);
                let step_res = (|| -> EcmaResult<JsValue> {
                    let done_val = match vm.get_property(awaited, "done") {
                        Ok(v) => v,
                        Err(e) => return async_throw_into_generator(vm, gen_h, e),
                    };
                    let done = vm.is_truthy(done_val) && !vm.is_html_dda_value(done_val);
                    let value = match vm.get_property(awaited, "value") {
                        Ok(v) => v,
                        Err(e) => return async_throw_into_generator(vm, gen_h, e),
                    };
                    set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                    if done {
                        let r = vm.resume_generator_return(gen_h, value)?;
                        return unwrap_async_gen_result(vm, gen_h, r);
                    }
                    let step = make_iter_result(vm, value, false)?;
                    if let Some(unwrapped) = try_unwrap_async_gen_step(vm, gen_h, step)? {
                        Ok(unwrapped)
                    } else {
                        Ok(step)
                    }
                })();
                vm.restore_roots(rmark);
                step_res
            }),
            &[JsValue::from_handle(gen_h)],
        )?;
        vm.push_root(on_fulfill);
        let on_reject = vm.alloc_host_method_rooted(
            Box::new(move |vm, _this, rargs| {
                let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                let r = vm.resume_generator(gen_h, JsValue::undefined(), Some(reason))?;
                unwrap_async_gen_result(vm, gen_h, r)
            }),
            &[JsValue::from_handle(gen_h)],
        )?;
        vm.promise_then(awaited_p, Some(on_fulfill), Some(on_reject))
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
            Err(e) => return async_throw_into_generator(vm, gen_h, e),
        };
        if let Some(throw_fn) = throw_method {
            let inner_res = match vm.call_value(throw_fn, iter_v, &[err_val]) {
                Ok(v) => v,
                Err(e) => return async_throw_into_generator(vm, gen_h, e),
            };
            vm.push_root(inner_res);
            let awaited_p = vm.heap.alloc_promise()?;
            vm.push_root(JsValue::from_handle(awaited_p));
            vm.fulfill_promise(awaited_p, inner_res);
            let on_fulfill = vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, fargs| {
                    let awaited = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                    if !Vm::is_js_object(awaited) {
                        return async_throw_into_generator(
                            vm,
                            gen_h,
                            EcmaError::TypeError("Iterator result is not an object".into()),
                        );
                    }
                    let rmark = vm.save_roots();
                    vm.push_root(JsValue::from_handle(gen_h));
                    vm.push_root(awaited);
                    let step_res = (|| -> EcmaResult<JsValue> {
                        let done_val = match vm.get_property(awaited, "done") {
                            Ok(v) => v,
                            Err(e) => return async_throw_into_generator(vm, gen_h, e),
                        };
                        let done = vm.is_truthy(done_val) && !vm.is_html_dda_value(done_val);
                        if done {
                            if let Some(HeapObject::Generator(g)) = vm.heap.get_mut(gen_h) {
                                if let Some(slot) = g.regs.get_mut(step_reg as usize) {
                                    *slot = awaited;
                                }
                                g.ip = done_pc as usize;
                                g.state = GeneratorState::SuspendedYield;
                            }
                            let r = vm.resume_generator(gen_h, JsValue::undefined(), None)?;
                            return unwrap_async_gen_result(vm, gen_h, r);
                        }
                        let value = match vm.get_property(awaited, "value") {
                            Ok(v) => v,
                            Err(e) => return async_throw_into_generator(vm, gen_h, e),
                        };
                        set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                        let step = make_iter_result(vm, value, false)?;
                        if let Some(unwrapped) = try_unwrap_async_gen_step(vm, gen_h, step)? {
                            Ok(unwrapped)
                        } else {
                            Ok(step)
                        }
                    })();
                    vm.restore_roots(rmark);
                    step_res
                }),
                &[JsValue::from_handle(gen_h)],
            )?;
            vm.push_root(on_fulfill);
            let on_reject = vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, rargs| {
                    let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                    set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                    let r = vm.resume_generator(gen_h, JsValue::undefined(), Some(reason))?;
                    unwrap_async_gen_result(vm, gen_h, r)
                }),
                &[JsValue::from_handle(gen_h)],
            )?;
            return vm.promise_then(awaited_p, Some(on_fulfill), Some(on_reject));
        }
        // ES2024 §15.5.5 step 7.b.iii: no `throw` method — close iterator then throw TypeError.
        let close_res = match get_method(vm, iter_v, "return") {
            Ok(Some(ret_fn)) => match vm.call_value(ret_fn, iter_v, &[]) {
                Ok(v) => Some(v),
                Err(e) => return async_throw_into_generator(vm, gen_h, e),
            },
            Ok(None) => None,
            Err(e) => return async_throw_into_generator(vm, gen_h, e),
        };
        if let Some(cv) = close_res {
            vm.push_root(cv);
            let awaited_p = vm.heap.alloc_promise()?;
            vm.push_root(JsValue::from_handle(awaited_p));
            vm.fulfill_promise(awaited_p, cv);
            let on_fulfill = vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, fargs| {
                    let awaited = fargs.first().copied().unwrap_or_else(JsValue::undefined);
                    let err = if !Vm::is_js_object(awaited) {
                        EcmaError::TypeError("Iterator result is not an object".into())
                    } else {
                        EcmaError::TypeError(
                            "The iterator does not provide a 'throw' method.".into(),
                        )
                    };
                    async_throw_into_generator(vm, gen_h, err)
                }),
                &[JsValue::from_handle(gen_h)],
            )?;
            vm.push_root(on_fulfill);
            let on_reject = vm.alloc_host_method_rooted(
                Box::new(move |vm, _this, rargs| {
                    let reason = rargs.first().copied().unwrap_or_else(JsValue::undefined);
                    set_gen_state(vm, gen_h, GeneratorState::SuspendedYield);
                    let r = vm.resume_generator(gen_h, JsValue::undefined(), Some(reason))?;
                    unwrap_async_gen_result(vm, gen_h, r)
                }),
                &[JsValue::from_handle(gen_h)],
            )?;
            return vm.promise_then(awaited_p, Some(on_fulfill), Some(on_reject));
        }
        async_throw_into_generator(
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
    if is_async
        && matches!(
            vm.heap.get(gen_h),
            Some(HeapObject::Generator(g))
                if matches!(
                    g.state,
                    GeneratorState::SuspendedStart | GeneratorState::Completed
                )
        )
        && arg
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Promise)
    {
        // ES2024 §27.6.3.4 AsyncGeneratorAwaitReturn: PromiseResolve(%Promise%, value)
        // rejects the returned step promise if accessing `value.constructor` throws.
        if let Err(err) = vm.get_property(arg, "constructor") {
            set_gen_state(vm, gen_h, GeneratorState::Completed);
            let reason = vm
                .pending_exception
                .take()
                .or_else(|| vm.error_to_js_value(&err).ok())
                .unwrap_or_else(JsValue::undefined);
            let p = vm.heap.alloc_promise()?;
            vm.reject_promise(p, reason);
            return Ok(JsValue::from_handle(p));
        }
    }
    if let Some((site, iter_v)) = vm.detect_yield_star_suspended(gen_h) {
        if is_async {
            return async_gen_return_yield_star(vm, gen_h, iter_v, arg);
        }
        if !site.is_async {
            return gen_return_yield_star(vm, gen_h, iter_v, arg);
        }
    }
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
                vm.microtasks
                    .push_back(crate::vm::Microtask::ResolveThenable {
                        promise: p,
                        thenable: value,
                        then_fn: then_val,
                    });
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
