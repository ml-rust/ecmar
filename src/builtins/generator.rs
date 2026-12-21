//! Generator and async generator prototype methods (`.next`, `.return`, `.throw`).

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{GeneratorState, HeapObject};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Installs methods on `Generator.prototype` and `AsyncGenerator.prototype`.
pub(crate) fn install(vm: &mut Vm, gen_proto: Handle, async_gen_proto: Handle) -> EcmaResult<()> {
    let next_fn = vm.alloc_builtin(gen_next)?;
    let ret_fn = vm.alloc_builtin(gen_return)?;
    let throw_fn = vm.alloc_builtin(gen_throw)?;
    let _ = vm
        .heap
        .set_property(gen_proto, "next", next_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(gen_proto, "return", ret_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(gen_proto, "throw", throw_fn, &mut vm.shapes)?;

    let a_next_fn = vm.alloc_builtin(gen_next)?;
    let a_ret_fn = vm.alloc_builtin(gen_return)?;
    let a_throw_fn = vm.alloc_builtin(gen_throw)?;
    let _ = vm
        .heap
        .set_property(async_gen_proto, "next", a_next_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(async_gen_proto, "return", a_ret_fn, &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(async_gen_proto, "throw", a_throw_fn, &mut vm.shapes)?;
    Ok(())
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

fn gen_next(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    vm.resume_generator(gen_h, arg, None)
}

fn gen_return(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let is_async = match vm.heap.get_mut(gen_h) {
        Some(HeapObject::Generator(g)) => {
            if g.state == GeneratorState::Executing {
                return Err(EcmaError::TypeError("Generator is already running".into()));
            }
            g.state = GeneratorState::Completed;
            g.is_async
        }
        _ => false,
    };
    let res = make_iter_result(vm, arg, true)?;
    if is_async {
        let p = vm.heap.alloc_promise()?;
        vm.fulfill_promise(p, res);
        Ok(JsValue::from_handle(p))
    } else {
        Ok(res)
    }
}

fn gen_throw(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let gen_h = require_generator(this)?;
    let err_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    vm.resume_generator(gen_h, JsValue::undefined(), Some(err_val))
}
