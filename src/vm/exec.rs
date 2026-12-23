//! Bytecode dispatch loop, call execution, exception unwinding, and Tier-1 promotion.

use crate::bytecode::{Constant, OpCode};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{GeneratorState, HeapObject};
use crate::tier1::optimize_proto;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::state::{
    FRAME_ASYNC, FRAME_DERIVED_CTOR, FRAME_GENERATOR, Frame, FrameExit, NativeCallable,
    TryHandler, Vm,
};

fn opcode_writes_reg(op: &OpCode, reg: u16) -> bool {
    match *op {
        OpCode::LoadConst { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadThis { dst }
        | OpCode::LoadNewTarget { dst }
        | OpCode::Move { dst, .. }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::GetUpvalue { dst, .. }
        | OpCode::MakeClosure { dst, .. }
        | OpCode::GetPropIc { dst, .. }
        | OpCode::GetIndex { dst, .. }
        | OpCode::NewObject { dst }
        | OpCode::NewArray { dst, .. }
        | OpCode::GetTemplateObject { dst, .. }
        | OpCode::ArraySlice { dst, .. }
        | OpCode::ObjectRest { dst, .. }
        | OpCode::NewRegExp { dst, .. }
        | OpCode::GetPrivate { dst, .. }
        | OpCode::HasPrivate { dst, .. }
        | OpCode::ObjectKeys { dst, .. }
        | OpCode::Add { dst, .. }
        | OpCode::AddInt { dst, .. }
        | OpCode::IncLocal { dst }
        | OpCode::Sub { dst, .. }
        | OpCode::Mul { dst, .. }
        | OpCode::Div { dst, .. }
        | OpCode::Mod { dst, .. }
        | OpCode::Pow { dst, .. }
        | OpCode::BitAnd { dst, .. }
        | OpCode::BitOr { dst, .. }
        | OpCode::BitXor { dst, .. }
        | OpCode::Shl { dst, .. }
        | OpCode::Shr { dst, .. }
        | OpCode::UShr { dst, .. }
        | OpCode::EqEq { dst, .. }
        | OpCode::BangEq { dst, .. }
        | OpCode::StrictEq { dst, .. }
        | OpCode::StrictNe { dst, .. }
        | OpCode::Lt { dst, .. }
        | OpCode::LessInt { dst, .. }
        | OpCode::LtEq { dst, .. }
        | OpCode::Gt { dst, .. }
        | OpCode::GtEq { dst, .. }
        | OpCode::In { dst, .. }
        | OpCode::Instanceof { dst, .. }
        | OpCode::Neg { dst, .. }
        | OpCode::Pos { dst, .. }
        | OpCode::Not { dst, .. }
        | OpCode::BitNot { dst, .. }
        | OpCode::Typeof { dst, .. }
        | OpCode::ToString { dst, .. }
        | OpCode::Call { dst, .. }
        | OpCode::DirectCall { dst, .. }
        | OpCode::CallMethod { dst, .. }
        | OpCode::SuperCall { dst, .. }
        | OpCode::New { dst, .. }
        | OpCode::CallSpread { dst, .. }
        | OpCode::DirectCallSpread { dst, .. }
        | OpCode::CallMethodSpread { dst, .. }
        | OpCode::SuperCallSpread { dst, .. }
        | OpCode::NewSpread { dst, .. }
        | OpCode::Await { dst, .. }
        | OpCode::Yield { dst, .. }
        | OpCode::GetIterator { dst, .. }
        | OpCode::IteratorNext { dst, .. }
        | OpCode::ImportMeta { dst }
        | OpCode::DynamicImport { dst, .. }
        | OpCode::DeleteProp { dst, .. } => dst == reg,
        OpCode::HasWithProp { dst, out_obj, .. } => dst == reg || out_obj == reg,
        OpCode::BindSuperThis { .. }
        | OpCode::SetGlobal { .. }
        | OpCode::SetUpvalue { .. }
        | OpCode::BoxLocal { .. }
        | OpCode::CloseLocal { .. }
        | OpCode::SetPropIc { .. }
        | OpCode::DefineOwnPropIc { .. }
        | OpCode::SetIndex { .. }
        | OpCode::ArrayPush { .. }
        | OpCode::ArraySpread { .. }
        | OpCode::ObjectSpread { .. }
        | OpCode::SetPrivate { .. }
        | OpCode::InitPrivate { .. }
        | OpCode::AttachAccessor { .. }
        | OpCode::AttachAccessorKey { .. }
        | OpCode::AttachMethod { .. }
        | OpCode::AttachMethodKey { .. }
        | OpCode::InheritClass { .. }
        | OpCode::Jump { .. }
        | OpCode::LoopBack { .. }
        | OpCode::JumpIfFalse { .. }
        | OpCode::JumpIfTrue { .. }
        | OpCode::JumpIfNullish { .. }
        | OpCode::JumpIfUndef { .. }
        | OpCode::Return { .. }
        | OpCode::Throw { .. }
        | OpCode::ThrowTypeError { .. }
        | OpCode::PrepareIndexKey { .. }
        | OpCode::PushTry { .. }
        | OpCode::PopTry
        | OpCode::PushWith { .. }
        | OpCode::PopWith
        | OpCode::EndFinally { .. }
        | OpCode::DefineObjectProto { .. }
        | OpCode::DefineObjectAccessor { .. }
        | OpCode::Nop => false,
    }
}

/// Register layout of a callee, read once per call.
#[derive(Debug, Clone, Copy)]
struct CallLayout {
    reg_count: usize,
    param_count: usize,
    has_rest: bool,
    arguments_reg: Option<u16>,
    is_strict: bool,
}

/// Outcome of starting a bytecode function call.
enum JsCallStart {
    /// The callee ran to completion in native JIT code.
    Done(JsValue),
    /// The callee frame is pushed at this index with its arguments in place.
    Pushed(usize),
}

/// Maximum argument count copied through a stack buffer instead of the argument pool.
const INLINE_ARGS_CAP: usize = 8;

/// Outcome of trying a call inside the current dispatch loop.
enum FlatCall {
    /// The callee frame is pushed at this index. The loop continues in it.
    Pushed(usize),
    /// The callee finished in native JIT code. Its result is in the destination register.
    Done,
    /// The callee needs the general call path.
    Fallback,
}

/// Where a call opcode reads its arguments.
#[derive(Clone, Copy)]
enum ArgSource {
    /// `argc` consecutive registers starting at `base`.
    Regs { base: u16, argc: u16 },
    /// Elements of the array held in this register.
    Array(u16),
}

impl Vm {
    /// Executes a compiled top-level script prototype.
    pub(crate) fn run_script(&mut self, entry_id: u32) -> EcmaResult<JsValue> {
        self.pending_exception = None;
        let (reg_count, is_async) = self
            .protos
            .get(entry_id as usize)
            .map(|p| (p.reg_count, p.is_async))
            .unwrap_or((1, false));
        let global_this = if !self.global_this.is_undefined() {
            self.global_this
        } else {
            let h = self.heap.alloc_object(self.object_proto)?;
            let v = JsValue::from_handle(h);
            self.global_this = v;
            self.globals.insert("globalThis".to_owned(), v);
            self.bump_global_epoch();
            v
        };
        let mut frame = Frame::new(entry_id, 0, reg_count as usize, global_this);
        let async_promise = if is_async {
            frame.flags |= FRAME_ASYNC;
            Some(self.heap.alloc_promise()?)
        } else {
            None
        };
        let frame_idx = self.push_frame(frame)?;
        if let Some(p) = async_promise
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.async_promise = Some(p);
        }
        let res = self.run_frame_loop(frame_idx);
        let _ = self.pop_frame();
        match (res, async_promise) {
            (Ok(FrameExit::Return(v)), Some(p)) => {
                self.fulfill_promise(p, v);
                Ok(v)
            }
            (Ok(FrameExit::SuspendedAsync(p)), _) => Ok(JsValue::from_handle(p)),
            (Ok(FrameExit::Return(v)), None) => Ok(v),
            (Ok(FrameExit::SuspendedYield { value, .. }), _) => Ok(value),
            (Err(err), Some(p)) => {
                let reason = if let Some(exc) = self.pending_exception.take() {
                    exc
                } else {
                    self.error_to_js_value(&err)?
                };
                self.reject_promise(p, reason);
                Err(err)
            }
            (Err(err), None) => Err(err),
        }
    }

    /// Invokes a JS closure or native callable synchronously.
    pub fn call_value(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        self.call_value_with_new_target(callee, this_val, args, JsValue::undefined())
    }

    /// Invokes a JS closure or native callable synchronously with an explicit `new.target`.
    pub(crate) fn call_value_with_new_target(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let is_direct_eval = std::mem::take(&mut self.direct_eval_call);
        self.consume_fuel()?;
        let active_depth = self.frames.len();
        if active_depth >= self.max_call_depth {
            return Err(EcmaError::RangeError(format!(
                "maximum call stack size exceeded{}",
                self.format_stack_suffix()
            )));
        }
        let Some(handle) = callee.as_handle() else {
            return Err(EcmaError::TypeError(self.format_not_a_function(callee)));
        };
        match handle.kind() {
            HeapKind::NativeFn => {
                let id = match self.heap.get(handle) {
                    Some(HeapObject::NativeFn(id)) => id.0 as usize,
                    _ => return Err(EcmaError::TypeError("Invalid native function".into())),
                };
                if id >= self.natives.len() {
                    return Err(EcmaError::TypeError("Unknown native function".into()));
                }
                // Fast path: stateless builtin function pointers are Copy and re-entrancy safe.
                if let Some(NativeCallable::Builtin(f, _)) = self.natives.get(id) {
                    let f = *f;
                    if is_direct_eval
                        && std::ptr::fn_addr_eq(
                            f,
                            crate::builtins::global_eval as crate::vm::BuiltinFn,
                        )
                    {
                        self.direct_eval_call = true;
                    }
                    let r = f(self, this_val, args);
                    self.direct_eval_call = false;
                    return r;
                }
                if let Some(NativeCallable::BuiltinCtor { ctor, prototype }) = self.natives.get(id)
                {
                    let ctor = *ctor;
                    let proto = *prototype;
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(proto));
                    let r = ctor(self, this_val, args);
                    self.restore_roots(root_mark);
                    return r;
                }
                if let Some(NativeCallable::HostMethodFast { fast_id, .. }) = self.natives.get(id) {
                    let fid = *fast_id as usize;
                    if let Some(spec) = self.fast_hosts.get(fid)
                        && (spec.expected_argc == u8::MAX
                            || args.len() == spec.expected_argc as usize)
                    {
                        let func = spec.func;
                        let user_data = spec.user_data;
                        let (slots_ptr, slots_len) = self.heap.embedder_slots_raw();
                        let mut status: i32 = 0;
                        // SAFETY: Caller guaranteed `func` and `user_data` are valid when
                        // registering `FastHostSpec`. `args` is a slice of `#[repr(transparent)]`
                        // `u64` values, and `embedder_slots_raw()` returns valid backing storage.
                        #[allow(unsafe_code)]
                        let bits = unsafe {
                            func(
                                user_data,
                                this_val.to_bits(),
                                args.as_ptr().cast::<u64>(),
                                args.len() as u32,
                                slots_ptr,
                                slots_len,
                                &mut status,
                            )
                        };
                        if status == 0 {
                            return Ok(JsValue::from_bits(bits));
                        }
                    }
                }
                if let Some(NativeCallable::HostGetterFast { fast_getter_id, .. }) =
                    self.natives.get(id)
                {
                    let fgid = *fast_getter_id as usize;
                    if let Some(spec) = self.fast_getters.get(fgid) {
                        let func = spec.func;
                        let user_data = spec.user_data;
                        let (slots_ptr, slots_len) = self.heap.embedder_slots_raw();
                        let mut status: i32 = 0;
                        // SAFETY: Caller guaranteed `func` and `user_data` are valid when
                        // registering `FastGetterSpec`. `embedder_slots_raw()` returns valid
                        // backing storage.
                        #[allow(unsafe_code)]
                        let bits = unsafe {
                            func(
                                user_data,
                                this_val.to_bits(),
                                slots_ptr,
                                slots_len,
                                &mut status,
                            )
                        };
                        if status == 0 {
                            return Ok(JsValue::from_bits(bits));
                        }
                    }
                }
                // Temporarily swap out callable to satisfy borrow checker with zero unsafe.
                let Some(slot) = self.natives.get_mut(id) else {
                    return Err(EcmaError::TypeError("Unknown native function".into()));
                };
                let dummy = NativeCallable::Builtin(
                    |_, _, _| {
                        Err(EcmaError::TypeError(
                            "Re-entrant call to native host function".into(),
                        ))
                    },
                    None,
                );
                let mut callable = std::mem::replace(slot, dummy);
                let res = match &mut callable {
                    NativeCallable::Builtin(f, _) => f(self, this_val, args),
                    NativeCallable::Host(f) => f(self, args),
                    NativeCallable::HostMethod(f) => f(self, this_val, args),
                    NativeCallable::HostMethodFast { f, .. } => f(self, this_val, args),
                    NativeCallable::HostGetterFast { f, .. } => f(self, this_val, args),
                    NativeCallable::Dead => {
                        Err(EcmaError::TypeError("Unknown native function".into()))
                    }
                    NativeCallable::HostCtor { ctor, prototype } => {
                        let root_mark = self.save_roots();
                        self.push_root(JsValue::from_handle(*prototype));
                        let r = ctor(self, this_val, args);
                        self.restore_roots(root_mark);
                        r
                    }
                    NativeCallable::BuiltinCtor { ctor, prototype } => {
                        let root_mark = self.save_roots();
                        self.push_root(JsValue::from_handle(*prototype));
                        let r = ctor(self, this_val, args);
                        self.restore_roots(root_mark);
                        r
                    }
                    NativeCallable::Bound {
                        target,
                        this_arg,
                        bound_args,
                    } => {
                        let t = *target;
                        let this = *this_arg;
                        let total = bound_args.len() + args.len();
                        if total <= 8 {
                            let mut buf = [JsValue::undefined(); 8];
                            buf[..bound_args.len()].copy_from_slice(bound_args);
                            buf[bound_args.len()..total].copy_from_slice(args);
                            if let Some(slot_back) = self.natives.get_mut(id) {
                                *slot_back = callable;
                            }
                            return self.call_value(t, this, &buf[..total]);
                        }
                        let mut full_args = Vec::with_capacity(total);
                        full_args.extend_from_slice(bound_args);
                        full_args.extend_from_slice(args);
                        if let Some(slot_back) = self.natives.get_mut(id) {
                            *slot_back = callable;
                        }
                        return self.call_value(t, this, &full_args);
                    }
                    NativeCallable::PromiseResolve { promise, resolved } => {
                        let p = *promise;
                        let already = resolved.replace(true);
                        if let Some(slot_back) = self.natives.get_mut(id) {
                            *slot_back = callable;
                        }
                        if already {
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
                                self.heap.get(p),
                                Some(HeapObject::Promise(pr))
                                    if matches!(pr.state, crate::heap::PromiseState::Pending)
                            );
                            if is_pending {
                                let root_mark = self.save_roots();
                                self.push_root(JsValue::from_handle(p));
                                self.push_root(val);
                                let then_res = self.get_property(val, "then");
                                self.restore_roots(root_mark);
                                match then_res {
                                    Ok(then_val) if Self::is_callable_value(then_val) => {
                                        self.microtasks.push_back(
                                            crate::vm::Microtask::ResolveThenable {
                                                promise: p,
                                                thenable: val,
                                                then_fn: then_val,
                                            },
                                        );
                                        return Ok(JsValue::undefined());
                                    }
                                    Ok(_) => {}
                                    Err(err) => {
                                        let reason =
                                            if let Some(exc) = self.pending_exception.take() {
                                                exc
                                            } else {
                                                self.error_to_js_value(&err)?
                                            };
                                        self.reject_promise(p, reason);
                                        return Ok(JsValue::undefined());
                                    }
                                }
                            }
                        }
                        self.fulfill_promise(p, val);
                        return Ok(JsValue::undefined());
                    }
                    NativeCallable::PromiseReject { promise, resolved } => {
                        let p = *promise;
                        let already = resolved.replace(true);
                        if let Some(slot_back) = self.natives.get_mut(id) {
                            *slot_back = callable;
                        }
                        if already {
                            return Ok(JsValue::undefined());
                        }
                        let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                        self.reject_promise(p, reason);
                        return Ok(JsValue::undefined());
                    }
                    NativeCallable::PromiseAllFulfill {
                        cap_promise,
                        results_arr,
                        index,
                        remaining,
                        already_called,
                    } => {
                        let already = already_called.replace(true);
                        let cap_p = *cap_promise;
                        let res_h = *results_arr;
                        let idx = *index as usize;
                        let should_fulfill = if !already {
                            let val = args.first().copied().unwrap_or_else(JsValue::undefined);
                            let mut wrote = false;
                            if let Some(HeapObject::Array(elems)) = self.heap.get_mut(res_h)
                                && let Some(slot) = elems.get_mut(idx)
                            {
                                *slot = val;
                                wrote = true;
                            }
                            if wrote && val.as_handle().is_some() {
                                self.heap.write_barrier(res_h.index() as usize);
                            }
                            let left = remaining.get().saturating_sub(1);
                            remaining.set(left);
                            left == 0
                        } else {
                            false
                        };
                        if let Some(slot_back) = self.natives.get_mut(id) {
                            *slot_back = callable;
                        }
                        if should_fulfill {
                            self.fulfill_promise(cap_p, JsValue::from_handle(res_h));
                        }
                        return Ok(JsValue::undefined());
                    }
                    NativeCallable::PromiseAllReject { cap_promise } => {
                        let cap_p = *cap_promise;
                        if let Some(slot_back) = self.natives.get_mut(id) {
                            *slot_back = callable;
                        }
                        let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                        self.reject_promise(cap_p, reason);
                        return Ok(JsValue::undefined());
                    }
                };
                if let Some(slot_back) = self.natives.get_mut(id) {
                    *slot_back = callable;
                }
                res
            }
            HeapKind::Function => self.call_js_function(handle, this_val, args, new_target),
            HeapKind::Proxy => crate::builtins::proxy_apply(self, handle, this_val, args),
            _ => Err(EcmaError::TypeError(self.format_not_a_function(callee))),
        }
    }

    pub(super) fn format_stack_suffix(&self) -> String {
        let stack: Vec<&str> = self
            .frames
            .iter()
            .rev()
            .take(4)
            .filter_map(|f| self.protos.get(f.proto_id as usize))
            .map(|p| p.name.as_deref().unwrap_or("<script>"))
            .collect();
        if stack.is_empty() {
            String::new()
        } else {
            format!(" [{}]", stack.join(" <- "))
        }
    }

    pub(super) fn format_not_a_function(&self, callee: JsValue) -> String {
        let mut hint = String::new();
        if let Some(frame) = self.frames.last()
            && let Some(proto) = self.protos.get(frame.proto_id as usize)
        {
            let call_ip = frame.ip.saturating_sub(1);
            let callee_reg = match proto.code.get(call_ip) {
                Some(
                    OpCode::Call { callee, .. }
                    | OpCode::DirectCall { callee, .. }
                    | OpCode::CallMethod { callee, .. }
                    | OpCode::SuperCall { callee, .. }
                    | OpCode::CallSpread { callee, .. }
                    | OpCode::DirectCallSpread { callee, .. }
                    | OpCode::CallMethodSpread { callee, .. }
                    | OpCode::SuperCallSpread { callee, .. }
                    | OpCode::New { callee, .. },
                ) => Some(*callee),
                _ => None,
            };
            if let Some(reg) = callee_reg {
                let start = call_ip.saturating_sub(12);
                for op in proto.code[start..call_ip].iter().rev() {
                    match *op {
                        OpCode::GetPropIc { dst, name_idx, .. } if dst == reg => {
                            let key_arc = self.read_const_str_arc(frame.proto_id, name_idx);
                            let key = key_arc.as_deref().unwrap_or("");
                            hint = format!(" (property '{key}')");
                            break;
                        }
                        OpCode::GetGlobal { dst, name_idx } if dst == reg => {
                            let key_arc = self.read_const_str_arc(frame.proto_id, name_idx);
                            let key = key_arc.as_deref().unwrap_or("");
                            hint = format!(" (global '{key}')");
                            break;
                        }
                        _ if opcode_writes_reg(op, reg) => break,
                        _ => {}
                    }
                }
            }
        }
        let val_str = self.format_value(callee);
        format!(
            "Value '{val_str}'{hint} is not a function{}",
            self.format_stack_suffix()
        )
    }

    /// Builds the rest array and `arguments` object for a call, as the callee requests.
    fn build_call_arg_objects(
        &mut self,
        handle: Handle,
        args: &[JsValue],
        layout: CallLayout,
    ) -> EcmaResult<(Option<JsValue>, Option<JsValue>)> {
        let rest_val = if layout.has_rest {
            let rest = if args.len() > layout.param_count {
                args[layout.param_count..].to_vec()
            } else {
                Vec::new()
            };
            Some(JsValue::from_handle(self.heap.alloc_array(rest)?))
        } else {
            None
        };
        if layout.arguments_reg.is_none() {
            return Ok((rest_val, None));
        }
        let root_mark = self.save_roots();
        if let Some(rv) = rest_val {
            self.push_root(rv);
        }
        let args_val = self.build_arguments_object(handle, args, layout.is_strict);
        self.restore_roots(root_mark);
        Ok((rest_val, Some(args_val?)))
    }

    /// Allocates the `arguments` object for a call to `handle`.
    fn build_arguments_object(
        &mut self,
        handle: Handle,
        args: &[JsValue],
        is_strict: bool,
    ) -> EcmaResult<JsValue> {
        let ah = self.heap.alloc_object(self.object_proto)?;
        self.push_root(JsValue::from_handle(ah));
        self.heap
            .set_host_data(ah, Box::new(crate::builtins::ArgumentsData))?;
        let index_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        for (i, arg) in args.iter().copied().enumerate() {
            let _ = self.heap.define_property(
                ah,
                &i.to_string(),
                arg,
                index_desc,
                &mut self.shapes,
            )?;
        }
        let non_enum_wc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, false, true),
        );
        let _ = self.heap.define_property(
            ah,
            "length",
            JsValue::from_f64(args.len() as f64),
            non_enum_wc,
            &mut self.shapes,
        )?;
        if let Some(arr_proto) = self.array_proto
            && let Some(sym_ctor) = self.globals.get("Symbol").copied()
            && let Ok(iter_sym) = self.get_property(sym_ctor, "iterator")
            && iter_sym
                .as_handle()
                .is_some_and(|sh| matches!(self.heap.get(sh), Some(HeapObject::Symbol(_))))
        {
            let iter_key = self.to_property_key(iter_sym).into_owned();
            if let Ok(arr_iter) = self.get_property(JsValue::from_handle(arr_proto), &iter_key)
                && !arr_iter.is_undefined()
            {
                let _ = self.heap.define_property(
                    ah,
                    &iter_key,
                    arr_iter,
                    non_enum_wc,
                    &mut self.shapes,
                )?;
            }
        }
        if is_strict {
            let throw_fn = match self.throw_type_error {
                Some(h) => JsValue::from_handle(h),
                None => {
                    fn strict_args_callee_throw(
                        _vm: &mut Vm,
                        _this: JsValue,
                        _args: &[JsValue],
                    ) -> EcmaResult<JsValue> {
                        Err(EcmaError::TypeError(
                            "'caller', 'callee', and 'arguments' properties may not be accessed on strict mode functions or the arguments objects for calls to them".into(),
                        ))
                    }
                    let h = self.alloc_builtin(strict_args_callee_throw)?;
                    self.throw_type_error = h.as_handle();
                    h
                }
            };
            self.define_accessor(
                ah,
                "callee",
                Some(throw_fn),
                Some(throw_fn),
                crate::property::PropertyAttributes::new(false, false, false),
            )?;
        } else {
            let _ = self.heap.define_property(
                ah,
                "callee",
                JsValue::from_handle(handle),
                non_enum_wc,
                &mut self.shapes,
            )?;
        }
        Ok(JsValue::from_handle(ah))
    }

    /// Pushes the callee frame for `handle` and fills its parameter registers.
    ///
    /// Attaches extras only for `new.target`, a captured `with` stack, or an async promise.
    #[allow(clippy::too_many_arguments)]
    fn push_call_frame(
        &mut self,
        handle: Handle,
        proto_id: u32,
        upvalues: Option<std::rc::Rc<[crate::heap::UpvalueId]>>,
        this_val: JsValue,
        new_target: JsValue,
        flags: u16,
        args: &[JsValue],
        layout: CallLayout,
        arg_objects: (Option<JsValue>, Option<JsValue>),
    ) -> EcmaResult<usize> {
        let mut frame = Frame::new(proto_id, 0, layout.reg_count, this_val);
        frame.flags = flags;
        frame.callee = JsValue::from_handle(handle);
        frame.argc = u16::try_from(args.len()).unwrap_or(u16::MAX);
        let frame_idx = self.push_frame(frame)?;
        if upvalues.is_some()
            && let Some(l) = self.frames.locals_or_alloc(frame_idx)
        {
            l.upvalues = upvalues;
        }
        if !new_target.is_undefined()
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.new_target = new_target;
        }
        if let Some(HeapObject::Function(f)) = self.heap.get(handle)
            && let Some(ws) = f.captured_with_stack.as_deref()
            && !ws.is_empty()
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.with_stack.extend_from_slice(ws);
        }
        let (rest_val, args_val) = arg_objects;
        let regs = self.frame_regs_mut(frame_idx);
        let n = layout.param_count.min(regs.len());
        for (i, slot) in regs[..n].iter_mut().enumerate() {
            *slot = args.get(i).copied().unwrap_or_else(JsValue::undefined);
        }
        if let Some(rv) = rest_val
            && let Some(slot) = regs.get_mut(layout.param_count)
        {
            *slot = rv;
        }
        if let Some(reg) = layout.arguments_reg
            && let Some(av) = args_val
            && let Some(slot) = regs.get_mut(reg as usize)
        {
            *slot = av;
        }
        Ok(frame_idx)
    }

    /// Starts a call to the non-generator bytecode function `handle`.
    ///
    /// Runs the callee in native JIT code when possible. Otherwise pushes its frame
    /// and returns the frame index without running it.
    fn start_js_call(
        &mut self,
        handle: Handle,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsCallStart> {
        let (proto_id, upvalues, is_async, bound_this, bound_new_target, is_derived_ctor, has_with) =
            match self.heap.get(handle) {
                Some(HeapObject::Function(f)) => (
                    f.proto_id,
                    f.upvalues.clone(),
                    f.is_async,
                    f.bound_this,
                    f.bound_new_target,
                    f.super_ctor.is_some(),
                    f.captured_with_stack
                        .as_deref()
                        .is_some_and(|ws| !ws.is_empty()),
                ),
                _ => return Err(EcmaError::TypeError("Invalid function".into())),
            };
        self.materialize_lazy_proto(proto_id)?;
        let Some((layout, is_arrow, is_class_ctor)) = self.call_layout(proto_id) else {
            return Err(EcmaError::TypeError("Missing function prototype".into()));
        };
        let effective_new_target = bound_new_target.unwrap_or(new_target);
        if is_class_ctor && effective_new_target.is_undefined() {
            return Err(EcmaError::TypeError(
                "Class constructor cannot be invoked without 'new'".into(),
            ));
        }
        let effective_this =
            self.call_this_value(bound_this.unwrap_or(this_val), is_derived_ctor, is_arrow, layout);
        #[cfg(feature = "jit")]
        self.poll_bg_compilations();
        self.maybe_promote_tier1(proto_id);
        #[cfg(feature = "jit")]
        if !is_async
            && !has_with
            && effective_new_target.is_undefined()
            && let Some(res) =
                self.try_exec_native_jit(proto_id, args, effective_this, upvalues.as_ref())
        {
            return res.map(JsCallStart::Done);
        }
        #[cfg(not(feature = "jit"))]
        let _ = has_with;
        let arg_objects = self.build_call_arg_objects(handle, args, layout)?;
        let async_promise = if is_async {
            Some(self.heap.alloc_promise()?)
        } else {
            None
        };
        let mut flags = 0;
        if is_derived_ctor {
            flags |= FRAME_DERIVED_CTOR;
        }
        if is_async {
            flags |= FRAME_ASYNC;
        }
        let frame_idx = self.push_call_frame(
            handle,
            proto_id,
            upvalues,
            effective_this,
            effective_new_target,
            flags,
            args,
            layout,
            arg_objects,
        )?;
        if let Some(p) = async_promise
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.async_promise = Some(p);
        }
        Ok(JsCallStart::Pushed(frame_idx))
    }

    /// Reads the register layout and call flags of `proto_id`.
    #[inline]
    fn call_layout(&self, proto_id: u32) -> Option<(CallLayout, bool, bool)> {
        self.protos.get(proto_id as usize).map(|p| {
            (
                CallLayout {
                    reg_count: p.reg_count as usize,
                    param_count: p.param_count as usize,
                    has_rest: p.has_rest,
                    arguments_reg: p.arguments_reg,
                    is_strict: p.is_strict,
                },
                p.is_arrow,
                p.is_class_ctor,
            )
        })
    }

    /// Computes the callee `this` binding per OrdinaryCallBindThis.
    fn call_this_value(
        &mut self,
        this_val: JsValue,
        is_derived_ctor: bool,
        is_arrow: bool,
        layout: CallLayout,
    ) -> JsValue {
        if is_derived_ctor {
            return JsValue::empty();
        }
        if is_arrow || layout.is_strict || self.global_this.is_undefined() {
            return this_val;
        }
        if this_val.is_nullish() {
            return self.global_this;
        }
        if !this_val.is_empty()
            && is_primitive_value(this_val)
            && let Ok(obj_ctor) = self.get_property(self.global_this, "Object")
            && let Ok(boxed) = self.call_value(obj_ctor, JsValue::undefined(), &[this_val])
        {
            return boxed;
        }
        this_val
    }

    fn call_js_function(
        &mut self,
        handle: crate::value::Handle,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let is_generator = match self.heap.get(handle) {
            Some(HeapObject::Function(f)) => f.is_generator,
            _ => return Err(EcmaError::TypeError("Invalid function".into())),
        };
        if is_generator {
            return self.call_generator_function(handle, this_val, args, new_target);
        }
        let frame_idx = match self.start_js_call(handle, this_val, args, new_target)? {
            JsCallStart::Done(v) => return Ok(v),
            JsCallStart::Pushed(idx) => idx,
        };
        let async_promise = self.frames.extras(frame_idx).and_then(|e| e.async_promise);
        let res = self.run_frame_loop(frame_idx);
        let _ = self.pop_frame();

        if let Some(promise) = async_promise {
            match res {
                Ok(FrameExit::Return(val)) => self.fulfill_promise(promise, val),
                Ok(FrameExit::SuspendedAsync(_)) => {}
                Ok(FrameExit::SuspendedYield { value, .. }) => self.fulfill_promise(promise, value),
                Err(err) => {
                    let reason = if let Some(exc) = self.pending_exception.take() {
                        exc
                    } else {
                        self.error_to_js_value(&err)?
                    };
                    self.reject_promise(promise, reason);
                }
            }
            Ok(JsValue::from_handle(promise))
        } else {
            match res? {
                FrameExit::Return(val) => Ok(val),
                FrameExit::SuspendedAsync(p) => Ok(JsValue::from_handle(p)),
                FrameExit::SuspendedYield { value, .. } => Ok(value),
            }
        }
    }

    /// Calls a generator function: runs its prologue and returns the generator object.
    fn call_generator_function(
        &mut self,
        handle: Handle,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let (proto_id, upvalues, is_async, bound_this, bound_new_target, is_derived_ctor) =
            match self.heap.get(handle) {
                Some(HeapObject::Function(f)) => (
                    f.proto_id,
                    f.upvalues.clone(),
                    f.is_async,
                    f.bound_this,
                    f.bound_new_target,
                    f.super_ctor.is_some(),
                ),
                _ => return Err(EcmaError::TypeError("Invalid function".into())),
            };
        self.materialize_lazy_proto(proto_id)?;
        let Some((layout, is_arrow, is_class_ctor)) = self.call_layout(proto_id) else {
            return Err(EcmaError::TypeError("Missing function prototype".into()));
        };
        let effective_new_target = bound_new_target.unwrap_or(new_target);
        if is_class_ctor && effective_new_target.is_undefined() {
            return Err(EcmaError::TypeError(
                "Class constructor cannot be invoked without 'new'".into(),
            ));
        }
        let effective_this =
            self.call_this_value(bound_this.unwrap_or(this_val), is_derived_ctor, is_arrow, layout);
        let arg_objects = self.build_call_arg_objects(handle, args, layout)?;
        let frame_idx = self.push_call_frame(
            handle,
            proto_id,
            upvalues,
            effective_this,
            effective_new_target,
            FRAME_GENERATOR,
            args,
            layout,
            arg_objects,
        )?;
        let res = self.run_frame_loop(frame_idx);
        let saved_regs = if matches!(res, Ok(FrameExit::SuspendedYield { .. })) {
            self.frame_regs(frame_idx).to_vec()
        } else {
            Vec::new()
        };
        let saved = self.pop_frame_saved();
        let gen_obj = match res? {
            FrameExit::SuspendedYield { dst, .. } => {
                let (ip, has_boxed, try_stack, pending_throws, locals) = match saved {
                    Some(f) => {
                        let extras = f.extras.unwrap_or_default();
                        (
                            f.frame.ip,
                            f.frame.has_boxed,
                            extras
                                .try_stack
                                .into_iter()
                                .map(|h| (h.catch_target, h.catch_reg, h.finally_target))
                                .collect(),
                            extras.pending_throws,
                            f.locals,
                        )
                    }
                    None => (
                        0,
                        false,
                        Vec::new(),
                        Vec::new(),
                        crate::vm::frame::FrameLocals::default(),
                    ),
                };
                crate::heap::JsGenerator {
                    proto_id,
                    ip,
                    regs: saved_regs,
                    boxed: locals.boxed,
                    has_boxed,
                    upvalues: locals.upvalues,
                    this_val: effective_this,
                    try_stack,
                    pending_throws,
                    yield_dst: dst,
                    state: crate::heap::GeneratorState::SuspendedStart,
                    is_async,
                }
            }
            FrameExit::Return(_) | FrameExit::SuspendedAsync(_) => {
                let saved_upvalues = saved.and_then(|f| f.locals.upvalues);
                crate::heap::JsGenerator {
                    proto_id,
                    ip: 0,
                    regs: Vec::new(),
                    boxed: Vec::new(),
                    has_boxed: false,
                    upvalues: saved_upvalues,
                    this_val: effective_this,
                    try_stack: Vec::new(),
                    pending_throws: Vec::new(),
                    yield_dst: 0,
                    state: crate::heap::GeneratorState::Completed,
                    is_async,
                }
            }
        };
        let gh = self.heap.alloc(HeapObject::Generator(Box::new(gen_obj)))?;
        Ok(JsValue::from_handle(gh))
    }

    fn maybe_promote_tier1(&mut self, proto_id: u32) -> bool {
        let should_collect = self.protos.get(proto_id as usize).is_some_and(|p| {
            p.tier != crate::bytecode::Tier::Tier1
                && p.hotness.saturating_add(1) == self.hot_threshold
        });
        let captured_locals = if should_collect {
            self.collect_captured_local_regs(proto_id)
        } else {
            Vec::new()
        };
        let (baseline_crossed, jit_crossed, is_hot) = {
            let Some(proto) = self.protos.get_mut(proto_id as usize) else {
                return false;
            };
            proto.hotness = proto.hotness.saturating_add(1);
            let crossed = proto.hotness == self.hot_threshold;
            if crossed {
                if optimize_proto(proto, &captured_locals) {
                    self.stats.tier1_compilations += 1;
                }
                proto.has_loop = proto
                    .code
                    .iter()
                    .any(|op| matches!(op, crate::bytecode::OpCode::LoopBack { .. }));
            }
            #[cfg(feature = "jit")]
            let baseline_crossed = self.baseline_threshold > 0
                && self.baseline_threshold < u32::MAX
                && proto.hotness == self.baseline_threshold;
            #[cfg(not(feature = "jit"))]
            let baseline_crossed = false;
            #[cfg(feature = "jit")]
            let target_jit_threshold = if proto.has_loop {
                self.jit_threshold
            } else {
                Self::compute_loop_free_work_call_threshold(
                    self.jit_loop_free_threshold,
                    self.sync_jit,
                    proto.code.len(),
                )
            };
            #[cfg(feature = "jit")]
            let jit_crossed = proto.hotness == target_jit_threshold;
            #[cfg(not(feature = "jit"))]
            let jit_crossed = false;
            (
                baseline_crossed,
                jit_crossed,
                proto.hotness >= self.hot_threshold,
            )
        };
        #[cfg(feature = "jit")]
        if baseline_crossed {
            self.maybe_compile_baseline_jit(proto_id);
        }
        #[cfg(feature = "jit")]
        if jit_crossed {
            self.maybe_compile_native_jit(proto_id);
        }
        #[cfg(feature = "jit")]
        if is_hot
            && matches!(
                self.jit_table.get(proto_id as usize),
                Some(Some(e)) if e.compiled.is_none()
            )
        {
            return false;
        }
        #[cfg(not(feature = "jit"))]
        let _ = (baseline_crossed, jit_crossed);
        is_hot
    }

    /// Returns the call count needed for a loop-free function of `code_len` ops
    /// to accumulate `jit_loop_free_threshold * 64` bytecode ops of work.
    ///
    /// - Default `jit_loop_free_threshold = 256` -> 16,384 ops:
    ///   - 5-op callback -> 3,277 calls (300 calls = 1,500 ops stays in interp/Baseline)
    ///   - 64-op function -> 256 calls (unchanged)
    ///   - 200-op straight-line function -> 82 calls (promotes 3x faster!)
    #[cfg(feature = "jit")]
    pub(super) fn compute_loop_free_work_call_threshold(
        jit_loop_free_threshold: u32,
        sync_jit: bool,
        code_len: usize,
    ) -> u32 {
        if jit_loop_free_threshold == u32::MAX {
            return u32::MAX;
        }
        if sync_jit {
            return jit_loop_free_threshold;
        }
        let ops = (code_len as u64).max(1);
        let floor = u64::from(jit_loop_free_threshold);
        let work_target = u64::from(jit_loop_free_threshold.max(64)).saturating_mul(16);
        let calls = work_target.div_ceil(ops);
        u32::try_from(calls.clamp(floor.min(4_096), 4_096)).unwrap_or(4_096)
    }

    #[cfg(feature = "jit")]
    pub(super) fn loop_free_work_call_threshold(&self, code_len: usize) -> u32 {
        Self::compute_loop_free_work_call_threshold(
            self.jit_loop_free_threshold,
            self.sync_jit,
            code_len,
        )
    }

    pub(crate) fn read_const_str_arc(
        &self,
        proto_id: u32,
        idx: u16,
    ) -> Option<std::sync::Arc<str>> {
        self.protos
            .get(proto_id as usize)
            .and_then(|p| p.constants.get(idx as usize))
            .and_then(|c| match c {
                Constant::String(s) => Some(std::sync::Arc::clone(s)),
                Constant::Number(_) | Constant::BigInt(_) => None,
            })
    }

    pub(crate) fn record_index_fb(&mut self, proto_id: u32, pc: usize, obj: JsValue) {
        let bit = if let Some(oh) = obj.as_handle() {
            match oh.kind() {
                HeapKind::Array => crate::bytecode::IDX_FB_ARRAY,
                HeapKind::TypedArray => match self.heap.get(oh) {
                    Some(HeapObject::TypedArray(ta)) => match ta.kind {
                        crate::heap::TypedArrayKind::Float32 => crate::bytecode::IDX_FB_TA_F32,
                        crate::heap::TypedArrayKind::Int32 => crate::bytecode::IDX_FB_TA_I32,
                        crate::heap::TypedArrayKind::Float64 => crate::bytecode::IDX_FB_TA_F64,
                        _ => crate::bytecode::IDX_FB_OTHER,
                    },
                    _ => crate::bytecode::IDX_FB_OTHER,
                },
                _ => crate::bytecode::IDX_FB_OTHER,
            }
        } else {
            crate::bytecode::IDX_FB_OTHER
        };
        if let Some(proto) = self.protos.get_mut(proto_id as usize)
            && proto.record_index_feedback(pc, bit)
        {
            proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
        }
    }

    /// Runs frame `entry_idx` until it returns, suspends, or throws.
    ///
    /// Calls to plain bytecode functions push a frame and continue in this loop.
    /// Every frame above `entry_idx` is popped before this returns.
    pub(super) fn run_frame_loop(&mut self, entry_idx: usize) -> EcmaResult<FrameExit> {
        let res = self.run_frame_loop_inner(entry_idx);
        while self.frames.len() > entry_idx + 1 {
            let _ = self.pop_frame();
        }
        res
    }

    /// Returns `(proto_id, ip, reg_base, reg_end)` of frame `frame_idx`.
    #[inline]
    fn frame_cursor(&self, frame_idx: usize) -> Option<(u32, usize, usize, usize)> {
        self.frames
            .get(frame_idx)
            .map(|f| (f.proto_id, f.ip, f.reg_base, f.reg_base + f.reg_count))
    }

    /// Pops flat child frame `frame_idx` and writes `val` into the caller's call destination.
    ///
    /// Returns the caller frame index.
    fn flat_return(&mut self, frame_idx: usize, val: JsValue) -> usize {
        let _ = self.pop_frame();
        let caller = frame_idx - 1;
        let dst = self.frames.get(caller).and_then(|f| {
            let call_ip = f.ip.checked_sub(1)?;
            match self.protos.get(f.proto_id as usize)?.code.get(call_ip)? {
                OpCode::Call { dst, .. }
                | OpCode::CallMethod { dst, .. }
                | OpCode::CallSpread { dst, .. }
                | OpCode::CallMethodSpread { dst, .. } => Some(*dst),
                _ => None,
            }
        });
        if let Some(dst) = dst {
            self.write_reg(caller, dst, val);
        }
        caller
    }

    fn run_frame_loop_inner(&mut self, entry_idx: usize) -> EcmaResult<FrameExit> {
        let mut last_gc_inst = self.stats.instructions_executed;
        let mut gc_interval: u64 = 1024;
        let mut oom_retry_ip: Option<usize> = None;
        let mut frame_idx = entry_idx;
        let Some((mut proto_id, mut ip, mut reg_base, mut reg_end)) = self.frame_cursor(frame_idx)
        else {
            return Ok(FrameExit::Return(JsValue::undefined()));
        };
        loop {
            let Some(op) = self
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.code.get(ip))
                .copied()
            else {
                if frame_idx == entry_idx {
                    return Ok(FrameExit::Return(JsValue::undefined()));
                }
                frame_idx = self.flat_return(frame_idx, JsValue::undefined());
                match self.frame_cursor(frame_idx) {
                    Some(c) => (proto_id, ip, reg_base, reg_end) = c,
                    None => return Ok(FrameExit::Return(JsValue::undefined())),
                }
                continue;
            };
            let cur_ip = ip;
            ip += 1;
            self.stats.instructions_executed += 1;
            if (self.stats.instructions_executed & 255) == 0 {
                let max = self.heap.max_heap_bytes();
                if self.heap.should_collect()
                    && self
                        .stats
                        .instructions_executed
                        .saturating_sub(last_gc_inst)
                        >= gc_interval
                {
                    let reclaimed = self.collect_garbage_auto();
                    last_gc_inst = self.stats.instructions_executed;
                    if reclaimed < max / 16 {
                        gc_interval = gc_interval.saturating_mul(2).min(65_536);
                    } else {
                        gc_interval = 1024;
                    }
                }
            }
            if (self.stats.instructions_executed & 1023) == 0 {
                self.check_watchdog()?;
            }

            let step = match op {
                OpCode::Nop => Ok(None),
                OpCode::LoadSmi { dst, val } => {
                    if !self.frames[frame_idx].has_boxed {
                        if let Some(slot) = self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                        {
                            *slot = JsValue::from_int(val);
                        }
                    } else {
                        self.write_reg(frame_idx, dst, JsValue::from_int(val));
                    }
                    Ok(None)
                }
                OpCode::LoadUndef { dst } => {
                    if !self.frames[frame_idx].has_boxed {
                        if let Some(slot) = self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                        {
                            *slot = JsValue::undefined();
                        }
                    } else {
                        self.write_reg(frame_idx, dst, JsValue::undefined());
                    }
                    Ok(None)
                }
                OpCode::LoadNull { dst } => {
                    if !self.frames[frame_idx].has_boxed {
                        if let Some(slot) = self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                        {
                            *slot = JsValue::null();
                        }
                    } else {
                        self.write_reg(frame_idx, dst, JsValue::null());
                    }
                    Ok(None)
                }
                OpCode::LoadBool { dst, val } => {
                    if !self.frames[frame_idx].has_boxed {
                        if let Some(slot) = self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                        {
                            *slot = JsValue::from_bool(val);
                        }
                    } else {
                        self.write_reg(frame_idx, dst, JsValue::from_bool(val));
                    }
                    Ok(None)
                }
                OpCode::LoadThis { dst } => {
                    let frame = &self.frames[frame_idx];
                    let t = frame.this_val;
                    if t.is_empty() {
                        Err(EcmaError::ReferenceError(
                            "Must call super constructor in derived class before accessing 'this' or returning from derived constructor".into(),
                        ))
                    } else {
                        if !frame.has_boxed {
                            if let Some(slot) =
                                self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                            {
                                *slot = t;
                            }
                        } else {
                            self.write_reg(frame_idx, dst, t);
                        }
                        Ok(None)
                    }
                }
                OpCode::Move { dst, src } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let v = regs
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let Some(slot) = regs.get_mut(dst as usize) {
                            *slot = v;
                        }
                    } else {
                        let v = self.read_reg(frame_idx, src);
                        self.write_reg(frame_idx, dst, v);
                    }
                    Ok(None)
                }
                OpCode::LoadConst { dst, idx } => {
                    match self
                        .protos
                        .get(proto_id as usize)
                        .and_then(|p| p.constants.get(idx as usize))
                    {
                        Some(Constant::Number(n)) => {
                            let val = JsValue::from_f64(*n);
                            if !self.frames[frame_idx].has_boxed {
                                if let Some(slot) =
                                    self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                                {
                                    *slot = val;
                                }
                            } else {
                                self.write_reg(frame_idx, dst, val);
                            }
                            Ok(None)
                        }
                        Some(Constant::String(_)) => {
                            self.frames[frame_idx].ip = ip;
                            let res = self.get_or_alloc_const_string(proto_id, u32::from(idx));
                            res.map(|h| {
                                let val = JsValue::from_handle(h);
                                if !self.frames[frame_idx].has_boxed {
                                    if let Some(slot) =
                                        self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                                    {
                                        *slot = val;
                                    }
                                } else {
                                    self.write_reg(frame_idx, dst, val);
                                }
                                None
                            })
                        }
                        None => {
                            if !self.frames[frame_idx].has_boxed {
                                if let Some(slot) =
                                    self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                                {
                                    *slot = JsValue::undefined();
                                }
                            } else {
                                self.write_reg(frame_idx, dst, JsValue::undefined());
                            }
                            Ok(None)
                        }
                        _ => {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::GetGlobal { dst, name_idx } => {
                    let p_idx = proto_id as usize;
                    let n_idx = name_idx as usize;
                    let epoch = self.global_epoch;
                    let cached = self
                        .proto_global_ic
                        .get(p_idx)
                        .and_then(|row| row.get(n_idx))
                        .copied()
                        .filter(|e| e.epoch == epoch)
                        .map(|e| e.value);
                    let res = if let Some(v) = cached {
                        Ok(v)
                    } else {
                        let name = self
                            .protos
                            .get(p_idx)
                            .and_then(|p| p.constants.get(n_idx))
                            .and_then(|c| match c {
                                Constant::String(s) => Some(s.as_ref()),
                                Constant::Number(_) | Constant::BigInt(_) => None,
                            })
                            .unwrap_or("");
                        if name.as_bytes().first() == Some(&b'_')
                            && let Some(mod_url) = name.strip_prefix("__ecmar_mod_ns_")
                        {
                            Ok(self
                                .modules
                                .get(mod_url)
                                .copied()
                                .map(JsValue::from_handle)
                                .unwrap_or_else(JsValue::undefined))
                        } else if let Some(v) = self.globals.get(name).copied() {
                            if self.proto_global_ic.len() <= p_idx {
                                self.proto_global_ic.resize_with(p_idx + 1, Vec::new);
                            }
                            let const_len = self
                                .protos
                                .get(p_idx)
                                .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
                            let row = &mut self.proto_global_ic[p_idx];
                            if row.len() < const_len {
                                row.resize(
                                    const_len,
                                    crate::vm::GlobalIcEntry {
                                        epoch: 0,
                                        value: JsValue::undefined(),
                                    },
                                );
                            }
                            row[n_idx] = crate::vm::GlobalIcEntry { epoch, value: v };
                            Ok(v)
                        } else {
                            let name_owned = name.to_owned();
                            if !self.global_this.is_undefined()
                                && self.has_property_str(self.global_this, &name_owned)
                            {
                                self.frames[frame_idx].ip = ip;
                                self.get_property(self.global_this, &name_owned)
                            } else if matches!(
                                self.protos.get(p_idx).and_then(|p| p.code.get(ip)),
                                Some(OpCode::Typeof { src, .. }) if *src == dst
                            ) {
                                Ok(JsValue::undefined())
                            } else {
                                Err(EcmaError::ReferenceError(format!(
                                    "{name_owned} is not defined"
                                )))
                            }
                        }
                    };
                    match res {
                        Ok(val) => {
                            if !self.frames[frame_idx].has_boxed {
                                if let Some(slot) =
                                    self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                                {
                                    *slot = val;
                                }
                            } else {
                                self.write_reg(frame_idx, dst, val);
                            }
                            Ok(None)
                        }
                        Err(err) => Err(err),
                    }
                }
                OpCode::SetGlobal { name_idx, src } => {
                    if self.frames.has_with(frame_idx) {
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_one(frame_idx, proto_id, op);
                        ip = self.frames[frame_idx].ip;
                        r
                    } else {
                        let val = if !self.frames[frame_idx].has_boxed {
                            self.reg_stack[reg_base..reg_end]
                                .get(src as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined)
                        } else {
                            self.read_reg(frame_idx, src)
                        };
                        let (name, is_strict) = self
                            .protos
                            .get(proto_id as usize)
                            .map(|p| {
                                let name = p
                                    .constants
                                    .get(name_idx as usize)
                                    .and_then(|c| match c {
                                        Constant::String(s) => Some(s.as_ref()),
                                        Constant::Number(_) | Constant::BigInt(_) => None,
                                    })
                                    .unwrap_or("");
                                (name, p.is_strict)
                            })
                            .unwrap_or(("", false));
                        if self.global_consts.contains(name) && self.globals.contains_key(name) {
                            let msg = format!("Assignment to constant variable '{name}'");
                            return Err(EcmaError::TypeError(msg));
                        }
                        if let Some(gt) = self.global_this.as_handle() {
                            let is_readonly =
                                match self.heap.get_property_descriptor(gt, name, &self.shapes) {
                                    Some((_, desc)) => match desc.kind {
                                        crate::property::PropertyKind::Data => !desc.attrs.writable,
                                        crate::property::PropertyKind::Accessor {
                                            setter, ..
                                        } => setter.is_none(),
                                    },
                                    None => matches!(name, "NaN" | "Infinity" | "undefined"),
                                };
                            if is_readonly {
                                if is_strict {
                                    return Err(EcmaError::TypeError(format!(
                                        "Cannot assign to read only property '{name}' of object"
                                    )));
                                }
                                continue;
                            }
                        }
                        let is_new = if let Some(slot) = self.globals.get_mut(name) {
                            *slot = val;
                            false
                        } else if is_strict && frame_idx > 0 {
                            return Err(EcmaError::ReferenceError(format!(
                                "{name} is not defined"
                            )));
                        } else {
                            self.globals.insert(name.to_owned(), val);
                            true
                        };
                        if let Some(gt) = self.global_this.as_handle() {
                            if self.heap.get_own_property(gt, name, &self.shapes).is_some() {
                                let _ = self.heap.set_property(gt, name, val, &mut self.shapes);
                            } else if is_new {
                                let desc = crate::property::PropertyDescriptor::data(
                                    crate::property::PropertyAttributes::new(true, true, true),
                                );
                                let _ = self.heap.define_property(
                                    gt,
                                    name,
                                    val,
                                    desc,
                                    &mut self.shapes,
                                );
                            }
                        }
                        self.bump_global_epoch();
                        Ok(None)
                    }
                }
                OpCode::GetPropIc {
                    dst,
                    obj,
                    name_idx,
                    ic_idx,
                } => {
                    let receiver = if !self.frames[frame_idx].has_boxed {
                        self.reg_stack[reg_base..reg_end]
                            .get(obj as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined)
                    } else {
                        self.read_reg(frame_idx, obj)
                    };
                    if let Some(val) = self.try_get_prop_ic_fast(receiver, proto_id, ic_idx) {
                        if !self.frames[frame_idx].has_boxed {
                            if let Some(slot) =
                                self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                            {
                                *slot = val;
                            }
                        } else {
                            self.write_reg(frame_idx, dst, val);
                        }
                        Ok(None)
                    } else if let Some(h) = receiver.as_handle()
                        && h.kind() == HeapKind::Proxy
                    {
                        self.frames[frame_idx].ip = ip;
                        let r = self
                            .get_or_alloc_const_string(proto_id, u32::from(name_idx))
                            .and_then(|key_h| {
                                crate::builtins::proxy_get_with_handle(self, h, key_h, receiver)
                            });
                        ip = self.frames[frame_idx].ip;
                        r.map(|val| {
                            if !self.frames[frame_idx].has_boxed {
                                if let Some(slot) =
                                    self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                                {
                                    *slot = val;
                                }
                            } else {
                                self.write_reg(frame_idx, dst, val);
                            }
                            None
                        })
                    } else {
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_one(frame_idx, proto_id, op);
                        ip = self.frames[frame_idx].ip;
                        r
                    }
                }
                OpCode::SetPropIc {
                    obj,
                    name_idx,
                    val,
                    ic_idx,
                } => {
                    let (receiver, v) = if !self.frames[frame_idx].has_boxed {
                        let regs = &self.reg_stack[reg_base..reg_end];
                        (
                            regs.get(obj as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                            regs.get(val as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                        )
                    } else {
                        (self.read_reg(frame_idx, obj), self.read_reg(frame_idx, val))
                    };
                    if self.try_set_prop_ic_fast(receiver, v, proto_id, ic_idx) {
                        Ok(None)
                    } else if let Some(h) = receiver.as_handle()
                        && h.kind() == HeapKind::Proxy
                    {
                        self.frames[frame_idx].ip = ip;
                        let r = self
                            .get_or_alloc_const_string(proto_id, u32::from(name_idx))
                            .and_then(|key_h| {
                                let ok = crate::builtins::proxy_set_with_handle(
                                    self, h, key_h, v, receiver,
                                )?;
                                if !ok && self.is_current_frame_strict() {
                                    return Err(EcmaError::TypeError(
                                        "'set' on proxy: trap returned falsish".into(),
                                    ));
                                }
                                Ok(())
                            });
                        ip = self.frames[frame_idx].ip;
                        r.map(|()| None)
                    } else {
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_one(frame_idx, proto_id, op);
                        ip = self.frames[frame_idx].ip;
                        r
                    }
                }
                OpCode::DefineOwnPropIc { .. } => {
                    self.frames[frame_idx].ip = ip;
                    let r = self.exec_one(frame_idx, proto_id, op);
                    ip = self.frames[frame_idx].ip;
                    r
                }
                OpCode::GetIndex { dst, obj, key } => {
                    let (o, k) = if !self.frames[frame_idx].has_boxed {
                        let regs = &self.reg_stack[reg_base..reg_end];
                        (
                            regs.get(obj as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                            regs.get(key as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                        )
                    } else {
                        (self.read_reg(frame_idx, obj), self.read_reg(frame_idx, key))
                    };
                    self.record_index_fb(proto_id, cur_ip, o);
                    if let Some(oh) = o.as_handle()
                        && oh.kind() == HeapKind::Array
                        && !(self.array_props_len > 0 && self.array_props.contains_key(&oh))
                        && let Some(idx_i32) = k.as_int()
                        && idx_i32 >= 0
                        && let Some(HeapObject::Array(a)) = self.heap.get(oh)
                        && let Some(slot) = a.get(idx_i32 as usize)
                        && !slot.is_empty()
                    {
                        let val = *slot;
                        if !self.frames[frame_idx].has_boxed {
                            if let Some(dst_slot) =
                                self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                            {
                                *dst_slot = val;
                            }
                        } else {
                            self.write_reg(frame_idx, dst, val);
                        }
                        Ok(None)
                    } else {
                        self.frames[frame_idx].ip = ip;
                        let r = self.get_index(o, k);
                        ip = self.frames[frame_idx].ip;
                        r.map(|v| {
                            if !self.frames[frame_idx].has_boxed {
                                if let Some(dst_slot) =
                                    self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                                {
                                    *dst_slot = v;
                                }
                            } else {
                                self.write_reg(frame_idx, dst, v);
                            }
                            None
                        })
                    }
                }
                OpCode::SetIndex { obj, key, val } => {
                    let (o, k, v) = if !self.frames[frame_idx].has_boxed {
                        let regs = &self.reg_stack[reg_base..reg_end];
                        (
                            regs.get(obj as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                            regs.get(key as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                            regs.get(val as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                        )
                    } else {
                        (
                            self.read_reg(frame_idx, obj),
                            self.read_reg(frame_idx, key),
                            self.read_reg(frame_idx, val),
                        )
                    };
                    self.record_index_fb(proto_id, cur_ip, o);
                    if let Some(oh) = o.as_handle()
                        && oh.kind() == HeapKind::Array
                        && !(self.array_props_len > 0 && self.array_props.contains_key(&oh))
                        && self.effective_builtin_proto(oh, self.array_proto) == self.array_proto
                        && let Some(idx_i32) = k.as_int()
                        && idx_i32 >= 0
                        && let Some(HeapObject::Array(a)) = self.heap.get_mut(oh)
                        && let Some(slot) = a.get_mut(idx_i32 as usize)
                        && !slot.is_empty()
                    {
                        *slot = v;
                        Ok(None)
                    } else {
                        self.frames[frame_idx].ip = ip;
                        let r = if self
                            .protos
                            .get(proto_id as usize)
                            .is_some_and(|p| p.is_strict)
                        {
                            self.set_index_strict(o, k, v)
                        } else {
                            self.set_index(o, k, v)
                        };
                        ip = self.frames[frame_idx].ip;
                        r.map(|()| None)
                    }
                }
                OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            let res = match ia.checked_add(ib) {
                                Some(sum) => JsValue::from_int(sum),
                                None => JsValue::from_f64(f64::from(ia) + f64::from(ib)),
                            };
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = res;
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_add_prim(frame_idx, dst, a, b).map(|()| None);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            let res = match ia.checked_add(ib) {
                                Some(sum) => JsValue::from_int(sum),
                                None => JsValue::from_f64(f64::from(ia) + f64::from(ib)),
                            };
                            self.write_reg(frame_idx, dst, res);
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_add_prim(frame_idx, dst, a, b).map(|()| None);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::IncLocal { dst } => {
                    if !self.frames[frame_idx].has_boxed {
                        let v = self.reg_stack[reg_base..reg_end]
                            .get(dst as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let Some(i) = v.as_int() {
                            let res = match i.checked_add(1) {
                                Some(n) => JsValue::from_int(n),
                                None => JsValue::from_f64(f64::from(i) + 1.0),
                            };
                            if let Some(slot) =
                                self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                            {
                                *slot = res;
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_inc_local(frame_idx, dst).map(|()| None);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let v = self.read_reg(frame_idx, dst);
                        if let Some(i) = v.as_int() {
                            let res = match i.checked_add(1) {
                                Some(n) => JsValue::from_int(n),
                                None => JsValue::from_f64(f64::from(i) + 1.0),
                            };
                            self.write_reg(frame_idx, dst, res);
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_inc_local(frame_idx, dst).map(|()| None);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::Sub { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = Self::number_to_value(x - y);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            self.write_reg(frame_idx, dst, Self::number_to_value(x - y));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::Mul { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = Self::number_to_value(x * y);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            self.write_reg(frame_idx, dst, Self::number_to_value(x * y));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::Div { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = Self::number_to_value(x / y);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            self.write_reg(frame_idx, dst, Self::number_to_value(x / y));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = JsValue::from_bool(ia < ib);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            self.write_reg(frame_idx, dst, JsValue::from_bool(ia < ib));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::LtEq { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = JsValue::from_bool(ia <= ib);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            self.write_reg(frame_idx, dst, JsValue::from_bool(ia <= ib));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::Gt { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = JsValue::from_bool(ia > ib);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            self.write_reg(frame_idx, dst, JsValue::from_bool(ia > ib));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::GtEq { dst, a, b } => {
                    if !self.frames[frame_idx].has_boxed {
                        let regs = &mut self.reg_stack[reg_base..reg_end];
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = JsValue::from_bool(ia >= ib);
                            }
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    } else {
                        let va = self.read_reg(frame_idx, a);
                        let vb = self.read_reg(frame_idx, b);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            self.write_reg(frame_idx, dst, JsValue::from_bool(ia >= ib));
                            Ok(None)
                        } else {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_one(frame_idx, proto_id, op);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                    }
                }
                OpCode::StrictEq { dst, a, b } => {
                    let (va, vb) = if !self.frames[frame_idx].has_boxed {
                        let regs = &self.reg_stack[reg_base..reg_end];
                        (
                            regs.get(a as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                            regs.get(b as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                        )
                    } else {
                        (self.read_reg(frame_idx, a), self.read_reg(frame_idx, b))
                    };
                    let eq = self.strict_eq(va, vb);
                    if !self.frames[frame_idx].has_boxed {
                        if let Some(slot) = self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                        {
                            *slot = JsValue::from_bool(eq);
                        }
                    } else {
                        self.write_reg(frame_idx, dst, JsValue::from_bool(eq));
                    }
                    Ok(None)
                }
                OpCode::StrictNe { dst, a, b } => {
                    let (va, vb) = if !self.frames[frame_idx].has_boxed {
                        let regs = &self.reg_stack[reg_base..reg_end];
                        (
                            regs.get(a as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                            regs.get(b as usize)
                                .copied()
                                .unwrap_or_else(JsValue::undefined),
                        )
                    } else {
                        (self.read_reg(frame_idx, a), self.read_reg(frame_idx, b))
                    };
                    let eq = self.strict_eq(va, vb);
                    if !self.frames[frame_idx].has_boxed {
                        if let Some(slot) = self.reg_stack[reg_base..reg_end].get_mut(dst as usize)
                        {
                            *slot = JsValue::from_bool(!eq);
                        }
                    } else {
                        self.write_reg(frame_idx, dst, JsValue::from_bool(!eq));
                    }
                    Ok(None)
                }
                OpCode::Jump { target } => {
                    ip = target as usize;
                    Ok(None)
                }
                OpCode::JumpIfFalse { cond, target } => {
                    let val = if !self.frames[frame_idx].has_boxed {
                        self.reg_stack[reg_base..reg_end]
                            .get(cond as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined)
                    } else {
                        self.read_reg(frame_idx, cond)
                    };
                    if !self.is_truthy(val) || self.is_html_dda_value(val) {
                        ip = target as usize;
                    }
                    Ok(None)
                }
                OpCode::JumpIfTrue { cond, target } => {
                    let val = if !self.frames[frame_idx].has_boxed {
                        self.reg_stack[reg_base..reg_end]
                            .get(cond as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined)
                    } else {
                        self.read_reg(frame_idx, cond)
                    };
                    if self.is_truthy(val) && !self.is_html_dda_value(val) {
                        ip = target as usize;
                    }
                    Ok(None)
                }
                OpCode::LoopBack { target } => {
                    self.consume_fuel()?;
                    #[cfg(feature = "jit")]
                    self.add_proto_backedge_work(proto_id, 1);
                    #[cfg(feature = "jit")]
                    self.poll_bg_compilations();
                    let is_hot = self.maybe_promote_tier1(proto_id);
                    #[cfg(feature = "jit")]
                    {
                        let osr = if is_hot {
                            self.frames[frame_idx].ip = ip;
                            self.try_exec_osr(frame_idx, proto_id, target)
                        } else {
                            crate::vm::exec_helpers::OsrOutcome::Skip
                        };
                        match osr {
                            crate::vm::exec_helpers::OsrOutcome::Return(val) => {
                                Ok(Some(FrameExit::Return(val)))
                            }
                            crate::vm::exec_helpers::OsrOutcome::Error(err) => {
                                ip = self.frames[frame_idx].ip;
                                Err(err)
                            }
                            crate::vm::exec_helpers::OsrOutcome::Deopt => {
                                ip = self.frames[frame_idx].ip;
                                continue;
                            }
                            crate::vm::exec_helpers::OsrOutcome::Skip => {
                                ip = target as usize;
                                Ok(None)
                            }
                        }
                    }
                    #[cfg(not(feature = "jit"))]
                    {
                        let _ = is_hot;
                        ip = target as usize;
                        Ok(None)
                    }
                }
                OpCode::Return { src } => {
                    let val = if !self.frames[frame_idx].has_boxed {
                        self.reg_stack[reg_base..reg_end]
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined)
                    } else {
                        self.read_reg(frame_idx, src)
                    };
                    if val.is_undefined() {
                        if self.frames[frame_idx].this_val.is_empty() {
                            Err(EcmaError::ReferenceError(
                                "Must call super constructor in derived class before accessing 'this' or returning from derived constructor".into(),
                            ))
                        } else if self.frames[frame_idx].is_derived_ctor() {
                            Ok(Some(FrameExit::Return(self.frames[frame_idx].this_val)))
                        } else {
                            Ok(Some(FrameExit::Return(val)))
                        }
                    } else {
                        Ok(Some(FrameExit::Return(val)))
                    }
                }
                OpCode::Call { .. }
                | OpCode::CallMethod { .. }
                | OpCode::CallSpread { .. }
                | OpCode::CallMethodSpread { .. } => {
                    self.frames[frame_idx].ip = ip;
                    match self.try_flat_call(frame_idx, op) {
                        Ok(FlatCall::Pushed(callee_idx)) => {
                            frame_idx = callee_idx;
                            match self.frame_cursor(frame_idx) {
                                Some(c) => (proto_id, ip, reg_base, reg_end) = c,
                                None => return Ok(FrameExit::Return(JsValue::undefined())),
                            }
                            oom_retry_ip = None;
                            continue;
                        }
                        Ok(FlatCall::Done) => {
                            ip = self.frames[frame_idx].ip;
                            Ok(None)
                        }
                        Ok(FlatCall::Fallback) => {
                            let r = self.exec_call_op(frame_idx, op).map(|()| None);
                            ip = self.frames[frame_idx].ip;
                            r
                        }
                        Err(err) => Err(err),
                    }
                }
                OpCode::DirectCall { .. }
                | OpCode::SuperCall { .. }
                | OpCode::New { .. }
                | OpCode::DirectCallSpread { .. }
                | OpCode::SuperCallSpread { .. }
                | OpCode::NewSpread { .. } => {
                    self.frames[frame_idx].ip = ip;
                    let r = self.exec_call_op(frame_idx, op).map(|()| None);
                    ip = self.frames[frame_idx].ip;
                    r
                }
                _ => {
                    self.frames[frame_idx].ip = ip;
                    let r = self.exec_one(frame_idx, proto_id, op);
                    ip = self.frames[frame_idx].ip;
                    r
                }
            };
            let step = match step {
                Ok(Some(FrameExit::Return(val))) if frame_idx > entry_idx => {
                    frame_idx = self.flat_return(frame_idx, val);
                    match self.frame_cursor(frame_idx) {
                        Some(c) => (proto_id, ip, reg_base, reg_end) = c,
                        None => return Ok(FrameExit::Return(val)),
                    }
                    Ok(None)
                }
                Ok(Some(_)) if frame_idx > entry_idx => Err(EcmaError::TypeError(
                    "Cannot suspend a frame entered by a plain call".into(),
                )),
                other => other,
            };
            match step {
                Ok(Some(exit)) => return Ok(exit),
                Ok(None) => {
                    oom_retry_ip = None;
                }
                Err(EcmaError::OutOfMemory) if oom_retry_ip != Some(cur_ip) => {
                    let reclaimed = self.collect_garbage();
                    if reclaimed > 0 {
                        oom_retry_ip = Some(cur_ip);
                        ip = cur_ip;
                        self.frames[frame_idx].ip = cur_ip;
                        continue;
                    }
                    self.frames[frame_idx].ip = ip;
                    frame_idx = self.unwind_to_handler(entry_idx, frame_idx, &EcmaError::OutOfMemory)?;
                    match self.frame_cursor(frame_idx) {
                        Some(c) => (proto_id, ip, reg_base, reg_end) = c,
                        None => return Err(EcmaError::OutOfMemory),
                    }
                }
                Err(err) => {
                    self.frames[frame_idx].ip = ip;
                    frame_idx = self.unwind_to_handler(entry_idx, frame_idx, &err)?;
                    match self.frame_cursor(frame_idx) {
                        Some(c) => (proto_id, ip, reg_base, reg_end) = c,
                        None => return Err(err),
                    }
                }
            }
        }
    }

    /// Finds a handler for `err`, popping flat child frames down to `entry_idx`.
    ///
    /// Returns the frame index that resumes at its handler. Returns `err` when
    /// no frame up to and including `entry_idx` handles it.
    fn unwind_to_handler(
        &mut self,
        entry_idx: usize,
        mut frame_idx: usize,
        err: &EcmaError,
    ) -> EcmaResult<usize> {
        loop {
            if self.handle_exception(frame_idx, err)? {
                return Ok(frame_idx);
            }
            if frame_idx <= entry_idx {
                return Err(err.clone());
            }
            let _ = self.pop_frame();
            frame_idx -= 1;
        }
    }

    fn get_template_object(&mut self, proto_id: u32, idx: u16) -> EcmaResult<JsValue> {
        let Some(site) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.template_sites.get(idx as usize))
            .cloned()
        else {
            return Err(EcmaError::TypeError("Invalid template site index".into()));
        };
        if let Some(&cached) = self.template_cache.get(&site.site_id) {
            return Ok(JsValue::from_handle(cached));
        }
        let mark = self.save_roots();
        let res = (|| -> EcmaResult<JsValue> {
            let mut cooked_elems = Vec::with_capacity(site.cooked.len());
            for s in site.cooked {
                let v = self.heap.alloc_string(s)?;
                self.push_root(v);
                cooked_elems.push(v);
            }
            let cooked_h = self.heap.alloc_array(cooked_elems)?;
            self.push_root(JsValue::from_handle(cooked_h));

            let mut raw_elems = Vec::with_capacity(site.raw.len());
            for s in site.raw {
                let v = self.heap.alloc_string(s)?;
                self.push_root(v);
                raw_elems.push(v);
            }
            let raw_h = self.heap.alloc_array(raw_elems)?;
            self.push_root(JsValue::from_handle(raw_h));

            let bag = self.resolve_prop_target(cooked_h)?;
            let _ = self.heap.set_property(
                bag,
                "raw",
                JsValue::from_handle(raw_h),
                &mut self.shapes,
            )?;
            self.heap.freeze_object(bag, &self.shapes)?;
            self.template_cache.insert(site.site_id, cooked_h);
            Ok(JsValue::from_handle(cooked_h))
        })();
        self.restore_roots(mark);
        res
    }

    pub(crate) fn error_to_js_value(&mut self, err: &EcmaError) -> EcmaResult<JsValue> {
        match err {
            EcmaError::Thrown(m) => {
                if let Some(val) = self.pending_exception.take() {
                    Ok(val)
                } else {
                    self.heap.alloc_string(m.clone())
                }
            }
            EcmaError::TypeError(m) => {
                crate::builtins::alloc_error_object(self, "TypeError", m, None)
            }
            EcmaError::ReferenceError(m) => {
                crate::builtins::alloc_error_object(self, "ReferenceError", m, None)
            }
            EcmaError::RangeError(m) => {
                crate::builtins::alloc_error_object(self, "RangeError", m, None)
            }
            EcmaError::SyntaxError(m) => {
                crate::builtins::alloc_error_object(self, "SyntaxError", m, None)
            }
            other => self.heap.alloc_string(other.to_string()),
        }
    }

    const GEN_RETURN_SENTINEL: &'static str = "\0__ecmar_gen_return__";

    /// Resumes a sync or async generator for `.return(val)`, unwinding active `finally` blocks.
    #[inline(never)]
    pub(crate) fn resume_generator_return(
        &mut self,
        gen_h: Handle,
        return_val: JsValue,
    ) -> EcmaResult<JsValue> {
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(gen_h));
        self.push_root(return_val);
        let body_res = (|| -> EcmaResult<JsValue> {
            let snapshot = match self.heap.get_mut(gen_h) {
                Some(HeapObject::Generator(g)) => match g.state {
                    GeneratorState::Executing => {
                        return Err(EcmaError::TypeError("Generator is already running".into()));
                    }
                    GeneratorState::SuspendedYield
                        if g.try_stack.iter().any(|&(_, _, ft)| ft != u32::MAX) =>
                    {
                        g.state = GeneratorState::Executing;
                        g.clone()
                    }
                    _ => {
                        let is_async = g.is_async;
                        g.state = GeneratorState::Completed;
                        g.regs.clear();
                        g.boxed.clear();
                        g.has_boxed = false;
                        g.try_stack.clear();
                        g.pending_throws.clear();
                        let res = crate::builtins::make_iter_result(self, return_val, true)?;
                        if is_async {
                            let p = self.heap.alloc_promise()?;
                            self.fulfill_promise(p, res);
                            return Ok(JsValue::from_handle(p));
                        }
                        return Ok(res);
                    }
                },
                _ => return Err(EcmaError::TypeError("Expected Generator receiver".into())),
            };

            let mut frame = Frame::new(
                snapshot.proto_id,
                0,
                snapshot.regs.len(),
                snapshot.this_val,
            );
            frame.ip = snapshot.ip;
            frame.has_boxed = snapshot.has_boxed;
            frame.flags = FRAME_GENERATOR;
            let async_promise = if snapshot.is_async {
                frame.flags |= FRAME_ASYNC;
                Some(self.heap.alloc_promise()?)
            } else {
                None
            };
            let extras = crate::vm::state::FrameExtras {
                try_stack: snapshot
                    .try_stack
                    .into_iter()
                    .map(|(catch_target, catch_reg, finally_target)| TryHandler {
                        catch_target,
                        catch_reg,
                        finally_target,
                        with_depth: 0,
                    })
                    .collect(),
                pending_throws: snapshot.pending_throws,
                async_promise,
                generator: Some(gen_h),
                ..crate::vm::state::FrameExtras::default()
            };
            let saved_frame = crate::vm::state::SavedFrame {
                frame,
                extras: Some(extras),
                locals: crate::vm::frame::FrameLocals {
                    boxed: snapshot.boxed,
                    upvalues: snapshot.upvalues,
                },
            };

            let frame_idx = self.push_saved_frame_with_regs(saved_frame, &snapshot.regs)?;
            self.pending_exception = Some(return_val);
            let sentinel = EcmaError::Thrown(Self::GEN_RETURN_SENTINEL.to_owned());
            let handled = match self.handle_exception(frame_idx, &sentinel) {
                Ok(h) => h,
                Err(e) => {
                    self.pending_exception = None;
                    self.pop_frame();
                    return Err(e);
                }
            };
            if !handled {
                let val = self.pending_exception.take().unwrap_or(return_val);
                self.pop_frame();
                if let Some(HeapObject::Generator(g)) = self.heap.get_mut(gen_h) {
                    g.state = GeneratorState::Completed;
                    g.regs.clear();
                    g.boxed.clear();
                    g.has_boxed = false;
                    g.try_stack.clear();
                    g.pending_throws.clear();
                }
                let step = crate::builtins::make_iter_result(self, val, true)?;
                if let Some(p) = async_promise {
                    self.fulfill_promise(p, step);
                    return Ok(JsValue::from_handle(p));
                }
                return Ok(step);
            }

            let res = self.run_frame_loop(frame_idx);
            let saved_regs = if matches!(res, Ok(FrameExit::SuspendedYield { .. })) {
                self.frame_regs(frame_idx).to_vec()
            } else {
                Vec::new()
            };
            let saved = self.pop_frame_saved();
            match res {
                Ok(FrameExit::SuspendedYield { value, dst }) => {
                    if let Some(f) = saved
                        && let Some(HeapObject::Generator(g)) = self.heap.get_mut(gen_h)
                    {
                        let extras = f.extras.unwrap_or_default();
                        g.ip = f.frame.ip;
                        g.regs = saved_regs;
                        g.boxed = f.locals.boxed;
                        g.has_boxed = f.frame.has_boxed;
                        g.try_stack = extras
                            .try_stack
                            .into_iter()
                            .map(|h| (h.catch_target, h.catch_reg, h.finally_target))
                            .collect();
                        g.pending_throws = extras.pending_throws;
                        g.yield_dst = dst;
                        g.state = GeneratorState::SuspendedYield;
                    }
                    let step = crate::builtins::make_iter_result(self, value, false)?;
                    if let Some(p) = async_promise {
                        self.fulfill_promise(p, step);
                        Ok(JsValue::from_handle(p))
                    } else {
                        Ok(step)
                    }
                }
                Ok(FrameExit::Return(val)) => {
                    if let Some(HeapObject::Generator(g)) = self.heap.get_mut(gen_h) {
                        g.state = GeneratorState::Completed;
                        g.regs.clear();
                        g.boxed.clear();
                        g.has_boxed = false;
                        g.try_stack.clear();
                        g.pending_throws.clear();
                    }
                    let step = crate::builtins::make_iter_result(self, val, true)?;
                    if let Some(p) = async_promise {
                        self.fulfill_promise(p, step);
                        Ok(JsValue::from_handle(p))
                    } else {
                        Ok(step)
                    }
                }
                Ok(FrameExit::SuspendedAsync(p)) => {
                    if let Some(HeapObject::Generator(g)) = self.heap.get_mut(gen_h) {
                        g.state = GeneratorState::SuspendedYield;
                    }
                    Ok(JsValue::from_handle(p))
                }
                Err(err) => {
                    if let Some(HeapObject::Generator(g)) = self.heap.get_mut(gen_h) {
                        g.state = GeneratorState::Completed;
                        g.regs.clear();
                        g.boxed.clear();
                        g.has_boxed = false;
                        g.try_stack.clear();
                        g.pending_throws.clear();
                    }
                    if matches!(&err, EcmaError::Thrown(s) if s == Self::GEN_RETURN_SENTINEL) {
                        let val = self.pending_exception.take().unwrap_or(return_val);
                        let step = crate::builtins::make_iter_result(self, val, true)?;
                        if let Some(p) = async_promise {
                            self.fulfill_promise(p, step);
                            Ok(JsValue::from_handle(p))
                        } else {
                            Ok(step)
                        }
                    } else if let Some(p) = async_promise {
                        let reason = if let Some(exc) = self.pending_exception.take() {
                            exc
                        } else {
                            self.error_to_js_value(&err)?
                        };
                        self.reject_promise(p, reason);
                        Ok(JsValue::from_handle(p))
                    } else {
                        Err(err)
                    }
                }
            }
        })();
        self.restore_roots(root_mark);
        body_res
    }

    pub(crate) fn handle_exception(
        &mut self,
        frame_idx: usize,
        err: &EcmaError,
    ) -> EcmaResult<bool> {
        if matches!(
            err,
            EcmaError::FuelExhausted | EcmaError::OutOfMemory | EcmaError::Timeout
        ) {
            return Ok(false);
        }
        if self
            .frames
            .extras(frame_idx)
            .is_none_or(|e| e.try_stack.is_empty())
        {
            return Ok(false);
        }
        if matches!(err, EcmaError::Thrown(s) if s == Self::GEN_RETURN_SENTINEL) {
            let saved_exc = self.pending_exception.take();
            loop {
                let handler = self
                    .frames
                    .extras_mut(frame_idx)
                    .and_then(|f| f.try_stack.pop());
                let Some(h) = handler else {
                    self.pending_exception = saved_exc;
                    return Ok(false);
                };
                if let Some(f) = self.frames.extras_mut(frame_idx) {
                    f.with_stack.truncate(h.with_depth);
                }
                if h.finally_target != u32::MAX {
                    if let Some(f) = self.frames.extras_mut(frame_idx) {
                        f.pending_throws
                            .push((h.finally_target, err.clone(), saved_exc));
                    }
                    if let Some(f) = self.frames.get_mut(frame_idx) {
                        f.ip = h.finally_target as usize;
                    }
                    return Ok(true);
                }
            }
        }
        let handler = self
            .frames
            .extras_mut(frame_idx)
            .and_then(|f| f.try_stack.pop());
        let Some(h) = handler else {
            return Ok(false);
        };
        if let Some(f) = self.frames.extras_mut(frame_idx) {
            f.with_stack.truncate(h.with_depth);
        }
        if h.catch_target != u32::MAX {
            let val = self.error_to_js_value(err)?;
            self.write_reg(frame_idx, h.catch_reg, val);
            if h.finally_target != u32::MAX
                && let Some(f) = self.frames.extras_mut(frame_idx)
            {
                f.try_stack.push(TryHandler {
                    catch_target: u32::MAX,
                    catch_reg: 0,
                    finally_target: h.finally_target,
                    with_depth: h.with_depth,
                });
            }
            if let Some(f) = self.frames.get_mut(frame_idx) {
                f.ip = h.catch_target as usize;
            }
            return Ok(true);
        }
        if h.finally_target != u32::MAX {
            let saved_exc = self.pending_exception.take();
            if let Some(f) = self.frames.extras_mut(frame_idx) {
                f.pending_throws
                    .push((h.finally_target, err.clone(), saved_exc));
            }
            if let Some(f) = self.frames.get_mut(frame_idx) {
                f.ip = h.finally_target as usize;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Copies `argc` registers starting at `base` into a pooled argument buffer.
    fn take_reg_args(&mut self, frame_idx: usize, base: u16, argc: u16) -> Vec<JsValue> {
        let mut args = self.arg_pool.pop().unwrap_or_default();
        for i in 0..argc {
            args.push(self.read_reg(frame_idx, base + i));
        }
        args
    }

    /// Returns an argument buffer to the pool.
    fn give_args(&mut self, mut args: Vec<JsValue>) {
        args.clear();
        if self.arg_pool.len() < crate::vm::state::ARG_POOL_MAX {
            self.arg_pool.push(args);
        }
    }

    /// Tries to run a plain call to a bytecode function without Rust recursion.
    ///
    /// Handles `Call`, `CallMethod`, `CallSpread`, and `CallMethodSpread` with at most
    /// `INLINE_ARGS_CAP` arguments to a non-async, non-generator closure. Any other
    /// callee returns `FlatCall::Fallback` before any side effect.
    #[inline(never)]
    fn try_flat_call(&mut self, frame_idx: usize, op: OpCode) -> EcmaResult<FlatCall> {
        let (dst, callee_reg, this_reg, src, call_ic) = match op {
            OpCode::Call {
                dst,
                callee,
                base,
                argc,
                call_ic_idx,
            } => (
                dst,
                callee,
                None,
                ArgSource::Regs { base, argc },
                Some(call_ic_idx),
            ),
            OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc,
                call_ic_idx,
            } => (
                dst,
                callee,
                Some(this_reg),
                ArgSource::Regs { base, argc },
                Some(call_ic_idx),
            ),
            OpCode::CallSpread {
                dst,
                callee,
                args_arr,
            } => (dst, callee, None, ArgSource::Array(args_arr), None),
            OpCode::CallMethodSpread {
                dst,
                this_reg,
                callee,
                args_arr,
            } => (dst, callee, Some(this_reg), ArgSource::Array(args_arr), None),
            _ => return Ok(FlatCall::Fallback),
        };
        let f = self.read_reg(frame_idx, callee_reg);
        let Some(handle) = f.as_handle().filter(|h| h.kind() == HeapKind::Function) else {
            return Ok(FlatCall::Fallback);
        };
        let eligible = matches!(
            self.heap.get(handle),
            Some(HeapObject::Function(func)) if !func.is_async && !func.is_generator
        );
        if !eligible {
            return Ok(FlatCall::Fallback);
        }
        let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
        let n = match src {
            ArgSource::Regs { base, argc } => {
                let n = argc as usize;
                if n > INLINE_ARGS_CAP {
                    return Ok(FlatCall::Fallback);
                }
                for (i, slot) in buf[..n].iter_mut().enumerate() {
                    *slot = self.read_reg(frame_idx, base + i as u16);
                }
                n
            }
            ArgSource::Array(reg) => {
                let arr_v = self.read_reg(frame_idx, reg);
                match arr_v.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) if vec.len() <= INLINE_ARGS_CAP => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec);
                        len
                    }
                    Some(HeapObject::Array(_)) => return Ok(FlatCall::Fallback),
                    _ => 0,
                }
            }
        };
        let this_val = match this_reg {
            Some(r) => self.read_reg(frame_idx, r),
            None => JsValue::undefined(),
        };
        if let Some(ic) = call_ic {
            self.record_call_ic(self.frames[frame_idx].proto_id, ic, f);
        }
        self.direct_eval_call = false;
        self.consume_fuel()?;
        if self.frames.len() >= self.max_call_depth {
            return Err(EcmaError::RangeError(format!(
                "maximum call stack size exceeded{}",
                self.format_stack_suffix()
            )));
        }
        match self.start_js_call(handle, this_val, &buf[..n], JsValue::undefined())? {
            JsCallStart::Done(v) => {
                self.write_reg(frame_idx, dst, v);
                Ok(FlatCall::Done)
            }
            JsCallStart::Pushed(idx) => Ok(FlatCall::Pushed(idx)),
        }
    }

    /// Executes call and constructor opcodes in a small stack frame so deep JS
    /// recursion does not keep `exec_one`'s large debug frame on the Rust stack.
    #[inline(never)]
    fn exec_call_op(&mut self, frame_idx: usize, op: OpCode) -> EcmaResult<()> {
        match op {
            OpCode::Call {
                dst,
                callee,
                base,
                argc,
                call_ic_idx,
            } => {
                let f = self.read_reg(frame_idx, callee);
                self.record_call_ic(self.frames[frame_idx].proto_id, call_ic_idx, f);
                let n = argc as usize;
                let out = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.call_value(f, JsValue::undefined(), &buf[..n])?
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.call_value(f, JsValue::undefined(), &args);
                    self.give_args(args);
                    res?
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::DirectCall {
                dst,
                callee,
                base,
                argc,
                call_ic_idx,
            } => {
                let f = self.read_reg(frame_idx, callee);
                self.record_call_ic(self.frames[frame_idx].proto_id, call_ic_idx, f);
                let n = argc as usize;
                self.direct_eval_call = true;
                let res = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.call_value(f, JsValue::undefined(), &buf[..n])
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.call_value(f, JsValue::undefined(), &args);
                    self.give_args(args);
                    res
                };
                self.direct_eval_call = false;
                self.write_reg(frame_idx, dst, res?);
            }
            OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc,
                call_ic_idx,
            } => {
                let this_val = self.read_reg(frame_idx, this_reg);
                let f = self.read_reg(frame_idx, callee);
                self.record_call_ic(self.frames[frame_idx].proto_id, call_ic_idx, f);
                let n = argc as usize;
                let out = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.call_value(f, this_val, &buf[..n])?
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.call_value(f, this_val, &args);
                    self.give_args(args);
                    res?
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::SuperCall {
                dst,
                this_reg: _,
                callee,
                base,
                argc,
            } => {
                let cur_this = self
                    .frames
                    .get(frame_idx)
                    .map(|fr| fr.this_val)
                    .unwrap_or_else(JsValue::undefined);
                if !cur_this.is_empty() {
                    return Err(EcmaError::ReferenceError(
                        "Super constructor may only be called once".into(),
                    ));
                }
                let nt = self.frames.new_target(frame_idx);
                let f = nt
                    .as_handle()
                    .and_then(|start| {
                        let mut cur = Some(start);
                        let mut guard = 0usize;
                        while let Some(h) = cur {
                            if guard > 64 {
                                break;
                            }
                            guard += 1;
                            if let Some(HeapObject::Function(func)) = self.heap.get(h) {
                                if func.proto_id == self.frames[frame_idx].proto_id {
                                    return Some(
                                        func.proto
                                            .map(JsValue::from_handle)
                                            .unwrap_or_else(JsValue::null),
                                    );
                                }
                                cur = func.proto;
                            } else {
                                break;
                            }
                        }
                        None
                    })
                    .unwrap_or_else(|| self.read_reg(frame_idx, callee));
                let is_native_builtin = f
                    .as_handle()
                    .and_then(|h| match self.heap.get(h) {
                        Some(HeapObject::NativeFn(id)) => Some(matches!(
                            self.natives.get(id.0 as usize),
                            Some(NativeCallable::Builtin(..))
                        )),
                        _ => None,
                    })
                    .unwrap_or(false);
                let n = argc as usize;
                let out = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.exec_new_with_target(f, &buf[..n], Some(nt))?
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.exec_new_with_target(f, &args, Some(nt));
                    self.give_args(args);
                    res?
                };
                if is_native_builtin
                    && !nt.is_undefined()
                    && let Some(new_h) = out.as_handle()
                    && new_h.kind() == HeapKind::Object
                    && let Some(op) = self
                        .get_property(nt, "prototype")
                        .ok()
                        .and_then(|v| v.as_handle())
                        .filter(|h| h.kind() == HeapKind::Object)
                    && let Some(HeapObject::Object(no)) = self.heap.get_mut(new_h)
                    && no.proto != Some(op)
                {
                    no.proto = Some(op);
                    self.heap.mark_as_prototype(op);
                }
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::New {
                dst,
                callee,
                base,
                argc,
            } => {
                let ctor = self.read_reg(frame_idx, callee);
                let n = argc as usize;
                let out = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.exec_new(ctor, &buf[..n])?
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.exec_new(ctor, &args);
                    self.give_args(args);
                    res?
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::CallSpread {
                dst,
                callee,
                args_arr,
            } => {
                let f = self.read_reg(frame_idx, callee);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); 8];
                let out = match arr_v.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec);
                        self.call_value(f, JsValue::undefined(), &buf[..len])?
                    }
                    Some(HeapObject::Array(vec)) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec);
                        let res = self.call_value(f, JsValue::undefined(), &args);
                        self.give_args(args);
                        res?
                    }
                    _ => self.call_value(f, JsValue::undefined(), &[])?,
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::DirectCallSpread {
                dst,
                callee,
                args_arr,
            } => {
                let f = self.read_reg(frame_idx, callee);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); 8];
                self.direct_eval_call = true;
                let res = match arr_v.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec);
                        self.call_value(f, JsValue::undefined(), &buf[..len])
                    }
                    Some(HeapObject::Array(vec)) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec);
                        let res = self.call_value(f, JsValue::undefined(), &args);
                        self.give_args(args);
                        res
                    }
                    _ => self.call_value(f, JsValue::undefined(), &[]),
                };
                self.direct_eval_call = false;
                self.write_reg(frame_idx, dst, res?);
            }
            OpCode::CallMethodSpread {
                dst,
                this_reg,
                callee,
                args_arr,
            } => {
                let this_val = self.read_reg(frame_idx, this_reg);
                let f = self.read_reg(frame_idx, callee);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); 8];
                let out = match arr_v.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec);
                        self.call_value(f, this_val, &buf[..len])?
                    }
                    Some(HeapObject::Array(vec)) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec);
                        let res = self.call_value(f, this_val, &args);
                        self.give_args(args);
                        res?
                    }
                    _ => self.call_value(f, this_val, &[])?,
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::SuperCallSpread {
                dst,
                this_reg: _,
                callee,
                args_arr,
            } => {
                let cur_this = self
                    .frames
                    .get(frame_idx)
                    .map(|fr| fr.this_val)
                    .unwrap_or_else(JsValue::undefined);
                if !cur_this.is_empty() {
                    return Err(EcmaError::ReferenceError(
                        "Super constructor may only be called once".into(),
                    ));
                }
                let nt = self.frames.new_target(frame_idx);
                let f = nt
                    .as_handle()
                    .and_then(|start| {
                        let mut cur = Some(start);
                        let mut guard = 0usize;
                        while let Some(h) = cur {
                            if guard > 64 {
                                break;
                            }
                            guard += 1;
                            if let Some(HeapObject::Function(func)) = self.heap.get(h) {
                                if func.proto_id == self.frames[frame_idx].proto_id {
                                    return Some(
                                        func.proto
                                            .map(JsValue::from_handle)
                                            .unwrap_or_else(JsValue::null),
                                    );
                                }
                                cur = func.proto;
                            } else {
                                break;
                            }
                        }
                        None
                    })
                    .unwrap_or_else(|| self.read_reg(frame_idx, callee));
                let is_native_builtin = f
                    .as_handle()
                    .and_then(|h| match self.heap.get(h) {
                        Some(HeapObject::NativeFn(id)) => Some(matches!(
                            self.natives.get(id.0 as usize),
                            Some(NativeCallable::Builtin(..))
                        )),
                        _ => None,
                    })
                    .unwrap_or(false);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); 8];
                let out = match arr_v.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec);
                        self.exec_new_with_target(f, &buf[..len], Some(nt))?
                    }
                    Some(HeapObject::Array(vec)) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec);
                        let res = self.exec_new_with_target(f, &args, Some(nt));
                        self.give_args(args);
                        res?
                    }
                    _ => self.exec_new_with_target(f, &[], Some(nt))?,
                };
                if is_native_builtin
                    && !nt.is_undefined()
                    && let Some(new_h) = out.as_handle()
                    && new_h.kind() == HeapKind::Object
                    && let Some(op) = self
                        .get_property(nt, "prototype")
                        .ok()
                        .and_then(|v| v.as_handle())
                        .filter(|h| h.kind() == HeapKind::Object)
                    && let Some(HeapObject::Object(no)) = self.heap.get_mut(new_h)
                    && no.proto != Some(op)
                {
                    no.proto = Some(op);
                    self.heap.mark_as_prototype(op);
                }
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::NewSpread {
                dst,
                callee,
                args_arr,
            } => {
                let ctor = self.read_reg(frame_idx, callee);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); 8];
                let out = match arr_v.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec);
                        self.exec_new(ctor, &buf[..len])?
                    }
                    Some(HeapObject::Array(vec)) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec);
                        let res = self.exec_new(ctor, &args);
                        self.give_args(args);
                        res?
                    }
                    _ => self.exec_new(ctor, &[])?,
                };
                self.write_reg(frame_idx, dst, out);
            }
            _ => {}
        }
        Ok(())
    }

    #[inline(never)]
    pub(crate) fn exec_one(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        op: OpCode,
    ) -> EcmaResult<Option<FrameExit>> {
        match op {
            OpCode::Nop => {}
            OpCode::LoadConst { dst, idx } => {
                let c = self
                    .protos
                    .get(proto_id as usize)
                    .and_then(|p| p.constants.get(idx as usize))
                    .cloned();
                let val = match c {
                    Some(Constant::Number(n)) => JsValue::from_f64(n),
                    Some(Constant::BigInt(n)) => self.heap.alloc_bigint(n)?,
                    Some(Constant::String(_)) => {
                        let h = self.get_or_alloc_const_string(proto_id, u32::from(idx))?;
                        JsValue::from_handle(h)
                    }
                    None => JsValue::undefined(),
                };
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::LoadSmi { dst, val } => self.write_reg(frame_idx, dst, JsValue::from_int(val)),
            OpCode::LoadUndef { dst } => self.write_reg(frame_idx, dst, JsValue::undefined()),
            OpCode::LoadNull { dst } => self.write_reg(frame_idx, dst, JsValue::null()),
            OpCode::LoadBool { dst, val } => {
                self.write_reg(frame_idx, dst, JsValue::from_bool(val));
            }
            OpCode::LoadThis { dst } => {
                let t = self
                    .frames
                    .get(frame_idx)
                    .map(|f| f.this_val)
                    .unwrap_or_else(JsValue::undefined);
                if t.is_empty() {
                    return Err(EcmaError::ReferenceError(
                        "Must call super constructor in derived class before accessing 'this' or returning from derived constructor".into(),
                    ));
                }
                self.write_reg(frame_idx, dst, t);
            }
            OpCode::LoadNewTarget { dst } => {
                let nt = self.frames.new_target(frame_idx);
                self.write_reg(frame_idx, dst, nt);
            }
            OpCode::BindSuperThis { src } => {
                let val = self.read_reg(frame_idx, src);
                if let Some(frame) = self.frames.get(frame_idx)
                    && !frame.this_val.is_empty()
                {
                    return Err(EcmaError::ReferenceError(
                        "Super constructor may only be called once".into(),
                    ));
                }
                if let Some(frame) = self.frames.get_mut(frame_idx) {
                    frame.this_val = val;
                }
            }
            OpCode::Move { dst, src } => {
                let v = self.read_reg(frame_idx, src);
                self.write_reg(frame_idx, dst, v);
            }
            OpCode::GetGlobal { dst, name_idx } => {
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                let name = name_arc.as_deref().unwrap_or("");
                let val = if let Some(mod_url) = name.strip_prefix("__ecmar_mod_ns_") {
                    self.modules
                        .get(mod_url)
                        .copied()
                        .map(JsValue::from_handle)
                        .unwrap_or_else(JsValue::undefined)
                } else if let Some(v) = self.globals.get(name).copied() {
                    v
                } else if !self.global_this.is_undefined()
                    && self.has_property_str(self.global_this, name)
                {
                    self.get_property(self.global_this, name)?
                } else {
                    let next_is_typeof = self
                        .frames
                        .get(frame_idx)
                        .map(|f| f.ip)
                        .and_then(|next_ip| {
                            self.protos
                                .get(proto_id as usize)
                                .and_then(|p| p.code.get(next_ip))
                        })
                        .is_some_and(|op| matches!(op, OpCode::Typeof { src, .. } if *src == dst));
                    if next_is_typeof {
                        JsValue::undefined()
                    } else {
                        return Err(EcmaError::ReferenceError(format!("{name} is not defined")));
                    }
                };
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetGlobal { name_idx, src } => {
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                let name = name_arc.as_deref().unwrap_or("").to_owned();
                let is_strict = self
                    .protos
                    .get(proto_id as usize)
                    .is_some_and(|p| p.is_strict);
                let val = self.read_reg(frame_idx, src);
                let with_target = {
                    let stack = self
                        .frames
                        .extras(frame_idx)
                        .filter(|f| !f.with_stack.is_empty())
                        .map(|f| f.with_stack.clone());
                    if let Some(stack) = stack {
                        let mut found = None;
                        for obj in stack.into_iter().rev() {
                            let has = if let Some(h) = obj.as_handle()
                                && h.kind() == HeapKind::Proxy
                            {
                                let key = self.heap.alloc_string(&name)?;
                                crate::builtins::proxy_has(self, h, key)?
                            } else {
                                self.has_property_str(obj, &name)
                            };
                            if has {
                                found = Some(obj);
                                break;
                            }
                        }
                        found
                    } else {
                        None
                    }
                };
                if let Some(target_obj) = with_target {
                    self.set_property(target_obj, &name, val)?;
                } else {
                    if self.global_consts.contains(&name) && self.globals.contains_key(&name) {
                        return Err(EcmaError::TypeError(format!(
                            "Assignment to constant variable '{name}'"
                        )));
                    }
                    let blocked_readonly = if let Some(gt) = self.global_this.as_handle() {
                        match self.heap.get_property_descriptor(gt, &name, &self.shapes) {
                            Some((_, desc)) => match desc.kind {
                                crate::property::PropertyKind::Data => !desc.attrs.writable,
                                crate::property::PropertyKind::Accessor { setter, .. } => {
                                    setter.is_none()
                                }
                            },
                            None => matches!(name.as_str(), "NaN" | "Infinity" | "undefined"),
                        }
                    } else {
                        false
                    };
                    if blocked_readonly {
                        if is_strict {
                            return Err(EcmaError::TypeError(format!(
                                "Cannot assign to read only property '{name}' of object"
                            )));
                        }
                    } else {
                        let is_new = if let Some(slot) = self.globals.get_mut(&name) {
                            *slot = val;
                            false
                        } else if is_strict && frame_idx > 0 {
                            return Err(EcmaError::ReferenceError(format!(
                                "{name} is not defined"
                            )));
                        } else {
                            self.globals.insert(name.clone(), val);
                            true
                        };
                        if let Some(gt) = self.global_this.as_handle() {
                            if self
                                .heap
                                .get_own_property(gt, &name, &self.shapes)
                                .is_some()
                            {
                                let _ = self.heap.set_property(gt, &name, val, &mut self.shapes);
                            } else if is_new {
                                let desc = crate::property::PropertyDescriptor::data(
                                    crate::property::PropertyAttributes::new(true, true, true),
                                );
                                let _ = self.heap.define_property(
                                    gt,
                                    &name,
                                    val,
                                    desc,
                                    &mut self.shapes,
                                );
                            }
                        }
                        self.bump_global_epoch();
                    }
                }
            }
            OpCode::BoxLocal { reg } => self.exec_box_local(frame_idx, reg)?,
            OpCode::CloseLocal { reg } => {
                if let Some(f) = self.frames.locals_or_alloc(frame_idx)
                    && let Some(slot) = f.boxed.get_mut(reg as usize)
                {
                    *slot = None;
                }
            }
            OpCode::GetUpvalue { dst, idx } => {
                let uv = self
                    .frames
                    .upvalues(frame_idx)
                    .and_then(|u| u.get(idx as usize).copied());
                let val = uv
                    .map(|u| self.heap.get_upvalue(u))
                    .unwrap_or_else(JsValue::undefined);
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetUpvalue { idx, src } => {
                let val = self.read_reg(frame_idx, src);
                let uv = self
                    .frames
                    .upvalues(frame_idx)
                    .and_then(|u| u.get(idx as usize).copied());
                if let Some(u) = uv {
                    self.heap.set_upvalue(u, val);
                }
            }
            OpCode::MakeClosure {
                dst,
                proto_id: child_id,
            } => self.exec_make_closure(frame_idx, dst, child_id)?,
            OpCode::GetPropIc {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => {
                let receiver = self.read_reg(frame_idx, obj);
                let val = if let Some(h) = receiver.as_handle()
                    && h.kind() == HeapKind::Proxy
                {
                    let key_h = self.get_or_alloc_const_string(proto_id, u32::from(name_idx))?;
                    crate::builtins::proxy_get_with_handle(self, h, key_h, receiver)?
                } else {
                    let name_arc = self.read_const_str_arc(proto_id, name_idx);
                    let name = name_arc.as_deref().unwrap_or("");
                    self.get_prop_ic(receiver, name, proto_id, ic_idx)?
                };
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetPropIc {
                obj,
                name_idx,
                val,
                ic_idx,
            } => {
                let receiver = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                if let Some(h) = receiver.as_handle()
                    && h.kind() == HeapKind::Proxy
                {
                    let key_h = self.get_or_alloc_const_string(proto_id, u32::from(name_idx))?;
                    let ok = crate::builtins::proxy_set_with_handle(self, h, key_h, v, receiver)?;
                    if !ok && self.is_current_frame_strict() {
                        return Err(EcmaError::TypeError(
                            "'set' on proxy: trap returned falsish".into(),
                        ));
                    }
                } else if self
                    .protos
                    .get(proto_id as usize)
                    .is_some_and(|p| p.is_strict)
                    && receiver.as_handle().is_some_and(|h| {
                        matches!(
                            self.heap.get(h),
                            Some(HeapObject::Object(o))
                                if o.descriptors.is_some() || o.frozen || !o.extensible
                        )
                    })
                {
                    let key_h = self.get_or_alloc_const_string(proto_id, u32::from(name_idx))?;
                    self.set_index_strict(receiver, JsValue::from_handle(key_h), v)?;
                } else {
                    let name_arc = self.read_const_str_arc(proto_id, name_idx);
                    let name = name_arc.as_deref().unwrap_or("");
                    self.set_prop_ic(receiver, name, v, proto_id, ic_idx)?;
                }
            }
            OpCode::DefineOwnPropIc {
                obj,
                name_idx,
                val,
                ic_idx,
            } => {
                let receiver = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                let name = name_arc.as_deref().unwrap_or("");
                self.define_own_prop_ic(receiver, name, v, proto_id, ic_idx)?;
            }
            OpCode::GetIndex { dst, obj, key } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let v = self.get_index(o, k)?;
                self.write_reg(frame_idx, dst, v);
            }
            OpCode::SetIndex { obj, key, val } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let v = self.read_reg(frame_idx, val);
                if self
                    .protos
                    .get(proto_id as usize)
                    .is_some_and(|p| p.is_strict)
                {
                    self.set_index_strict(o, k, v)?;
                } else {
                    self.set_index(o, k, v)?;
                }
            }
            OpCode::NewObject { dst } => {
                let h = self.heap.alloc_object(self.object_proto)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::NewArray { dst, start, count } => {
                let mut elems = Vec::with_capacity(count as usize);
                for i in 0..count {
                    elems.push(self.read_reg(frame_idx, start + i));
                }
                let h = self.heap.alloc_array(elems)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::GetTemplateObject { dst, idx } => {
                let val = self.get_template_object(proto_id, idx)?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::ArrayPush { arr, val } => {
                let a = self.read_reg(frame_idx, arr);
                let v = self.read_reg(frame_idx, val);
                if let Some(h) = a.as_handle() {
                    self.heap.grow_accounting(8)?;
                    if let Some(HeapObject::Array(vec)) = self.heap.get_mut(h) {
                        vec.push(v);
                    }
                }
            }
            OpCode::ArraySpread { arr, src } => {
                let a = self.read_reg(frame_idx, arr);
                let s = self.read_reg(frame_idx, src);
                let mut copied_inline = false;
                if let (Some(h), Some(sh)) = (a.as_handle(), s.as_handle())
                    && sh.kind() == HeapKind::Array
                    && (self.array_props_len == 0 || !self.array_props.contains_key(&sh))
                {
                    const STACK_SPREAD_CAP: usize = 16;
                    let mut stack_buf = [JsValue::undefined(); STACK_SPREAD_CAP];
                    let inline_len = match self.heap.get(sh) {
                        Some(HeapObject::Array(vec))
                            if vec.len() <= STACK_SPREAD_CAP
                                && !vec.iter().any(|v| v.is_empty()) =>
                        {
                            let len = vec.len();
                            stack_buf[..len].copy_from_slice(vec);
                            Some(len)
                        }
                        _ => None,
                    };
                    if let Some(len) = inline_len {
                        if len > 0 {
                            self.heap.grow_accounting(len.saturating_mul(8))?;
                            if let Some(HeapObject::Array(vec)) = self.heap.get_mut(h) {
                                vec.extend_from_slice(&stack_buf[..len]);
                            }
                        }
                        copied_inline = true;
                    }
                }
                if !copied_inline {
                    let items = match s.as_handle() {
                        Some(sh) => match sh.kind() {
                            HeapKind::Array
                                if (self.array_props_len == 0
                                    || !self.array_props.contains_key(&sh)) =>
                            {
                                match self.heap.get(sh) {
                                    Some(HeapObject::Array(vec))
                                        if !vec.iter().any(|v| v.is_empty()) =>
                                    {
                                        vec.clone()
                                    }
                                    Some(HeapObject::Array(_)) => {
                                        crate::builtins::collect_iterable(self, s)?
                                    }
                                    _ => Vec::new(),
                                }
                            }
                            HeapKind::TypedArray => {
                                let len = match self.heap.get(sh) {
                                    Some(HeapObject::TypedArray(ta)) => ta.length,
                                    _ => 0,
                                };
                                let mut out = Vec::with_capacity(len);
                                for i in 0..len {
                                    if let Some(v) =
                                        crate::builtins::typed_array_get_mut(&mut self.heap, sh, i)
                                    {
                                        out.push(v);
                                    }
                                }
                                out
                            }
                            _ => crate::builtins::collect_iterable(self, s)?,
                        },
                        None => Vec::new(),
                    };
                    if let Some(h) = a.as_handle()
                        && !items.is_empty()
                    {
                        self.heap.grow_accounting(items.len().saturating_mul(8))?;
                        if let Some(HeapObject::Array(vec)) = self.heap.get_mut(h) {
                            vec.extend(items);
                        }
                    }
                }
            }
            OpCode::ObjectSpread { dst, src } => {
                let d = self.read_reg(frame_idx, dst);
                let s = self.read_reg(frame_idx, src);
                if let (Some(dh), Some(sh)) = (d.as_handle(), s.as_handle()) {
                    let plain_pair = if dh != sh {
                        match (self.heap.get(sh), self.heap.get(dh)) {
                            (Some(HeapObject::Object(src_o)), Some(HeapObject::Object(dst_o)))
                                if src_o.dict.is_none()
                                    && src_o.descriptors.is_none()
                                    && !dst_o.frozen
                                    && dst_o.extensible
                                    && dst_o.dict.is_none()
                                    && dst_o.descriptors.is_none() =>
                            {
                                Some((src_o.shape, src_o.slot_len))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some((src_shape, src_slot_len)) = plain_pair
                        && (src_slot_len as usize) <= 8
                    {
                        const STACK_OBJ_CAP: usize = 8;
                        let mut stack_entries: [Option<(std::sync::Arc<str>, JsValue)>;
                            STACK_OBJ_CAP] = Default::default();
                        let mut count = 0usize;
                        let mut needs_ordered = false;
                        {
                            let keys = self.shapes.keys(src_shape);
                            for (idx, k) in keys.iter().enumerate() {
                                if idx >= src_slot_len as usize {
                                    break;
                                }
                                if Self::is_symbol_key(k)
                                    || k.as_bytes().first().is_some_and(u8::is_ascii_digit)
                                {
                                    needs_ordered = true;
                                    break;
                                }
                                if let Some(v) = self.heap.get_object_slot(sh, idx as u32) {
                                    stack_entries[count] = Some((std::sync::Arc::clone(k), v));
                                    count += 1;
                                }
                            }
                        }
                        if needs_ordered {
                            self.copy_data_properties(dh, s, &[])?;
                        } else {
                            for (k, v) in stack_entries.iter().take(count).flatten() {
                                let _ = self.heap.set_property(dh, k, *v, &mut self.shapes)?;
                            }
                        }
                    } else {
                        self.copy_data_properties(dh, s, &[])?;
                    }
                }
            }
            OpCode::ArraySlice { dst, arr, start } => {
                let a = self.read_reg(frame_idx, arr);
                let slice = match a.as_handle().and_then(|h| self.heap.get(h)) {
                    Some(HeapObject::Array(vec)) => {
                        let s = (start as usize).min(vec.len());
                        vec[s..].to_vec()
                    }
                    _ => Vec::new(),
                };
                let h = self.heap.alloc_array(slice)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::ObjectRest {
                dst,
                src,
                exclude_arr,
            } => {
                let s = self.read_reg(frame_idx, src);
                let excl_val = self.read_reg(frame_idx, exclude_arr);
                let excluded: Vec<String> =
                    match excl_val.as_handle().and_then(|h| self.heap.get(h)) {
                        Some(HeapObject::Array(vec)) => {
                            vec.iter().map(|v| self.format_value(*v)).collect()
                        }
                        _ => Vec::new(),
                    };
                let out_h = self.heap.alloc_object(self.object_proto)?;
                if s.as_handle().is_some() {
                    self.copy_data_properties(out_h, s, &excluded)?;
                }
                self.write_reg(frame_idx, dst, JsValue::from_handle(out_h));
            }
            OpCode::NewRegExp {
                dst,
                pattern_idx,
                flags_idx,
            } => {
                let pattern_arc = self.read_const_str_arc(proto_id, pattern_idx);
                let flags_arc = self.read_const_str_arc(proto_id, flags_idx);
                let re_val = crate::builtins::alloc_regexp(
                    self,
                    pattern_arc.as_deref().unwrap_or(""),
                    flags_arc.as_deref().unwrap_or(""),
                )?;
                self.write_reg(frame_idx, dst, re_val);
            }
            OpCode::GetPrivate { dst, obj, name_idx } => {
                let o = self.read_reg(frame_idx, obj);
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                let val = self.exec_get_private(o, name_arc.as_deref().unwrap_or(""))?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetPrivate { obj, name_idx, val } => {
                let o = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                self.exec_set_private(o, name_arc.as_deref().unwrap_or(""), v)?;
            }
            OpCode::InitPrivate { obj, name_idx, val } => {
                let o = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                self.exec_init_private(o, name_arc.as_deref().unwrap_or(""), v)?;
            }
            OpCode::HasPrivate { dst, obj, name_idx } => {
                let o = self.read_reg(frame_idx, obj);
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                let has = self.exec_has_private(o, name_arc.as_deref().unwrap_or(""));
                self.write_reg(frame_idx, dst, JsValue::from_bool(has));
            }
            OpCode::AttachAccessor {
                ctor,
                name_idx,
                func,
                is_static,
                is_setter,
            } => {
                self.exec_attach_accessor(
                    frame_idx, proto_id, ctor, name_idx, func, is_static, is_setter,
                )?;
            }
            OpCode::AttachAccessorKey {
                ctor,
                key,
                func,
                is_static,
                is_setter,
            } => {
                self.coerce_property_key_reg(frame_idx, key)?;
                self.exec_attach_accessor_key(frame_idx, ctor, key, func, is_static, is_setter)?;
            }
            OpCode::ObjectKeys { dst, obj } => {
                let o = self.read_reg(frame_idx, obj);
                let keys = if let Some(h) = o.as_handle()
                    && h.kind() == HeapKind::Proxy
                {
                    crate::builtins::proxy_enumerable_own_keys(self, h)?
                } else {
                    self.for_in_keys(o)?
                };
                let mut vals = Vec::with_capacity(keys.len());
                for k in keys {
                    vals.push(self.heap.alloc_string(k)?);
                }
                let h = self.heap.alloc_array(vals)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::AttachMethod {
                ctor,
                name_idx,
                func,
                is_static,
            } => self.exec_attach_method(frame_idx, proto_id, ctor, name_idx, func, is_static)?,
            OpCode::AttachMethodKey {
                ctor,
                key,
                func,
                is_static,
            } => {
                self.coerce_property_key_reg(frame_idx, key)?;
                self.exec_attach_method_key(frame_idx, ctor, key, func, is_static)?;
            }
            OpCode::InheritClass {
                sub_ctor,
                super_ctor,
            } => self.exec_inherit_class(frame_idx, sub_ctor, super_ctor)?,
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                self.exec_add_prim(frame_idx, dst, a, b)?;
            }
            OpCode::IncLocal { dst } => {
                self.exec_inc_local(frame_idx, dst)?;
            }
            OpCode::Sub { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(ba.wrapping_sub(bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let res = self.to_number(lnum) - self.to_number(rnum);
                        self.write_reg(frame_idx, dst, Self::number_to_value(res));
                    }
                }
            }
            OpCode::Mul { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(ba.wrapping_mul(bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let res = self.to_number(lnum) * self.to_number(rnum);
                        self.write_reg(frame_idx, dst, Self::number_to_value(res));
                    }
                }
            }
            OpCode::Div { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        if bb == 0 {
                            return Err(EcmaError::RangeError("Division by zero".into()));
                        }
                        let r = self.heap.alloc_bigint(ba.wrapping_div(bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let res = self.to_number(lnum) / self.to_number(rnum);
                        self.write_reg(frame_idx, dst, Self::number_to_value(res));
                    }
                }
            }
            OpCode::Mod { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        if bb == 0 {
                            return Err(EcmaError::RangeError("Division by zero".into()));
                        }
                        let r = self.heap.alloc_bigint(ba.wrapping_rem(bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let res = self.to_number(lnum) % self.to_number(rnum);
                        self.write_reg(frame_idx, dst, Self::number_to_value(res));
                    }
                }
            }
            OpCode::Pow { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        if bb < 0 {
                            return Err(EcmaError::RangeError("Exponent must be positive".into()));
                        }
                        let r = self.heap.alloc_bigint(ba.wrapping_pow(bb as u32))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let res = self.to_number(lnum).powf(self.to_number(rnum));
                        self.write_reg(frame_idx, dst, Self::number_to_value(res));
                    }
                }
            }
            OpCode::BitAnd { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(ba & bb)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let x = f64_to_i32(self.to_number(lnum));
                        let y = f64_to_i32(self.to_number(rnum));
                        self.write_reg(frame_idx, dst, JsValue::from_int(x & y));
                    }
                }
            }
            OpCode::BitOr { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(ba | bb)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let x = f64_to_i32(self.to_number(lnum));
                        let y = f64_to_i32(self.to_number(rnum));
                        self.write_reg(frame_idx, dst, JsValue::from_int(x | y));
                    }
                }
            }
            OpCode::BitXor { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(ba ^ bb)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let x = f64_to_i32(self.to_number(lnum));
                        let y = f64_to_i32(self.to_number(rnum));
                        self.write_reg(frame_idx, dst, JsValue::from_int(x ^ y));
                    }
                }
            }
            OpCode::Shl { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(bigint_shl(ba, bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let x = f64_to_i32(self.to_number(lnum));
                        let y = f64_to_i32(self.to_number(rnum)) as u32 & 31;
                        self.write_reg(frame_idx, dst, JsValue::from_int(x.wrapping_shl(y)));
                    }
                }
            }
            OpCode::Shr { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_bigint(bigint_shr(ba, bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types".into(),
                        ));
                    }
                    (None, None) => {
                        let x = f64_to_i32(self.to_number(lnum));
                        let y = f64_to_i32(self.to_number(rnum)) as u32 & 31;
                        self.write_reg(frame_idx, dst, JsValue::from_int(x.wrapping_shr(y)));
                    }
                }
            }
            OpCode::UShr { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                if self.heap.as_bigint(lnum).is_some() || self.heap.as_bigint(rnum).is_some() {
                    return Err(EcmaError::TypeError(
                        "BigInts have no unsigned right shift".into(),
                    ));
                }
                let x = f64_to_i32(self.to_number(lnum)) as u32;
                let y = f64_to_i32(self.to_number(rnum)) as u32 & 31;
                self.write_reg(
                    frame_idx,
                    dst,
                    JsValue::from_f64(f64::from(x.wrapping_shr(y))),
                );
            }
            OpCode::EqEq { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let eq = self.abstract_eq_checked(va, vb)?;
                self.write_reg(frame_idx, dst, JsValue::from_bool(eq));
            }
            OpCode::BangEq { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let eq = self.abstract_eq_checked(va, vb)?;
                self.write_reg(frame_idx, dst, JsValue::from_bool(!eq));
            }
            OpCode::StrictEq { dst, a, b } => {
                let eq = self.strict_eq(self.read_reg(frame_idx, a), self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(eq));
            }
            OpCode::StrictNe { dst, a, b } => {
                let eq = self.strict_eq(self.read_reg(frame_idx, a), self.read_reg(frame_idx, b));
                self.write_reg(frame_idx, dst, JsValue::from_bool(!eq));
            }
            OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let lt = self
                    .cmp_relational(va, vb, true)?
                    .is_some_and(std::cmp::Ordering::is_lt);
                self.write_reg(frame_idx, dst, JsValue::from_bool(lt));
            }
            OpCode::LtEq { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let res = self
                    .cmp_relational(vb, va, false)?
                    .is_some_and(|ord| !ord.is_lt());
                self.write_reg(frame_idx, dst, JsValue::from_bool(res));
            }
            OpCode::Gt { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let res = self
                    .cmp_relational(vb, va, false)?
                    .is_some_and(std::cmp::Ordering::is_lt);
                self.write_reg(frame_idx, dst, JsValue::from_bool(res));
            }
            OpCode::GtEq { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let res = self
                    .cmp_relational(va, vb, true)?
                    .is_some_and(|ord| !ord.is_lt());
                self.write_reg(frame_idx, dst, JsValue::from_bool(res));
            }
            OpCode::In { dst, a, b } => {
                let key = self.read_reg(frame_idx, a);
                let obj = self.read_reg(frame_idx, b);
                let has = if let Some(h) = obj.as_handle()
                    && h.kind() == HeapKind::Proxy
                {
                    crate::builtins::proxy_has(self, h, key)?
                } else {
                    self.exec_in(frame_idx, dst, a, b)?
                };
                self.write_reg(frame_idx, dst, JsValue::from_bool(has));
            }
            OpCode::Instanceof { dst, a, b } => {
                let inst = self.read_reg(frame_idx, a);
                let ctor = self.read_reg(frame_idx, b);
                let found = self.exec_instanceof(inst, ctor)?;
                self.write_reg(frame_idx, dst, JsValue::from_bool(found));
            }
            OpCode::Neg { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let num = self.to_numeric_checked(val)?;
                if let Some(bi) = self.heap.as_bigint(num) {
                    let r = self.heap.alloc_bigint(bi.wrapping_neg())?;
                    self.write_reg(frame_idx, dst, r);
                } else {
                    let v = -self.to_number(num);
                    self.write_reg(frame_idx, dst, Self::number_to_value(v));
                }
            }
            OpCode::Pos { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let v = self.to_number_checked(val)?;
                self.write_reg(frame_idx, dst, Self::number_to_value(v));
            }
            OpCode::Not { dst, src } => {
                let v = self.read_reg(frame_idx, src);
                let b = !self.is_truthy(v) || self.is_html_dda_value(v);
                self.write_reg(frame_idx, dst, JsValue::from_bool(b));
            }
            OpCode::BitNot { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let num = self.to_numeric_checked(val)?;
                if let Some(bi) = self.heap.as_bigint(num) {
                    let r = self.heap.alloc_bigint(!bi)?;
                    self.write_reg(frame_idx, dst, r);
                } else {
                    let v = !f64_to_i32(self.to_number(num));
                    self.write_reg(frame_idx, dst, JsValue::from_int(v));
                }
            }
            OpCode::Typeof { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let ty = self.typeof_value(val)?;
                self.write_reg(frame_idx, dst, ty);
            }
            OpCode::ToString { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let out = if let Some(h) = val.as_handle() {
                    match h.kind() {
                        HeapKind::String => val,
                        HeapKind::Symbol => {
                            return Err(EcmaError::TypeError(
                                "Cannot convert a Symbol value to a string".into(),
                            ));
                        }
                        HeapKind::BigInt => {
                            let s = self.format_value(val);
                            self.heap.alloc_string(s)?
                        }
                        _ => {
                            let prim = self.to_primitive_hint(val, "string")?;
                            if let Some(ph) = prim.as_handle() {
                                match ph.kind() {
                                    HeapKind::String => prim,
                                    HeapKind::Symbol => {
                                        return Err(EcmaError::TypeError(
                                            "Cannot convert a Symbol value to a string".into(),
                                        ));
                                    }
                                    _ => {
                                        let s = self.format_value(prim);
                                        self.heap.alloc_string(s)?
                                    }
                                }
                            } else {
                                let s = self.format_value(prim);
                                self.heap.alloc_string(s)?
                            }
                        }
                    }
                } else {
                    let s = self.format_value(val);
                    self.heap.alloc_string(s)?
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::Jump { target } => {
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.ip = target as usize;
                }
            }
            OpCode::LoopBack { target } => {
                self.consume_fuel()?;
                #[cfg(feature = "jit")]
                self.add_proto_backedge_work(proto_id, 1);
                #[cfg(feature = "jit")]
                self.poll_bg_compilations();
                let is_hot = self.maybe_promote_tier1(proto_id);
                #[cfg(feature = "jit")]
                if is_hot {
                    match self.try_exec_osr(frame_idx, proto_id, target) {
                        crate::vm::exec_helpers::OsrOutcome::Return(val) => {
                            return Ok(Some(FrameExit::Return(val)));
                        }
                        crate::vm::exec_helpers::OsrOutcome::Error(err) => {
                            return Err(err);
                        }
                        crate::vm::exec_helpers::OsrOutcome::Deopt => {
                            return Ok(None);
                        }
                        crate::vm::exec_helpers::OsrOutcome::Skip => {}
                    }
                }
                #[cfg(not(feature = "jit"))]
                let _ = is_hot;
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfFalse { cond, target } => {
                let v = self.read_reg(frame_idx, cond);
                if (!self.is_truthy(v) || self.is_html_dda_value(v))
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfTrue { cond, target } => {
                let v = self.read_reg(frame_idx, cond);
                if self.is_truthy(v)
                    && !self.is_html_dda_value(v)
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfNullish { val, target } => {
                if self.read_reg(frame_idx, val).is_nullish()
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::JumpIfUndef { val, target } => {
                if self.read_reg(frame_idx, val).is_undefined()
                    && let Some(f) = self.frames.get_mut(frame_idx)
                {
                    f.ip = target as usize;
                }
            }
            OpCode::Call { .. }
            | OpCode::DirectCall { .. }
            | OpCode::CallMethod { .. }
            | OpCode::SuperCall { .. }
            | OpCode::New { .. }
            | OpCode::CallSpread { .. }
            | OpCode::DirectCallSpread { .. }
            | OpCode::CallMethodSpread { .. }
            | OpCode::SuperCallSpread { .. }
            | OpCode::NewSpread { .. } => {
                self.exec_call_op(frame_idx, op)?;
            }
            OpCode::Return { src } => {
                return Ok(Some(FrameExit::Return(self.read_reg(frame_idx, src))));
            }
            OpCode::Throw { src } => {
                let val = self.read_reg(frame_idx, src);
                self.pending_exception = Some(val);
                let msg = crate::builtins::format_error_object(self, val)
                    .unwrap_or_else(|| self.format_value(val));
                return Err(EcmaError::Thrown(msg));
            }
            OpCode::ThrowTypeError { msg_idx } => {
                let msg = self
                    .read_const_str_arc(proto_id, msg_idx)
                    .as_deref()
                    .unwrap_or("")
                    .to_owned();
                return Err(EcmaError::TypeError(msg));
            }
            OpCode::PrepareIndexKey { obj, key } => {
                let obj_val = self.read_reg(frame_idx, obj);
                if obj_val.is_null() || obj_val.is_undefined() {
                    return Err(EcmaError::TypeError(
                        "Cannot read properties of null or undefined".into(),
                    ));
                }
                self.coerce_property_key_reg(frame_idx, key)?;
            }
            OpCode::PushTry {
                catch_target,
                catch_reg,
                finally_target,
            } => {
                if let Some(f) = self.frames.extras_or_alloc(frame_idx) {
                    let with_depth = f.with_stack.len();
                    f.try_stack.push(TryHandler {
                        catch_target,
                        catch_reg,
                        finally_target,
                        with_depth,
                    });
                }
            }
            OpCode::PopTry => {
                if let Some(f) = self.frames.extras_mut(frame_idx) {
                    f.try_stack.pop();
                }
            }
            OpCode::PushWith { obj } => {
                self.exec_push_with(frame_idx, obj)?;
            }
            OpCode::PopWith => {
                if let Some(f) = self.frames.extras_mut(frame_idx) {
                    f.with_stack.pop();
                }
            }
            OpCode::HasWithProp {
                dst,
                name_idx,
                out_obj,
            } => {
                self.exec_has_with_prop(frame_idx, proto_id, dst, name_idx, out_obj)?;
            }
            OpCode::EndFinally { finally_target } => {
                let pending = self.frames.extras_mut(frame_idx).and_then(|f| {
                    if f.pending_throws
                        .last()
                        .is_some_and(|(t, _, _)| *t == finally_target)
                    {
                        f.pending_throws.pop().map(|(_, err, exc)| (err, exc))
                    } else {
                        None
                    }
                });
                if let Some((err, exc)) = pending {
                    self.pending_exception = exc;
                    return Err(err);
                }
            }
            OpCode::Await { dst, src } => {
                if let Some(exit) = self.exec_await_op(frame_idx, dst, src)? {
                    return Ok(Some(exit));
                }
            }
            OpCode::Yield { dst, src } => {
                let value = self.read_reg(frame_idx, src);
                return Ok(Some(FrameExit::SuspendedYield { value, dst }));
            }
            OpCode::GetIterator { dst, src, is_async } => {
                self.exec_get_iterator(frame_idx, dst, src, is_async)?;
            }
            OpCode::IteratorNext { dst, iter, val } => {
                self.exec_iterator_next(frame_idx, dst, iter, val)?;
            }
            OpCode::ImportMeta { dst } => {
                self.exec_import_meta(frame_idx, dst)?;
            }
            OpCode::DynamicImport {
                dst,
                src,
                options,
                phase,
            } => {
                let spec_val = self.read_reg(frame_idx, src);
                let opts_val = if options == u16::MAX {
                    JsValue::undefined()
                } else {
                    self.read_reg(frame_idx, options)
                };
                let promise = self.heap.alloc_promise()?;
                let outcome: EcmaResult<Handle> = (|| {
                    let spec = self.to_js_string(spec_val)?;
                    let mut import_type: Option<String> = None;
                    if !opts_val.is_undefined() {
                        if !opts_val.as_handle().is_some_and(|h| {
                            !matches!(
                                h.kind(),
                                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                            )
                        }) {
                            return Err(EcmaError::TypeError(
                                "import() options argument must be an object".into(),
                            ));
                        }
                        let with_val = self.get_property(opts_val, "with")?;
                        if !with_val.is_undefined() {
                            if !with_val.as_handle().is_some_and(|h| {
                                !matches!(
                                    h.kind(),
                                    HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                                )
                            }) {
                                return Err(EcmaError::TypeError(
                                    "import() options.with must be an object".into(),
                                ));
                            }
                            let keys = if let Some(h) = with_val.as_handle()
                                && h.kind() == HeapKind::Proxy
                            {
                                crate::builtins::proxy_enumerable_own_keys(self, h)?
                            } else {
                                self.own_keys(with_val)
                            };
                            for key in keys {
                                if Self::is_symbol_key(&key) {
                                    continue;
                                }
                                let val = self.get_property(with_val, &key)?;
                                let Some(vh) = val.as_handle() else {
                                    return Err(EcmaError::TypeError(
                                        "import attribute value must be a string".into(),
                                    ));
                                };
                                if vh.kind() != HeapKind::String {
                                    return Err(EcmaError::TypeError(
                                        "import attribute value must be a string".into(),
                                    ));
                                }
                                if key == "type"
                                    && let Some(s) = self.heap.get_string(vh)
                                {
                                    import_type = Some(s.into_owned());
                                }
                            }
                        }
                    }
                    let referrer = self.current_module_url.clone().unwrap_or_default();
                    if phase == 1 {
                        self.eval_module_specifier(&spec, &referrer, import_type.as_deref())?;
                        Err(EcmaError::SyntaxError(
                            "Source phase import is not available for Source Text Modules".into(),
                        ))
                    } else {
                        self.eval_module_specifier(&spec, &referrer, import_type.as_deref())
                    }
                })();
                match outcome {
                    Ok(ns_handle) => {
                        self.fulfill_promise(promise, JsValue::from_handle(ns_handle));
                    }
                    Err(err) => {
                        let reason = self.error_to_js_value(&err)?;
                        self.reject_promise(promise, reason);
                    }
                }
                self.write_reg(frame_idx, dst, JsValue::from_handle(promise));
            }
            OpCode::DefineObjectProto { obj, proto } => {
                self.exec_define_object_proto(frame_idx, obj, proto);
            }
            OpCode::DefineObjectAccessor {
                obj,
                key,
                func,
                is_setter,
            } => {
                self.coerce_property_key_reg(frame_idx, key)?;
                self.exec_define_object_accessor(frame_idx, obj, key, func, is_setter)?;
            }
            OpCode::DeleteProp { dst, obj, key } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let ok = self.delete_property(o, k)?;
                if !ok
                    && self
                        .protos
                        .get(proto_id as usize)
                        .is_some_and(|p| p.is_strict)
                {
                    return Err(EcmaError::TypeError("Cannot delete property".into()));
                }
                self.write_reg(frame_idx, dst, JsValue::from_bool(ok));
            }
        }
        Ok(None)
    }

    /// Coerces register `key` via ECMA-262 `ToPropertyKey` when it holds an object.
    fn coerce_property_key_reg(&mut self, frame_idx: usize, key: u16) -> EcmaResult<()> {
        let key_val = self.read_reg(frame_idx, key);
        if let Some(h) = key_val.as_handle()
            && !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        {
            let prim = self.to_primitive_hint(key_val, "string")?;
            let coerced = if prim
                .as_handle()
                .is_some_and(|ph| ph.kind() == HeapKind::Symbol)
            {
                prim
            } else {
                let s = self.to_js_string(prim)?;
                self.heap.alloc_string(s)?
            };
            self.write_reg(frame_idx, key, coerced);
        }
        Ok(())
    }
    /// Converts `val` to a primitive value using ES2024 `ToPrimitive(val, hint)`.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_primitive_hint(&mut self, val: JsValue, hint: &str) -> EcmaResult<JsValue> {
        if is_primitive_value(val) {
            return Ok(val);
        }
        self.with_temp_roots(&[val], |vm| {
            if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
                && let Ok(to_prim_sym) = vm.get_property(sym_ctor, "toPrimitive")
                && !to_prim_sym.is_undefined()
            {
                let key = vm.to_property_key(to_prim_sym).into_owned();
                let exotic = vm.get_property(val, &key)?;
                if !exotic.is_nullish() {
                    if !Vm::is_callable_value(exotic) {
                        return Err(EcmaError::TypeError(
                            "Symbol.toPrimitive is not a function".into(),
                        ));
                    }
                    let res = vm.with_temp_roots(&[exotic], |vm| {
                        let hint_val = vm.heap.alloc_string(hint)?;
                        vm.call_value(exotic, val, &[hint_val])
                    })?;
                    if is_primitive_value(res) {
                        return Ok(res);
                    }
                    return Err(EcmaError::TypeError(
                        "Cannot convert object to primitive value".into(),
                    ));
                }
            }
            let method_names: [&str; 2] = if hint == "string" {
                ["toString", "valueOf"]
            } else {
                ["valueOf", "toString"]
            };
            for method_name in method_names {
                let method = vm.get_property(val, method_name)?;
                if Vm::is_callable_value(method) {
                    if method_name == "toString"
                        && val
                            .as_handle()
                            .is_some_and(|h| h.kind() == HeapKind::RegExp)
                        && vm.is_default_object_to_string(method)
                    {
                        let s = vm.format_value(val);
                        return vm.heap.alloc_string(s);
                    }
                    let res =
                        vm.with_temp_roots(&[method], |vm| vm.call_value(method, val, &[]))?;
                    if is_primitive_value(res) {
                        return Ok(res);
                    }
                }
            }
            Err(EcmaError::TypeError(
                "Cannot convert object to primitive value".into(),
            ))
        })
    }

    /// Returns `true` if `method` is the unmodified `Object.prototype.toString` data property.
    fn is_default_object_to_string(&self, method: JsValue) -> bool {
        let Some(mh) = method.as_handle() else {
            return false;
        };
        if mh.kind() != HeapKind::NativeFn {
            return false;
        }
        let Some(op) = self.object_proto else {
            return false;
        };
        let Some(HeapObject::Object(o)) = self.heap.get(op) else {
            return false;
        };
        let Some(slot) = self.shapes.lookup(o.shape, "toString") else {
            return false;
        };
        if let Some(desc) = o.descriptors.as_ref().and_then(|d| d.get(&slot))
            && matches!(desc.kind, crate::property::PropertyKind::Accessor { .. })
        {
            return false;
        }
        self.heap.get_object_slot(op, slot) == Some(method)
    }

    /// Converts `val` to a numeric primitive (Number or BigInt) via ES2024 `ToNumeric`.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_numeric_checked(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        let prim = self.to_primitive_hint(val, "number")?;
        if self.heap.as_bigint(prim).is_some() {
            return Ok(prim);
        }
        if prim
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a number".into(),
            ));
        }
        Ok(Self::number_to_value(self.to_number(prim)))
    }

    /// Converts `val` to an `f64` via ES2024 `ToNumber`, rejecting `Symbol` and `BigInt`.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_number_checked(&mut self, val: JsValue) -> EcmaResult<f64> {
        let prim = self.to_primitive_hint(val, "number")?;
        if let Some(h) = prim.as_handle() {
            if h.kind() == HeapKind::Symbol {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a number".into(),
                ));
            }
            if h.kind() == HeapKind::BigInt {
                return Err(EcmaError::TypeError(
                    "Cannot convert a BigInt value to a number".into(),
                ));
            }
        }
        if let Some(s) = self.heap.as_str(prim) {
            return Ok(parse_js_number_str(&s));
        }
        Ok(self.to_number(prim))
    }

    /// Reads register pair `(a, b)` and converts both to numeric primitives (`Number`/`BigInt`).
    fn read_numeric_pair(
        &mut self,
        frame_idx: usize,
        a: u16,
        b: u16,
    ) -> EcmaResult<(JsValue, JsValue)> {
        let va = self.read_reg(frame_idx, a);
        let vb = self.read_reg(frame_idx, b);
        let lnum = if va.is_number() {
            va
        } else {
            self.with_temp_roots(&[vb], |vm| vm.to_numeric_checked(va))?
        };
        let rnum = if vb.is_number() {
            vb
        } else {
            self.with_temp_roots(&[lnum], |vm| vm.to_numeric_checked(vb))?
        };
        Ok((lnum, rnum))
    }

    /// Executes `OpCode::Add` / `OpCode::AddInt` with ES2024 `ToPrimitive(x, "default")`.
    fn exec_add_prim(&mut self, frame_idx: usize, dst: u16, a: u16, b: u16) -> EcmaResult<()> {
        let va = self.read_reg(frame_idx, a);
        let vb = self.read_reg(frame_idx, b);
        let lprim = if is_primitive_value(va) {
            va
        } else {
            self.with_temp_roots(&[vb], |vm| vm.to_primitive_hint(va, "default"))?
        };
        let rprim = if is_primitive_value(vb) {
            vb
        } else {
            self.with_temp_roots(&[lprim], |vm| vm.to_primitive_hint(vb, "default"))?
        };
        let res = if let (Some(ia), Some(ib)) = (lprim.as_int(), rprim.as_int()) {
            match ia.checked_add(ib) {
                Some(sum) => JsValue::from_int(sum),
                None => JsValue::from_f64(f64::from(ia) + f64::from(ib)),
            }
        } else if lprim.is_string() || rprim.is_string() {
            if lprim
                .as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
                || rprim
                    .as_handle()
                    .is_some_and(|h| h.kind() == HeapKind::Symbol)
            {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a string".into(),
                ));
            }
            if let (Some(ha), Some(hb)) = (lprim.as_handle(), rprim.as_handle())
                && ha.kind() == HeapKind::String
                && hb.kind() == HeapKind::String
            {
                let h = self.heap.alloc_cons_string(ha, hb)?;
                JsValue::from_handle(h)
            } else if let (Some(ha), Some(bi)) = (lprim.as_handle(), rprim.as_int())
                && ha.kind() == HeapKind::String
            {
                use std::fmt::Write;
                let sa = self.heap.flatten_string_info(ha).map_or("", |(s, _)| s);
                let mut out = String::with_capacity(sa.len() + 12);
                out.push_str(sa);
                let _ = write!(&mut out, "{bi}");
                self.heap.alloc_string(out)?
            } else if let (Some(ai), Some(hb)) = (lprim.as_int(), rprim.as_handle())
                && hb.kind() == HeapKind::String
            {
                use std::fmt::Write;
                let sb = self.heap.flatten_string_info(hb).map_or("", |(s, _)| s);
                let mut out = String::with_capacity(sb.len() + 12);
                let _ = write!(&mut out, "{ai}");
                out.push_str(sb);
                self.heap.alloc_string(out)?
            } else {
                let sa = self.to_js_string(lprim)?;
                let sb = self.to_js_string(rprim)?;
                let mut out = String::with_capacity(sa.len() + sb.len());
                out.push_str(&sa);
                out.push_str(&sb);
                self.heap.alloc_string(out)?
            }
        } else {
            let lnum = self.with_temp_roots(&[rprim], |vm| vm.to_numeric_checked(lprim))?;
            let rnum = self.with_temp_roots(&[lnum], |vm| vm.to_numeric_checked(rprim))?;
            match (self.heap.as_bigint(lnum), self.heap.as_bigint(rnum)) {
                (Some(ba), Some(bb)) => self.heap.alloc_bigint(ba.wrapping_add(bb))?,
                (Some(_), None) | (None, Some(_)) => {
                    return Err(EcmaError::TypeError(
                        "Cannot mix BigInt and other types".into(),
                    ));
                }
                (None, None) => Self::number_to_value(self.to_number(lnum) + self.to_number(rnum)),
            }
        };
        self.write_reg(frame_idx, dst, res);
        Ok(())
    }

    /// Implements ES2024 `IsLessThan` ordering, returning `None` when the comparison is undefined (`NaN`).
    fn cmp_relational(
        &mut self,
        a: JsValue,
        b: JsValue,
        left_first: bool,
    ) -> EcmaResult<Option<std::cmp::Ordering>> {
        let (lprim, rprim) = if left_first {
            let lp = if is_primitive_value(a) {
                a
            } else {
                self.with_temp_roots(&[b], |vm| vm.to_primitive_hint(a, "number"))?
            };
            let rp = if is_primitive_value(b) {
                b
            } else {
                self.with_temp_roots(&[lp], |vm| vm.to_primitive_hint(b, "number"))?
            };
            (lp, rp)
        } else {
            let rp = if is_primitive_value(b) {
                b
            } else {
                self.with_temp_roots(&[a], |vm| vm.to_primitive_hint(b, "number"))?
            };
            let lp = if is_primitive_value(a) {
                a
            } else {
                self.with_temp_roots(&[rp], |vm| vm.to_primitive_hint(a, "number"))?
            };
            (lp, rp)
        };
        if let (Some(ia), Some(ib)) = (lprim.as_int(), rprim.as_int()) {
            return Ok(Some(ia.cmp(&ib)));
        }
        if let (Some(sa), Some(sb)) = (self.heap.as_str(lprim), self.heap.as_str(rprim)) {
            return Ok(Some(sa.encode_utf16().cmp(sb.encode_utf16())));
        }
        if let (Some(ba), Some(sb)) = (self.heap.as_bigint(lprim), self.heap.as_str(rprim)) {
            return Ok(string_to_bigint(&sb).map(|bb| ba.cmp(&bb)));
        }
        if let (Some(sa), Some(bb)) = (self.heap.as_str(lprim), self.heap.as_bigint(rprim)) {
            return Ok(string_to_bigint(&sa).map(|ba| ba.cmp(&bb)));
        }
        let nx = self.with_temp_roots(&[rprim], |vm| vm.to_numeric_checked(lprim))?;
        let ny = self.with_temp_roots(&[nx], |vm| vm.to_numeric_checked(rprim))?;
        match (self.heap.as_bigint(nx), self.heap.as_bigint(ny)) {
            (Some(ba), Some(bb)) => Ok(Some(ba.cmp(&bb))),
            (Some(ba), None) => Ok(cmp_bigint_f64(ba, self.to_number(ny))),
            (None, Some(bb)) => Ok(cmp_bigint_f64(bb, self.to_number(nx)).map(|o| o.reverse())),
            (None, None) => Ok(self.to_number(nx).partial_cmp(&self.to_number(ny))),
        }
    }

    /// Executes `OpCode::IncLocal` with ES2024 `ToNumeric` semantics.
    fn exec_inc_local(&mut self, frame_idx: usize, dst: u16) -> EcmaResult<()> {
        let v = self.read_reg(frame_idx, dst);
        let res = if let Some(i) = v.as_int() {
            match i.checked_add(1) {
                Some(n) => JsValue::from_int(n),
                None => JsValue::from_f64(f64::from(i) + 1.0),
            }
        } else {
            let num = self.to_numeric_checked(v)?;
            if let Some(bi) = self.heap.as_bigint(num) {
                self.heap.alloc_bigint(bi.wrapping_add(1))?
            } else {
                Self::number_to_value(self.to_number(num) + 1.0)
            }
        };
        self.write_reg(frame_idx, dst, res);
        Ok(())
    }

    /// Implements ES2024 `IsLooselyEqual` with `ToPrimitive(obj, "default")` coercion.
    fn abstract_eq_checked(&mut self, mut a: JsValue, mut b: JsValue) -> EcmaResult<bool> {
        loop {
            let a_prim = is_primitive_value(a);
            let b_prim = is_primitive_value(b);
            if a_prim && b_prim {
                return Ok(self.abstract_eq(a, b));
            }
            if !a_prim && !b_prim {
                return Ok(a.strict_eq_non_string(b));
            }
            if a.is_nullish() || b.is_nullish() {
                return Ok(self.is_html_dda_value(a) || self.is_html_dda_value(b));
            }
            if !a_prim {
                a = self.with_temp_roots(&[b], |vm| vm.to_primitive_hint(a, "default"))?;
            } else {
                b = self.with_temp_roots(&[a], |vm| vm.to_primitive_hint(b, "default"))?;
            }
        }
    }
}

/// Compares a `BigInt` (`i128`) against an `f64` by exact mathematical value.
/// Returns `None` if `n` is `NaN`.
fn cmp_bigint_f64(bi: i128, n: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if n.is_nan() {
        return None;
    }
    if n == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if n == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    if n == 0.0 {
        return Some(bi.cmp(&0));
    }
    if bi >= 0 && n < 0.0 {
        return Some(Ordering::Greater);
    }
    if bi <= 0 && n > 0.0 {
        return Some(Ordering::Less);
    }
    let trunc = n.trunc();
    // 2^127 is exactly representable in f64; i128 covers [-2^127, 2^127).
    let max_excl = 170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64;
    if trunc >= max_excl {
        return Some(Ordering::Less);
    }
    if trunc < -max_excl {
        return Some(Ordering::Greater);
    }
    let ti = trunc as i128;
    match bi.cmp(&ti) {
        Ordering::Equal => {
            if n > trunc {
                Some(Ordering::Less)
            } else if n < trunc {
                Some(Ordering::Greater)
            } else {
                Some(Ordering::Equal)
            }
        }
        ord => Some(ord),
    }
}

/// Parses a base-`radix` (2, 8, or 16) unsigned digit sequence into an `f64`.
fn parse_radix_f64(digits: &str, radix: u32) -> f64 {
    if digits.is_empty() {
        return f64::NAN;
    }
    let mut acc = 0.0_f64;
    let base = f64::from(radix);
    for b in digits.bytes() {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u32,
            b'a'..=b'f' => (b - b'a' + 10) as u32,
            b'A'..=b'F' => (b - b'A' + 10) as u32,
            _ => return f64::NAN,
        };
        if d >= radix {
            return f64::NAN;
        }
        acc = acc * base + f64::from(d);
    }
    acc
}

/// Parses an ECMAScript `StringToNumber` string, supporting `0x`/`0b`/`0o` and JS whitespace.
fn parse_js_number_str(s: &str) -> f64 {
    let trimmed = s.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '\u{00A0}' | '\u{FEFF}' | '\u{2028}' | '\u{2029}')
    });
    if trimmed.is_empty() {
        return 0.0;
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        return parse_radix_f64(hex, 16);
    }
    if let Some(bin) = trimmed
        .strip_prefix("0b")
        .or_else(|| trimmed.strip_prefix("0B"))
    {
        return parse_radix_f64(bin, 2);
    }
    if let Some(oct) = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
    {
        return parse_radix_f64(oct, 8);
    }
    trimmed.parse::<f64>().unwrap_or(f64::NAN)
}

/// Parses an ECMAScript `StringToBigInt` string into an `i128`, returning `None` if invalid.
fn string_to_bigint(s: &str) -> Option<i128> {
    let trimmed = s.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '\u{00A0}' | '\u{FEFF}' | '\u{2028}' | '\u{2029}')
    });
    if trimmed.is_empty() {
        return Some(0);
    }
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        return i128::from_str_radix(hex, 16).ok();
    }
    if let Some(bin) = trimmed
        .strip_prefix("0b")
        .or_else(|| trimmed.strip_prefix("0B"))
    {
        if bin.is_empty() || !bin.bytes().all(|b| matches!(b, b'0' | b'1')) {
            return None;
        }
        return i128::from_str_radix(bin, 2).ok();
    }
    if let Some(oct) = trimmed
        .strip_prefix("0o")
        .or_else(|| trimmed.strip_prefix("0O"))
    {
        if oct.is_empty() || !oct.bytes().all(|b| matches!(b, b'0'..=b'7')) {
            return None;
        }
        return i128::from_str_radix(oct, 8).ok();
    }
    let digits = trimmed
        .strip_prefix('+')
        .or_else(|| trimmed.strip_prefix('-'))
        .unwrap_or(trimmed);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<i128>().ok()
}

/// Returns `true` if `val` is an ECMAScript primitive (not an Object).
#[inline]
fn is_primitive_value(val: JsValue) -> bool {
    match val.as_handle() {
        None => true,
        Some(h) => matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        ),
    }
}

/// Converts an `f64` to `i32` using exact ECMAScript `ToInt32` wraparound semantics.
#[inline]
pub(crate) fn f64_to_i32(x: f64) -> i32 {
    if !x.is_finite() || x == 0.0 {
        0
    } else {
        (x.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
    }
}

/// Computes `ba << bb` for 128-bit `BigInt` values without mod-128 wrapping.
#[inline]
fn bigint_shl(ba: i128, bb: i128) -> i128 {
    if bb < 0 {
        let Some(pos) = bb.checked_neg() else {
            return if ba < 0 { -1 } else { 0 };
        };
        return bigint_shr(ba, pos);
    }
    if bb >= 128 {
        return 0;
    }
    ba.wrapping_shl(bb as u32)
}

/// Computes arithmetic `ba >> bb` for 128-bit `BigInt` values without mod-128 wrapping.
#[inline]
fn bigint_shr(ba: i128, bb: i128) -> i128 {
    if bb < 0 {
        let Some(pos) = bb.checked_neg() else {
            return 0;
        };
        return bigint_shl(ba, pos);
    }
    if bb >= 128 {
        return if ba < 0 { -1 } else { 0 };
    }
    ba.wrapping_shr(bb as u32)
}
