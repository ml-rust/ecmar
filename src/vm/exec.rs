//! Bytecode dispatch loop, call execution, exception unwinding, and Tier-1 promotion.

use crate::bytecode::{Constant, OpCode};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{GeneratorState, HeapObject};
#[cfg(not(feature = "jit"))]
use crate::tier1::optimize_proto;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::state::{
    FRAME_ASYNC, FRAME_DERIVED_CTOR, FRAME_GENERATOR, Frame, FrameExit, NativeCallable,
    PendingErrorFrames, TryHandler, Vm,
};

/// Hoisted per-frame dispatch state for `run_frame_loop_inner`.
struct FrameCursor {
    proto_id: u32,
    code: std::sync::Arc<Vec<OpCode>>,
    constants: std::sync::Arc<Vec<Constant>>,
    is_strict: bool,
    ip: usize,
    reg_base: usize,
    reg_end: usize,
}

/// Register layout of a callee, read once per call.
#[derive(Debug, Clone, Copy)]
struct CallLayout {
    reg_count: usize,
    param_count: usize,
    has_rest: bool,
    has_unescaped_args: bool,
    arguments_reg: Option<u16>,
    is_strict: bool,
}

/// Outcome of starting a bytecode function call.
enum JsCallStart {
    /// The callee ran to completion in native JIT code.
    #[cfg(feature = "jit")]
    Done(JsValue),
    /// The callee frame is pushed at this index with its arguments in place.
    Pushed(usize),
}

/// Maximum argument count copied through a stack buffer instead of the argument pool.
const INLINE_ARGS_CAP: usize = 16;

/// Outcome of trying a call inside the current dispatch loop.
enum FlatCall {
    /// The callee frame is pushed at this index. The loop continues in it.
    Pushed(usize),
    /// The callee finished in native JIT code. Its result is in the destination register.
    #[cfg(feature = "jit")]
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
    pub(crate) fn run_script(&mut self, entry_id: u32, alloc_eval_id: bool) -> EcmaResult<JsValue> {
        self.run_script_with_context(entry_id, None, alloc_eval_id)
    }

    /// Executes a compiled top-level script or module prototype with an optional
    /// initial closure context (used by ES modules for per-instance bindings and
    /// `import.meta.url`).
    pub(crate) fn run_script_with_context(
        &mut self,
        entry_id: u32,
        initial_context: Option<Handle>,
        alloc_eval_id: bool,
    ) -> EcmaResult<JsValue> {
        self.pending_exception = None;
        let (reg_count, is_async, is_module) = self
            .protos
            .get(entry_id as usize)
            .map(|p| {
                let is_module = (p.call_flags & crate::bytecode::CALL_FLAG_MODULE) != 0;
                (p.reg_count, p.is_async, is_module)
            })
            .unwrap_or((1, false, false));
        let global_this = if !self.cur_realm.global_this.is_undefined() {
            self.cur_realm.global_this
        } else {
            let h = self.heap.alloc_object(self.cur_realm.object_proto)?;
            self.heap.mark_global_object(h);
            let v = JsValue::from_handle(h);
            self.cur_realm.global_this = v;
            self.cur_realm.globals.insert("globalThis".to_owned(), v);
            self.bump_global_epoch();
            v
        };
        let this_val = if is_module {
            JsValue::undefined()
        } else {
            global_this
        };
        let mut frame = Frame::new(entry_id, 0, reg_count as usize, this_val);
        frame.set_context(initial_context);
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
        if alloc_eval_id {
            let eval_id = self.next_script_eval_id;
            self.next_script_eval_id = self.next_script_eval_id.wrapping_add(1).max(1);
            if let Some(e) = self.frames.extras_or_alloc(frame_idx) {
                e.eval_id = eval_id;
            }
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
                if matches!(
                    err,
                    EcmaError::FuelExhausted | EcmaError::OutOfMemory | EcmaError::Timeout
                ) {
                    return Err(err);
                }
                let reason = if let Some(exc) = self.pending_exception.take() {
                    exc
                } else {
                    self.error_to_js_value(&err)?
                };
                self.reject_promise(p, reason);
                self.pending_exception = Some(reason);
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
        if self.native_stack_limit == 0 {
            return self.call_value_with_new_target_guarded(callee, this_val, args, new_target);
        }
        self.call_value_with_new_target_inner(callee, this_val, args, new_target)
    }

    #[cold]
    #[inline(never)]
    fn call_value_with_new_target_guarded(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let prev_stack_limit = self.enter_native_stack_guard();
        let res = self.call_value_with_new_target_inner(callee, this_val, args, new_target);
        self.restore_native_stack_guard(prev_stack_limit);
        res
    }

    #[cold]
    #[inline(never)]
    fn stack_limit_error(&self) -> EcmaError {
        EcmaError::RangeError("Maximum call stack size exceeded".into())
    }

    #[cold]
    #[inline(never)]
    fn not_a_function_error(&self, callee: JsValue) -> EcmaError {
        EcmaError::TypeError(self.format_not_a_function(callee))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn call_builtin_with_realm(
        &mut self,
        f: crate::vm::BuiltinFn,
        callee_handle: Handle,
        callee_realm: crate::vm::RealmId,
        direct_eval: bool,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        if direct_eval {
            self.direct_eval_call = true;
        }
        let prev_realm = if direct_eval {
            None
        } else {
            self.enter_native_realm(callee_realm)
        };
        let prev_nt = std::mem::replace(
            &mut self.active_new_target,
            (!new_target.is_undefined()).then_some(new_target),
        );
        let root_mark = self.save_roots();
        if !direct_eval {
            self.native_frames.push(crate::vm::NativeFrameEntry {
                frame_depth: self.frames.len(),
                callee_handle,
                this_val,
                is_ctor: !new_target.is_undefined(),
            });
        }
        let r = f(self, this_val, args);
        if let Err(err) = &r {
            self.record_error_frames_if_needed(err);
        }
        if !direct_eval {
            self.native_frames.pop();
        }
        self.restore_roots(root_mark);
        self.active_new_target = prev_nt;
        self.direct_eval_call = false;
        if let Some(prev) = prev_realm {
            if let Err(err) = &r {
                self.materialize_pending_error_in_current_realm(err);
            }
            self.switch_realm(prev);
        }
        r
    }

    #[inline(always)]
    fn call_value_with_new_target_inner(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let is_direct_eval = std::mem::take(&mut self.direct_eval_call);
        self.consume_fuel()?;
        self.check_native_stack()?;
        if self.frames.len() >= self.max_call_depth {
            return Err(self.stack_limit_error());
        }
        let Some(handle) = callee.as_handle() else {
            return Err(self.not_a_function_error(callee));
        };
        match handle.kind() {
            HeapKind::NativeFn => {
                let id = match self.heap.native_fn(handle) {
                    Some(id) => id.0 as usize,
                    _ => return Err(EcmaError::TypeError("Invalid native function".into())),
                };
                if id >= self.natives.len() {
                    return Err(EcmaError::TypeError("Unknown native function".into()));
                }
                let callee_realm = self.native_realm(crate::heap::NativeFnId(id as u32));
                // Fast path: stateless builtin function pointers are Copy and re-entrancy safe.
                if let Some(NativeCallable::Builtin(f, _)) = self.natives.get(id) {
                    let f = *f;
                    let direct_eval = is_direct_eval
                        && std::ptr::fn_addr_eq(
                            f,
                            crate::builtins::global_eval as crate::vm::BuiltinFn,
                        );
                    if !direct_eval
                        && callee_realm == self.current_realm
                        && new_target.is_undefined()
                        && self.active_new_target.is_none()
                    {
                        let root_mark = self.save_roots();
                        self.native_frames.push(crate::vm::NativeFrameEntry {
                            frame_depth: self.frames.len(),
                            callee_handle: handle,
                            this_val,
                            is_ctor: false,
                        });
                        let r = f(self, this_val, args);
                        if let Err(err) = &r {
                            self.record_error_frames_if_needed(err);
                        }
                        self.native_frames.pop();
                        self.restore_roots(root_mark);
                        return r;
                    }
                    return self.call_builtin_with_realm(
                        f,
                        handle,
                        callee_realm,
                        direct_eval,
                        this_val,
                        args,
                        new_target,
                    );
                }
                self.call_native_slow(id, handle, callee_realm, this_val, args, new_target)
            }
            HeapKind::Function => self.call_js_function(handle, this_val, args, new_target),
            HeapKind::Proxy => crate::builtins::proxy_apply(self, handle, this_val, args),
            _ => Err(self.not_a_function_error(callee)),
        }
    }

    #[inline(never)]
    fn call_native_slow(
        &mut self,
        id: usize,
        callee_handle: Handle,
        callee_realm: crate::vm::RealmId,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        if let Some(NativeCallable::BuiltinCtor { ctor, prototype }) = self.natives.get(id) {
            let ctor = *ctor;
            let proto = *prototype;
            let prev_realm = self.enter_native_realm(callee_realm);
            let prev_nt = std::mem::replace(
                &mut self.active_new_target,
                (!new_target.is_undefined()).then_some(new_target),
            );
            let root_mark = self.save_roots();
            self.push_root(JsValue::from_handle(proto));
            self.native_frames.push(crate::vm::NativeFrameEntry {
                frame_depth: self.frames.len(),
                callee_handle,
                this_val,
                is_ctor: true,
            });
            let r = ctor(self, this_val, args);
            if let Err(err) = &r {
                self.record_error_frames_if_needed(err);
            }
            self.native_frames.pop();
            self.restore_roots(root_mark);
            self.active_new_target = prev_nt;
            if let Some(prev) = prev_realm {
                if let Err(err) = &r {
                    self.materialize_pending_error_in_current_realm(err);
                }
                self.switch_realm(prev);
            }
            return r;
        }
        if let Some(NativeCallable::HostMethodFast { fast_id, .. }) = self.natives.get(id) {
            let fid = *fast_id as usize;
            if let Some(spec) = self.fast_hosts.get(fid)
                && (spec.expected_argc == u8::MAX || args.len() == spec.expected_argc as usize)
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
        if let Some(NativeCallable::HostGetterFast { fast_getter_id, .. }) = self.natives.get(id) {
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
        if let Some(callable) = self.natives.get(id) {
            enum ReentrantHost {
                Fn(super::state::HostFnRc),
                Method(super::state::HostMethodFnRc),
                WithData(super::state::HostDataFn),
                Ctor {
                    ctor: super::state::HostMethodFnRc,
                    prototype: Handle,
                },
            }
            let host = match callable {
                NativeCallable::Host(f) => Some(ReentrantHost::Fn(std::rc::Rc::clone(f))),
                NativeCallable::HostMethod(f)
                | NativeCallable::HostMethodFast { f, .. }
                | NativeCallable::HostGetterFast { f, .. } => {
                    Some(ReentrantHost::Method(std::rc::Rc::clone(f)))
                }
                NativeCallable::HostWithData(f) => Some(ReentrantHost::WithData(*f)),
                NativeCallable::HostCtor { ctor, prototype } => Some(ReentrantHost::Ctor {
                    ctor: std::rc::Rc::clone(ctor),
                    prototype: *prototype,
                }),
                _ => None,
            };
            if let Some(host) = host {
                let prev_realm = self.enter_native_realm(callee_realm);
                let root_mark = self.save_roots();
                let res = match host {
                    ReentrantHost::Fn(f) => f(self, args),
                    ReentrantHost::Method(f) => f(self, this_val, args),
                    ReentrantHost::WithData(f) => f(self, callee_handle, this_val, args),
                    ReentrantHost::Ctor { ctor, prototype } => {
                        self.push_root(JsValue::from_handle(prototype));
                        ctor(self, this_val, args)
                    }
                };
                self.restore_roots(root_mark);
                if let Some(prev) = prev_realm {
                    if let Err(err) = &res {
                        self.materialize_pending_error_in_current_realm(err);
                    }
                    self.switch_realm(prev);
                }
                return res;
            }
        }
        if let Some(&NativeCallable::Wrapped { target }) = self.natives.get(id) {
            return crate::builtins::call_wrapped(self, callee_realm, target, this_val, args);
        }
        // Temporarily swap out non-Rc callable to satisfy borrow checker with zero unsafe.
        let Some(slot) = self.natives.get_mut(id) else {
            return Err(EcmaError::TypeError("Unknown native function".into()));
        };
        let mut callable = std::mem::replace(slot, NativeCallable::Dead);
        let skip_realm_switch = matches!(
            callable,
            NativeCallable::Bound { .. }
                | NativeCallable::PromiseResolve { .. }
                | NativeCallable::PromiseReject { .. }
                | NativeCallable::PromiseAllFulfill { .. }
                | NativeCallable::PromiseAllReject { .. }
        );
        let prev_realm = if skip_realm_switch {
            None
        } else {
            self.enter_native_realm(callee_realm)
        };
        let res = match &mut callable {
            NativeCallable::Builtin(f, _) => {
                let root_mark = self.save_roots();
                self.native_frames.push(crate::vm::NativeFrameEntry {
                    frame_depth: self.frames.len(),
                    callee_handle,
                    this_val,
                    is_ctor: !new_target.is_undefined(),
                });
                let r = f(self, this_val, args);
                if let Err(err) = &r {
                    self.record_error_frames_if_needed(err);
                }
                self.native_frames.pop();
                self.restore_roots(root_mark);
                r
            }
            NativeCallable::Host(f) => {
                let root_mark = self.save_roots();
                let r = f(self, args);
                self.restore_roots(root_mark);
                r
            }
            NativeCallable::HostMethod(f) => {
                let root_mark = self.save_roots();
                let r = f(self, this_val, args);
                self.restore_roots(root_mark);
                r
            }
            NativeCallable::HostWithData(f) => {
                let root_mark = self.save_roots();
                let r = f(self, callee_handle, this_val, args);
                self.restore_roots(root_mark);
                r
            }
            NativeCallable::HostMethodFast { f, .. } => {
                let root_mark = self.save_roots();
                let r = f(self, this_val, args);
                self.restore_roots(root_mark);
                r
            }
            NativeCallable::HostGetterFast { f, .. } => {
                let root_mark = self.save_roots();
                let r = f(self, this_val, args);
                self.restore_roots(root_mark);
                r
            }
            // Wrapped functions are handled above.
            NativeCallable::Wrapped { .. } | NativeCallable::Dead => {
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
                self.native_frames.push(crate::vm::NativeFrameEntry {
                    frame_depth: self.frames.len(),
                    callee_handle,
                    this_val,
                    is_ctor: true,
                });
                let r = ctor(self, this_val, args);
                if let Err(err) = &r {
                    self.record_error_frames_if_needed(err);
                }
                self.native_frames.pop();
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
                    if let Some(mut elems) = self.heap.array_mut(res_h)
                        && elems.set(idx, val)
                    {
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
        if let Some(prev) = prev_realm {
            if let Err(err) = &res {
                self.materialize_pending_error_in_current_realm(err);
            }
            self.switch_realm(prev);
        }
        if let Some(slot_back) = self.natives.get_mut(id) {
            *slot_back = callable;
        }
        res
    }

    #[cold]
    #[inline(never)]
    pub(super) fn format_not_a_function(&self, callee: JsValue) -> String {
        if let Some(frame) = self.frames.last()
            && let Some(proto) = self.protos.get(frame.proto_id as usize)
        {
            let call_ip = frame.ip.saturating_sub(1);
            if let Some(offset) = proto.byte_offset_for_pc(call_ip as u32)
                && let Some(src) = proto.source_arc.as_deref().or(proto.source_text.as_deref())
                && let Some(expr) = extract_callee_expr(src, offset as usize)
            {
                return format!("{expr} is not a function");
            }
        }
        format!("{} is not a function", self.format_value(callee))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn format_not_a_constructor(&self, ctor: JsValue) -> String {
        if let Some(frame) = self.frames.last()
            && let Some(proto) = self.protos.get(frame.proto_id as usize)
        {
            let call_ip = frame.ip.saturating_sub(1);
            if let Some(offset) = proto.byte_offset_for_pc(call_ip as u32)
                && let Some(src) = proto.source_arc.as_deref().or(proto.source_text.as_deref())
                && let Some(expr) = extract_new_target_expr(src, offset as usize)
            {
                return format!("{expr} is not a constructor");
            }
        }
        format!("{} is not a constructor", self.format_value(ctor))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn exec_throw_type_error(
        &self,
        frame_idx: usize,
        proto_id: u32,
        msg_idx: u16,
    ) -> EcmaError {
        let msg_arc = self.read_const_str_arc(proto_id, msg_idx);
        let raw = msg_arc.as_deref().unwrap_or("");
        if raw.starts_with("Assignment to constant variable") {
            return EcmaError::TypeError("Assignment to constant variable.".into());
        }
        if let Some(spec) = raw.strip_prefix(crate::bytecode::PRIVATE_ERR_PREFIX) {
            let (is_null, is_undef) = if let Some(proto) = self.protos.get(proto_id as usize)
                && let Some(frame) = self.frames.get(frame_idx)
                && let err_ip = frame.ip.saturating_sub(1)
                && let start = err_ip.saturating_sub(8)
                && let Some(obj) = proto.code.get(start..err_ip).and_then(|slice| {
                    slice.iter().rev().find_map(|op| match op {
                        OpCode::GetPrivate { obj, .. } => Some(*obj),
                        _ => None,
                    })
                }) {
                let v = self.read_reg(frame_idx, obj);
                (v.is_null(), v.is_undefined())
            } else {
                (false, false)
            };
            return EcmaError::TypeError(crate::bytecode::format_private_access_error(
                spec, is_null, is_undef,
            ));
        }
        if raw == "Cannot destructure null or undefined"
            && let Some(proto) = self.protos.get(proto_id as usize)
            && let Some(frame) = self.frames.get(frame_idx)
        {
            let err_ip = frame.ip.saturating_sub(1);
            let kind = if err_ip >= 2
                && let Some(OpCode::JumpIfNullish { val, .. }) = proto.code.get(err_ip - 2)
            {
                let v = self.read_reg(frame_idx, *val);
                if v.is_null() { "null" } else { "undefined" }
            } else {
                "undefined"
            };
            if let Some(offset) = proto.byte_offset_for_pc(err_ip as u32)
                && let Some(src) = proto.source_arc.as_deref().or(proto.source_text.as_deref())
                && let Some((prop, target)) = extract_destructure_info(src, offset as usize)
            {
                return EcmaError::TypeError(format!(
                    "Cannot destructure property '{prop}' of '{target}' as it is {kind}."
                ));
            }
        }
        EcmaError::TypeError(raw.to_owned())
    }

    /// Builds the rest array and `arguments` object for a call, as the callee requests.
    fn build_call_arg_objects(
        &mut self,
        handle: Handle,
        args: &[JsValue],
        layout: CallLayout,
    ) -> EcmaResult<(Option<JsValue>, Option<JsValue>)> {
        let rest_val = if layout.has_rest {
            let rest_slice = args.get(layout.param_count..).unwrap_or(&[]);
            let arr_h = if rest_slice.len() <= crate::heap::INLINE_ARRAY_CAP {
                let mut bits = [0u64; crate::heap::INLINE_ARRAY_CAP];
                for (dst, &v) in bits[..rest_slice.len()].iter_mut().zip(rest_slice.iter()) {
                    *dst = v.to_bits();
                }
                self.heap
                    .alloc_inline_array_bits(&bits[..rest_slice.len()])?
            } else {
                self.heap.alloc_array(rest_slice.to_vec())?
            };
            Some(JsValue::from_handle(arr_h))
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

    /// Reads `arguments[idx]` from the current frame's unescaped argument slice.
    fn get_unescaped_arg_index(
        &mut self,
        frame_idx: usize,
        idx_val: JsValue,
    ) -> EcmaResult<JsValue> {
        let Some(frame) = self.frames.get(frame_idx) else {
            return Ok(JsValue::undefined());
        };
        let args_base = frame.reg_base + frame.reg_count;
        let argc = usize::from(frame.argc);
        if let Some(i) = idx_val.as_int() {
            if i >= 0 && (i as usize) < argc {
                return Ok(self
                    .reg_stack
                    .get(args_base + i as usize)
                    .copied()
                    .unwrap_or_else(JsValue::undefined));
            }
            if let Some(obj_proto) = self.cur_realm.object_proto {
                let key = i.to_string();
                return self.get_property(JsValue::from_handle(obj_proto), &key);
            }
            return Ok(JsValue::undefined());
        }
        let key = self.to_property_key(idx_val).into_owned();
        if key == "length" {
            return Ok(JsValue::from_int(argc as i32));
        }
        if let Ok(i) = key.parse::<usize>()
            && i < argc
            && i.to_string() == key
        {
            return Ok(self
                .reg_stack
                .get(args_base + i)
                .copied()
                .unwrap_or_else(JsValue::undefined));
        }
        if let Some(obj_proto) = self.cur_realm.object_proto {
            return self.get_property(JsValue::from_handle(obj_proto), &key);
        }
        Ok(JsValue::undefined())
    }

    /// Executes `callee.apply(this_val, arguments)` using the caller frame's unescaped
    /// argument slice in `reg_stack[args_base..args_base + argc]`.
    ///
    /// Falls back to materializing a real `arguments` object when `Function.prototype.apply`
    /// or `callee.apply` has been overridden.
    pub(crate) fn call_apply_args_value(
        &mut self,
        callee_val: JsValue,
        this_val: JsValue,
        args_base: usize,
        argc: usize,
        proto_id: u32,
        call_ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        self.record_call_ic(proto_id, call_ic_idx, callee_val);
        let mut stack_buf = [JsValue::undefined(); INLINE_ARGS_CAP];
        let heap_buf;
        let args: &[JsValue] = if argc <= INLINE_ARGS_CAP {
            for (i, slot) in stack_buf[..argc].iter_mut().enumerate() {
                *slot = self
                    .reg_stack
                    .get(args_base + i)
                    .copied()
                    .unwrap_or_else(JsValue::undefined);
            }
            &stack_buf[..argc]
        } else {
            let end = args_base.saturating_add(argc).min(self.reg_stack.len());
            heap_buf = self
                .reg_stack
                .get(args_base..end)
                .map_or_else(Vec::new, |s| s.to_vec());
            &heap_buf
        };
        #[cfg(feature = "jit")]
        {
            self.sync_fn_call_apply_bits();
            let fn_apply_bits = self.cur_realm.fn_apply_bits;
            if fn_apply_bits != 0
                && let Some(ch) = callee_val
                    .as_handle()
                    .filter(|h| h.kind() == HeapKind::Function)
                && self.heap.cell_proto_index(ch) == 0
                && (self.instance_protos.is_empty() || !self.instance_protos.contains_key(&ch))
                && self.heap.func(ch).is_some_and(|f| f.props().is_none())
            {
                return self.call_value(callee_val, this_val, args);
            }
        }
        let apply_val = self.get_property(callee_val, "apply")?;
        #[cfg(feature = "jit")]
        {
            let fn_apply_bits = self.cur_realm.fn_apply_bits;
            if fn_apply_bits != 0 && apply_val.to_bits() == fn_apply_bits {
                return self.call_value(callee_val, this_val, args);
            }
        }
        #[cfg(not(feature = "jit"))]
        if let Some(fp) = self.cur_realm.function_proto
            && let Some(orig_apply) = self.heap.get_own_property(fp, "apply", &self.shapes)
            && orig_apply.to_bits() == apply_val.to_bits()
        {
            return self.call_value(callee_val, this_val, args);
        }
        let caller_handle = self.frames.last().and_then(|f| f.callee.as_handle());
        let is_strict = self
            .frames
            .last()
            .and_then(|f| self.protos.get(f.proto_id as usize))
            .is_some_and(|p| p.is_strict);
        let args_obj = if let Some(h) = caller_handle {
            self.build_arguments_object(h, args, is_strict)?
        } else {
            self.heap
                .alloc_array(args.to_vec())
                .map(JsValue::from_handle)?
        };
        let root_mark = self.save_roots();
        self.push_root(args_obj);
        let res = self.call_value(apply_val, callee_val, &[this_val, args_obj]);
        self.restore_roots(root_mark);
        res
    }
    /// Executes `callee(...r)` using the caller frame's unescaped argument slice in
    /// `reg_stack[args_base..args_base + argc]`.
    ///
    /// Falls back to allocating an array and iterating it via `Symbol.iterator` when
    /// `Array.prototype[Symbol.iterator]` has been modified.
    pub(crate) fn call_spread_args_value(
        &mut self,
        callee_val: JsValue,
        this_val: JsValue,
        args_base: usize,
        argc: usize,
        proto_id: u32,
        call_ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        self.record_call_ic(proto_id, call_ic_idx, callee_val);
        let mut stack_buf = [JsValue::undefined(); INLINE_ARGS_CAP];
        let heap_buf;
        let args: &[JsValue] = if argc <= INLINE_ARGS_CAP {
            for (i, slot) in stack_buf[..argc].iter_mut().enumerate() {
                *slot = self
                    .reg_stack
                    .get(args_base + i)
                    .copied()
                    .unwrap_or_else(JsValue::undefined);
            }
            &stack_buf[..argc]
        } else {
            let end = args_base.saturating_add(argc).min(self.reg_stack.len());
            heap_buf = self
                .reg_stack
                .get(args_base..end)
                .map_or_else(Vec::new, |s| s.to_vec());
            &heap_buf
        };
        if (self.cur_realm.iteration_intact & Self::ITER_INTACT_ARRAY) != 0 {
            return self.call_value(callee_val, this_val, args);
        }
        let arr = self
            .heap
            .alloc_array(args.to_vec())
            .map(JsValue::from_handle)?;
        let root_mark = self.save_roots();
        self.push_root(arr);
        let spread_res = crate::builtins::collect_iterable(self, arr);
        self.restore_roots(root_mark);
        let spread_args = spread_res?;
        let root_mark = self.save_roots();
        for &v in &spread_args {
            self.push_root(v);
        }
        let res = self.call_value(callee_val, this_val, &spread_args);
        self.restore_roots(root_mark);
        res
    }

    /// Executes `[].slice.call(arguments[, start[, end]])` using the caller frame's
    /// unescaped argument slice in `reg_stack[args_base..args_base + argc]`.
    ///
    /// When `Function.prototype.call` or `Array.prototype.slice` has been modified,
    /// materializes a real `arguments` object and runs the full `[].slice.call(...)` path.
    pub(crate) fn slice_args_value(
        &mut self,
        args_base: usize,
        argc: usize,
        slice_argc: u8,
        start_val: JsValue,
        end_val: JsValue,
        sync_bits: bool,
    ) -> EcmaResult<JsValue> {
        #[cfg(feature = "jit")]
        if sync_bits {
            self.sync_fn_call_apply_bits();
        }
        #[cfg(not(feature = "jit"))]
        let _ = sync_bits;
        if self.is_array_slice_call_intact() {
            let resolve = |vm: &mut Self, v: JsValue, default: usize| -> EcmaResult<usize> {
                if v.is_undefined() {
                    return Ok(default);
                }
                if let Some(i) = v.as_int() {
                    return Ok(if i < 0 {
                        (argc as isize + i as isize).max(0) as usize
                    } else {
                        (i as usize).min(argc)
                    });
                }
                let n = vm.to_number_checked(v)?;
                let t = n.trunc();
                if t.is_nan() || t == 0.0 {
                    Ok(0)
                } else if t < 0.0 {
                    Ok((argc as f64 + t).max(0.0) as usize)
                } else {
                    Ok(t.min(argc as f64) as usize)
                }
            };
            let from = if slice_argc >= 1 {
                resolve(self, start_val, 0)?
            } else {
                0
            };
            let to = if slice_argc >= 2 {
                resolve(self, end_val, argc)?
            } else {
                argc
            };
            let count = to.saturating_sub(from);
            if count <= crate::heap::INLINE_ARRAY_CAP {
                let mut bits = [JsValue::undefined().to_bits(); crate::heap::INLINE_ARRAY_CAP];
                if count > 0 {
                    let s = args_base.saturating_add(from);
                    let e = args_base.saturating_add(to).min(self.reg_stack.len());
                    if let Some(src) = self.reg_stack.get(s..e) {
                        for (dst_b, &v) in bits.iter_mut().zip(src.iter()) {
                            *dst_b = v.to_bits();
                        }
                    }
                }
                return self
                    .heap
                    .alloc_inline_array_bits(&bits[..count])
                    .map(JsValue::from_handle);
            }
            let mut elems = Vec::with_capacity(count);
            let s = args_base.saturating_add(from);
            let e = args_base.saturating_add(to).min(self.reg_stack.len());
            if let Some(src) = self.reg_stack.get(s..e) {
                elems.extend_from_slice(src);
            }
            while elems.len() < count {
                elems.push(JsValue::undefined());
            }
            return self.heap.alloc_array(elems).map(JsValue::from_handle);
        }
        let end = args_base.saturating_add(argc).min(self.reg_stack.len());
        let args = self
            .reg_stack
            .get(args_base..end)
            .map_or_else(Vec::new, |s| s.to_vec());
        let caller_handle = self.frames.last().and_then(|f| f.callee.as_handle());
        let is_strict = self
            .frames
            .last()
            .and_then(|f| self.protos.get(f.proto_id as usize))
            .is_some_and(|p| p.is_strict);
        let args_obj = if let Some(h) = caller_handle {
            self.build_arguments_object(h, &args, is_strict)?
        } else {
            self.heap.alloc_array(args).map(JsValue::from_handle)?
        };
        let root_mark = self.save_roots();
        self.push_root(args_obj);
        let res = (|| -> EcmaResult<JsValue> {
            let empty_arr = self
                .heap
                .alloc_array(Vec::new())
                .map(JsValue::from_handle)?;
            self.push_root(empty_arr);
            let slice_val = self.get_property(empty_arr, "slice")?;
            self.push_root(slice_val);
            let call_val = self.get_property(slice_val, "call")?;
            match slice_argc {
                0 => self.call_value(call_val, slice_val, &[args_obj]),
                1 => self.call_value(call_val, slice_val, &[args_obj, start_val]),
                _ => self.call_value(call_val, slice_val, &[args_obj, start_val, end_val]),
            }
        })();
        self.restore_roots(root_mark);
        res
    }
    /// Allocates the `arguments` object for a call to `handle`.
    fn build_arguments_object(
        &mut self,
        handle: Handle,
        args: &[JsValue],
        is_strict: bool,
    ) -> EcmaResult<JsValue> {
        let iter_lookup = if let Some(arr_proto) = self.cur_realm.array_proto
            && let Some(sym_iter) = self.wk.symbol_iterator
        {
            Some((
                sym_iter,
                self.heap
                    .get_own_property_key(arr_proto, sym_iter, &self.shapes),
            ))
        } else {
            None
        };
        let needs_iter_fallback = matches!(iter_lookup, Some((_, None)));
        if !needs_iter_fallback && args.len() <= 16 {
            let non_enum_wc = crate::shape::SlotAttrs(
                crate::shape::SlotAttrs::WRITABLE | crate::shape::SlotAttrs::CONFIGURABLE,
            );
            let mut shape = crate::shape::ShapeId::ROOT;
            let mut slots = [JsValue::undefined(); 19];
            let mut n = 0usize;
            for (i, &arg) in args.iter().enumerate() {
                let (next, _, _) = self.shapes.try_transition_key(
                    shape,
                    crate::atom::PropertyKey::Index(i as u32),
                    crate::shape::SlotAttrs::DEFAULT,
                )?;
                shape = next;
                slots[n] = arg;
                n += 1;
            }
            let len_key = self.shapes.atoms.key("length");
            let (next, _, _) = self
                .shapes
                .try_transition_key(shape, len_key, non_enum_wc)?;
            shape = next;
            slots[n] = JsValue::from_f64(args.len() as f64);
            n += 1;
            if let Some((sym_iter, Some(arr_iter))) = iter_lookup {
                let (next, _, _) = self
                    .shapes
                    .try_transition_key(shape, sym_iter, non_enum_wc)?;
                shape = next;
                slots[n] = arr_iter;
                n += 1;
            }
            if !is_strict {
                let callee_key = self.shapes.atoms.key("callee");
                let (next, _, _) =
                    self.shapes
                        .try_transition_key(shape, callee_key, non_enum_wc)?;
                shape = next;
                slots[n] = JsValue::from_handle(handle);
                n += 1;
            }
            let root_mark = self.save_roots();
            for &v in &slots[..n] {
                if v.as_handle().is_some() {
                    self.push_root(v);
                }
            }
            let ah =
                self.heap
                    .alloc_object_with_slots(self.cur_realm.object_proto, shape, &slots[..n]);
            self.restore_roots(root_mark);
            let ah = ah?;
            self.push_root(JsValue::from_handle(ah));
            self.heap
                .set_host_data(ah, Box::new(crate::builtins::ArgumentsData::new()))?;
            if is_strict {
                let throw_fn = self.get_or_alloc_strict_args_callee_throw()?;
                self.define_accessor(
                    ah,
                    "callee",
                    Some(throw_fn),
                    Some(throw_fn),
                    crate::property::PropertyAttributes::new(false, false, false),
                )?;
            }
            return Ok(JsValue::from_handle(ah));
        }

        let ah = self.heap.alloc_object(self.cur_realm.object_proto)?;
        self.push_root(JsValue::from_handle(ah));
        self.heap
            .set_host_data(ah, Box::new(crate::builtins::ArgumentsData::new()))?;
        const ARG_INDEX_STRS: [&str; 16] = [
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15",
        ];
        let index_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        for (i, arg) in args.iter().copied().enumerate() {
            if let Some(&key) = ARG_INDEX_STRS.get(i) {
                let _ = self
                    .heap
                    .define_property(ah, key, arg, index_desc, &mut self.shapes)?;
            } else {
                let _ = self.heap.define_property(
                    ah,
                    &i.to_string(),
                    arg,
                    index_desc,
                    &mut self.shapes,
                )?;
            }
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
        if let Some(arr_proto) = self.cur_realm.array_proto
            && let Some((sym_iter, arr_iter_opt)) = iter_lookup
        {
            if let Some(arr_iter) = arr_iter_opt {
                let _ = self.heap.define_property_key(
                    ah,
                    sym_iter,
                    arr_iter,
                    non_enum_wc,
                    &mut self.shapes,
                )?;
            } else if let Some(sym_ctor) = self.cur_realm.globals.get("Symbol").copied()
                && let Ok(iter_sym) = self.get_property(sym_ctor, "iterator")
                && iter_sym
                    .as_handle()
                    .is_some_and(|sh| self.heap.symbol(sh).is_some())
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
        }
        if is_strict {
            let throw_fn = self.get_or_alloc_strict_args_callee_throw()?;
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

    fn get_or_alloc_strict_args_callee_throw(&mut self) -> EcmaResult<JsValue> {
        match self.cur_realm.throw_type_error {
            Some(h) => Ok(JsValue::from_handle(h)),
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
                self.cur_realm.throw_type_error = h.as_handle();
                Ok(h)
            }
        }
    }

    /// Pushes the callee frame for `handle` and fills its parameter registers.
    ///
    /// Attaches extras only for `new.target`, a captured `with` stack, or an async promise.
    #[allow(clippy::too_many_arguments)]
    fn push_call_frame(
        &mut self,
        handle: Handle,
        proto_id: u32,
        context: Option<Handle>,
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
        frame.set_context(context);
        let frame_idx = self.push_frame(frame)?;
        if !new_target.is_undefined()
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.new_target = new_target;
        }
        if let Some(f) = self.heap.func(handle)
            && let Some(ws) = f.captured_with_stack()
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
        if layout.has_unescaped_args && !args.is_empty() {
            if args.len() > u16::MAX as usize {
                let _ = self.pop_frame();
                return Err(EcmaError::RangeError(
                    "Maximum call stack size exceeded".to_owned(),
                ));
            }
            let argc = args.len();
            let args_base = self.reg_top;
            let Some(new_top) = args_base.checked_add(argc) else {
                let _ = self.pop_frame();
                return Err(EcmaError::RangeError(
                    "Maximum call stack size exceeded".to_owned(),
                ));
            };
            if new_top > crate::vm::state::MAX_REG_STACK || !self.grow_reg_stack(new_top) {
                let _ = self.pop_frame();
                return Err(EcmaError::RangeError(
                    "Maximum call stack size exceeded".to_owned(),
                ));
            }
            if let Some(dst) = self.reg_stack.get_mut(args_base..new_top) {
                dst.copy_from_slice(&args[..argc]);
            }
            self.reg_top = new_top;
        }
        Ok(frame_idx)
    }

    /// Starts a call to the non-generator bytecode function `handle`.
    ///
    /// Runs the callee in native JIT code when possible. Otherwise pushes its frame
    /// and returns the frame index without running it.
    #[inline(never)]
    fn start_js_call(
        &mut self,
        handle: Handle,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsCallStart> {
        let (proto_id, context, is_async, bound_this, bound_new_target, is_derived_ctor, has_with) =
            match self.heap.func(handle) {
                Some(f) => (
                    f.proto_id(),
                    f.context(),
                    f.is_async(),
                    f.bound_this(),
                    f.bound_new_target(),
                    f.super_ctor().is_some(),
                    f.captured_with_stack().is_some_and(|ws| !ws.is_empty()),
                ),
                _ => return Err(EcmaError::TypeError("Invalid function".into())),
            };
        let (mut layout, mut call_flags) = self
            .call_layout(proto_id)
            .ok_or_else(|| EcmaError::TypeError("Missing function prototype".into()))?;
        let was_lazy = (call_flags & crate::bytecode::CALL_FLAG_LAZY) != 0;
        if was_lazy {
            self.materialize_lazy_proto(proto_id)?;
            let Some(refreshed) = self.call_layout(proto_id) else {
                return Err(EcmaError::TypeError("Missing function prototype".into()));
            };
            layout = refreshed.0;
            call_flags = refreshed.1;
        }
        self.ensure_proto_ics_fresh(proto_id);
        let effective_new_target = bound_new_target.unwrap_or(new_target);
        let callee_realm = self.heap.fn_realm(handle);
        let prev_realm = self.enter_script_realm(callee_realm);
        if (call_flags & crate::bytecode::CALL_FLAG_CLASS_CTOR) != 0
            && effective_new_target.is_undefined()
        {
            let err =
                EcmaError::TypeError("Class constructor cannot be invoked without 'new'".into());
            if let Some(prev) = prev_realm {
                self.materialize_pending_error_in_current_realm(&err);
                self.switch_realm(prev);
            }
            return Err(err);
        }
        let effective_this_raw = if was_lazy
            && bound_this.is_some()
            && self
                .protos
                .get(proto_id as usize)
                .is_some_and(|p| p.is_arrow && !p.observes_lexical_this)
        {
            this_val
        } else {
            bound_this.unwrap_or(this_val)
        };
        let effective_this = self.call_this_value(effective_this_raw, is_derived_ctor, call_flags);
        #[cfg(feature = "jit")]
        self.poll_bg_compilations();
        #[cfg(feature = "jit")]
        self.tick_compile_countdown(proto_id);
        #[cfg(not(feature = "jit"))]
        self.maybe_promote_tier1(proto_id);
        #[cfg(feature = "jit")]
        if !is_async
            && !has_with
            && let Some(res) = self.try_exec_native_jit(
                JsValue::from_handle(handle),
                proto_id,
                args,
                effective_this,
                effective_new_target,
                is_derived_ctor,
                context,
            )
        {
            if let Some(prev) = prev_realm {
                if let Err(err) = &res {
                    self.materialize_pending_error_in_current_realm(err);
                }
                self.switch_realm(prev);
            }
            return res.map(JsCallStart::Done);
        }
        #[cfg(not(feature = "jit"))]
        let _ = has_with;
        let arg_objects = match self.build_call_arg_objects(handle, args, layout) {
            Ok(v) => v,
            Err(e) => {
                if let Some(prev) = prev_realm {
                    self.switch_realm(prev);
                }
                return Err(e);
            }
        };
        let async_promise = if is_async {
            match self.heap.alloc_promise() {
                Ok(p) => Some(p),
                Err(e) => {
                    if let Some(prev) = prev_realm {
                        self.switch_realm(prev);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };
        let mut flags = 0;
        if !new_target.is_undefined() {
            flags |= crate::vm::FRAME_CONSTRUCT;
        }
        if is_derived_ctor {
            flags |= FRAME_DERIVED_CTOR;
        }
        if is_async {
            flags |= FRAME_ASYNC;
        }
        let frame_idx = match self.push_call_frame(
            handle,
            proto_id,
            context,
            effective_this,
            effective_new_target,
            flags,
            args,
            layout,
            arg_objects,
        ) {
            Ok(idx) => idx,
            Err(e) => {
                if let Some(prev) = prev_realm {
                    self.switch_realm(prev);
                }
                return Err(e);
            }
        };
        if (async_promise.is_some() || prev_realm.is_some())
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            if let Some(p) = async_promise {
                e.async_promise = Some(p);
            }
            e.caller_realm = prev_realm;
        }
        Ok(JsCallStart::Pushed(frame_idx))
    }

    /// Reads the register layout and packed `CALL_FLAG_*` bits of `proto_id`.
    #[inline]
    fn call_layout(&self, proto_id: u32) -> Option<(CallLayout, u32)> {
        self.protos.get(proto_id as usize).map(|p| {
            (
                CallLayout {
                    reg_count: p.reg_count as usize,
                    param_count: p.param_count as usize,
                    has_rest: (p.call_flags & crate::bytecode::CALL_FLAG_HAS_REST) != 0,
                    has_unescaped_args: (p.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS)
                        != 0,
                    arguments_reg: p.arguments_reg,
                    is_strict: (p.call_flags & crate::bytecode::CALL_FLAG_STRICT) != 0,
                },
                p.call_flags,
            )
        })
    }

    /// Computes the callee `this` binding per OrdinaryCallBindThis.
    fn call_this_value(
        &mut self,
        this_val: JsValue,
        is_derived_ctor: bool,
        call_flags: u32,
    ) -> JsValue {
        if is_derived_ctor {
            return JsValue::empty();
        }
        if (call_flags & (crate::bytecode::CALL_FLAG_ARROW | crate::bytecode::CALL_FLAG_STRICT))
            != 0
            || self.cur_realm.global_this.is_undefined()
        {
            return this_val;
        }
        if this_val.is_nullish() {
            return self.cur_realm.global_this;
        }
        if !this_val.is_empty()
            && is_primitive_value(this_val)
            && let Ok(obj_ctor) = self.get_property(self.cur_realm.global_this, "Object")
            && let Ok(boxed) = self.call_value(obj_ctor, JsValue::undefined(), &[this_val])
        {
            return boxed;
        }
        this_val
    }

    #[inline(never)]
    fn call_js_function(
        &mut self,
        handle: crate::value::Handle,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let is_generator = match self.heap.func(handle) {
            Some(f) => f.is_generator(),
            _ => return Err(EcmaError::TypeError("Invalid function".into())),
        };
        if is_generator {
            return self.call_generator_function(handle, this_val, args, new_target);
        }
        #[cfg(feature = "jit")]
        let frame_idx = match self.start_js_call(handle, this_val, args, new_target)? {
            JsCallStart::Done(v) => return Ok(v),
            JsCallStart::Pushed(idx) => idx,
        };
        #[cfg(not(feature = "jit"))]
        let JsCallStart::Pushed(frame_idx) =
            self.start_js_call(handle, this_val, args, new_target)?;
        let async_promise = self.frames.extras(frame_idx).and_then(|e| e.async_promise);
        let res = self.run_frame_loop(frame_idx);
        if let Err(err) = &res
            && self
                .frames
                .extras(frame_idx)
                .is_some_and(|e| e.caller_realm.is_some())
        {
            self.materialize_pending_error_in_current_realm(err);
        }
        let _ = self.pop_frame();

        if let Some(promise) = async_promise {
            return self.finish_async_call(promise, res);
        }
        match res? {
            FrameExit::Return(val) => Ok(val),
            FrameExit::SuspendedAsync(p) => Ok(JsValue::from_handle(p)),
            FrameExit::SuspendedYield { value, .. } => Ok(value),
        }
    }

    #[inline(never)]
    fn finish_async_call(
        &mut self,
        promise: Handle,
        res: EcmaResult<FrameExit>,
    ) -> EcmaResult<JsValue> {
        match res {
            Ok(FrameExit::Return(val)) => self.fulfill_promise(promise, val),
            Ok(FrameExit::SuspendedAsync(_)) => {}
            Ok(FrameExit::SuspendedYield { value, .. }) => self.fulfill_promise(promise, value),
            Err(err) => {
                if matches!(
                    err,
                    EcmaError::FuelExhausted | EcmaError::OutOfMemory | EcmaError::Timeout
                ) {
                    return Err(err);
                }
                let reason = if let Some(exc) = self.pending_exception.take() {
                    exc
                } else {
                    self.error_to_js_value(&err)?
                };
                self.reject_promise(promise, reason);
            }
        }
        Ok(JsValue::from_handle(promise))
    }

    /// Short call path used by `jit_call` for uncompiled bytecode functions.
    ///
    /// Reads function metadata once, delegates complex call shapes to
    /// [`Self::call_js_function`], and otherwise pushes a single frame without
    /// redundantly zero-filling slots overwritten by copied arguments.
    #[cfg(feature = "jit")]
    #[inline(never)]
    pub(crate) fn call_uncompiled_js_from_jit(
        &mut self,
        handle: Handle,
        this_val: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let (
            proto_id,
            context,
            is_generator,
            is_async,
            bound_this,
            bound_new_target,
            is_derived_ctor,
            has_with,
        ) = match self.heap.func(handle) {
            Some(f) => (
                f.proto_id(),
                f.context(),
                f.is_generator(),
                f.is_async(),
                f.bound_this(),
                f.bound_new_target(),
                f.super_ctor().is_some(),
                f.captured_with_stack().is_some_and(|ws| !ws.is_empty()),
            ),
            _ => return Err(EcmaError::TypeError("Invalid function".into())),
        };
        if is_generator || is_async || has_with || bound_new_target.is_some() || is_derived_ctor {
            return self.call_js_function(handle, this_val, args, JsValue::undefined());
        }
        let Some((layout, call_flags)) = self.call_layout(proto_id) else {
            return Err(EcmaError::TypeError("Missing function prototype".into()));
        };
        if (call_flags & (crate::bytecode::CALL_FLAG_LAZY | crate::bytecode::CALL_FLAG_CLASS_CTOR))
            != 0
        {
            return self.call_js_function(handle, this_val, args, JsValue::undefined());
        }
        self.consume_fuel()?;
        if self.frames.len() >= self.max_call_depth {
            return Err(self.stack_limit_error());
        }
        let callee_realm = self.heap.fn_realm(handle);
        let prev_realm = self.enter_script_realm(callee_realm);
        let effective_this =
            self.call_this_value(bound_this.unwrap_or(this_val), false, call_flags);
        self.poll_bg_compilations();
        self.tick_compile_countdown(proto_id);
        if let Some(res) = self.try_exec_native_jit(
            JsValue::from_handle(handle),
            proto_id,
            args,
            effective_this,
            JsValue::undefined(),
            false,
            context,
        ) {
            if let Some(prev) = prev_realm {
                if let Err(err) = &res {
                    self.materialize_pending_error_in_current_realm(err);
                }
                self.switch_realm(prev);
            }
            return res;
        }
        let arg_objects = if layout.has_rest || layout.arguments_reg.is_some() {
            match self.build_call_arg_objects(handle, args, layout) {
                Ok(v) => v,
                Err(e) => {
                    if let Some(prev) = prev_realm {
                        self.switch_realm(prev);
                    }
                    return Err(e);
                }
            }
        } else {
            (None, None)
        };
        let base = self.reg_top;
        if layout.has_unescaped_args && args.len() > u16::MAX as usize {
            if let Some(prev) = prev_realm {
                self.switch_realm(prev);
            }
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        }
        let extra_uargs = if layout.has_unescaped_args {
            args.len()
        } else {
            0
        };
        let Some(frame_end) = base.checked_add(layout.reg_count) else {
            if let Some(prev) = prev_realm {
                self.switch_realm(prev);
            }
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        };
        let Some(new_top) = frame_end.checked_add(extra_uargs) else {
            if let Some(prev) = prev_realm {
                self.switch_realm(prev);
            }
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        };
        if new_top > crate::vm::state::MAX_REG_STACK || !self.grow_reg_stack(new_top) {
            if let Some(prev) = prev_realm {
                self.switch_realm(prev);
            }
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        }
        let copied = layout.param_count.min(args.len()).min(layout.reg_count);
        if let Some(dst) = self.reg_stack.get_mut(base..frame_end) {
            dst[..copied].copy_from_slice(&args[..copied]);
            dst[copied..].fill(JsValue::undefined());
            let (rest_val, args_val) = arg_objects;
            if let Some(rv) = rest_val
                && let Some(slot) = dst.get_mut(layout.param_count)
            {
                *slot = rv;
            }
            if let Some(reg) = layout.arguments_reg
                && let Some(av) = args_val
                && let Some(slot) = dst.get_mut(reg as usize)
            {
                *slot = av;
            }
        }
        if extra_uargs > 0
            && let Some(uargs_dst) = self.reg_stack.get_mut(frame_end..new_top)
        {
            uargs_dst.copy_from_slice(&args[..extra_uargs]);
        }
        self.reg_top = new_top;
        let mut frame = Frame::new(proto_id, base, layout.reg_count, effective_this);
        frame.callee = JsValue::from_handle(handle);
        frame.argc = u16::try_from(args.len()).unwrap_or(u16::MAX);
        frame.set_context(context);
        let frame_idx = match self.push_raw_frame(frame) {
            Ok(idx) => idx,
            Err(err) => {
                self.reg_top = base;
                if let Some(prev) = prev_realm {
                    self.switch_realm(prev);
                }
                return Err(err);
            }
        };
        if let Some(prev) = prev_realm
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.caller_realm = Some(prev);
        }
        let res = self.run_frame_loop(frame_idx);
        if let Err(err) = &res
            && prev_realm.is_some()
        {
            self.materialize_pending_error_in_current_realm(err);
        }
        let _ = self.pop_frame();
        match res? {
            FrameExit::Return(val) => Ok(val),
            FrameExit::SuspendedAsync(p) => Ok(JsValue::from_handle(p)),
            FrameExit::SuspendedYield { value, .. } => Ok(value),
        }
    }

    /// Calls a generator function: runs its prologue and returns the generator object.
    #[inline(never)]
    fn call_generator_function(
        &mut self,
        handle: Handle,
        this_val: JsValue,
        args: &[JsValue],
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let (proto_id, context, is_async, bound_this, bound_new_target, is_derived_ctor) =
            match self.heap.func(handle) {
                Some(f) => (
                    f.proto_id(),
                    f.context(),
                    f.is_async(),
                    f.bound_this(),
                    f.bound_new_target(),
                    f.super_ctor().is_some(),
                ),
                _ => return Err(EcmaError::TypeError("Invalid function".into())),
            };
        let (mut layout, mut call_flags) = self
            .call_layout(proto_id)
            .ok_or_else(|| EcmaError::TypeError("Missing function prototype".into()))?;
        if (call_flags & crate::bytecode::CALL_FLAG_LAZY) != 0 {
            self.materialize_lazy_proto(proto_id)?;
            let Some(refreshed) = self.call_layout(proto_id) else {
                return Err(EcmaError::TypeError("Missing function prototype".into()));
            };
            layout = refreshed.0;
            call_flags = refreshed.1;
        }
        self.ensure_proto_ics_fresh(proto_id);
        let effective_new_target = bound_new_target.unwrap_or(new_target);
        let callee_realm = self.heap.fn_realm(handle);
        if (call_flags & crate::bytecode::CALL_FLAG_CLASS_CTOR) != 0
            && effective_new_target.is_undefined()
        {
            let err =
                EcmaError::TypeError("Class constructor cannot be invoked without 'new'".into());
            if callee_realm != self.current_realm {
                let prev = self.switch_realm(callee_realm);
                self.materialize_pending_error_in_current_realm(&err);
                self.switch_realm(prev);
            }
            return Err(err);
        }
        let effective_this =
            self.call_this_value(bound_this.unwrap_or(this_val), is_derived_ctor, call_flags);
        let arg_objects = self.build_call_arg_objects(handle, args, layout)?;
        let frame_idx = self.push_call_frame(
            handle,
            proto_id,
            context,
            effective_this,
            effective_new_target,
            FRAME_GENERATOR,
            args,
            layout,
            arg_objects,
        )?;
        let prev_realm = self.enter_script_realm(callee_realm);
        let res = self.run_frame_loop(frame_idx);
        if let Some(prev) = prev_realm {
            if let Err(err) = &res {
                self.materialize_pending_error_in_current_realm(err);
            }
            self.switch_realm(prev);
        }
        let saved_regs = if matches!(res, Ok(FrameExit::SuspendedYield { .. })) {
            self.frame_regs(frame_idx).to_vec()
        } else {
            Vec::new()
        };
        let saved = self.pop_frame_saved();
        let gen_obj = match res? {
            FrameExit::SuspendedYield { dst, .. } => {
                let (ip, try_stack, with_stack, pending_throws, saved_context) = match saved {
                    Some(f) => {
                        let extras = f.extras.unwrap_or_default();
                        (
                            f.frame.ip,
                            extras
                                .try_stack
                                .into_iter()
                                .map(TryHandler::into_saved)
                                .collect(),
                            extras.with_stack,
                            extras.pending_throws,
                            f.frame.context(),
                        )
                    }
                    None => (0, Vec::new(), Vec::new(), Vec::new(), None),
                };
                crate::heap::JsGenerator {
                    proto_id,
                    ip,
                    regs: saved_regs,
                    context: saved_context,
                    callee: JsValue::from_handle(handle),
                    this_val: effective_this,
                    try_stack,
                    with_stack,
                    pending_throws,
                    yield_dst: dst,
                    state: crate::heap::GeneratorState::SuspendedStart,
                    is_async,
                    busy: false,
                    requests: std::collections::VecDeque::new(),
                    realm: callee_realm,
                }
            }
            FrameExit::Return(_) | FrameExit::SuspendedAsync(_) => crate::heap::JsGenerator {
                proto_id,
                ip: 0,
                regs: Vec::new(),
                context: None,
                callee: JsValue::undefined(),
                this_val: effective_this,
                try_stack: Vec::new(),
                with_stack: Vec::new(),
                pending_throws: Vec::new(),
                yield_dst: 0,
                state: crate::heap::GeneratorState::Completed,
                is_async,
                busy: false,
                requests: std::collections::VecDeque::new(),
                realm: callee_realm,
            },
        };
        // The default prototype comes from the realm of the generator function.
        let prev_realm = self.switch_realm(callee_realm);
        let gh = self.heap.alloc(HeapObject::Generator(Box::new(gen_obj)));
        self.switch_realm(prev_realm);
        Ok(JsValue::from_handle(gh?))
    }

    /// Fast-path compilation countdown tick for call and tight-loop back-edge sites.
    ///
    /// When `compile_countdown > 1`, decrements in place and returns without scanning
    /// bytecode or touching `jit_table`. Otherwise delegates to `on_compile_countdown_zero`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn tick_compile_countdown(&mut self, proto_id: u32) {
        #[cfg(feature = "jit")]
        {
            if self.jit_compiler.is_none() {
                return;
            }
            if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                let cd = proto.compile_countdown;
                if cd > 1 {
                    proto.compile_countdown = cd - 1;
                    return;
                }
                if cd == 0
                    && !self.sync_jit
                    && self.hot_threshold >= crate::vm::state::DEFAULT_HOT_THRESHOLD
                    && self.baseline_threshold >= crate::vm::state::DEFAULT_BASELINE_THRESHOLD
                {
                    proto.hotness = proto.hotness.saturating_add(1);
                    proto.compile_countdown = self.hot_threshold - 1;
                    return;
                }
            }
            self.on_compile_countdown_zero(proto_id);
        }
        #[cfg(not(feature = "jit"))]
        let _ = proto_id;
    }

    #[cfg(not(feature = "jit"))]
    fn maybe_promote_tier1(&mut self, proto_id: u32) -> bool {
        let should_collect = self.protos.get(proto_id as usize).is_some_and(|p| {
            (p.call_flags & crate::bytecode::CALL_FLAG_TIER1) == 0
                && p.hotness.saturating_add(1) == self.hot_threshold
        });
        let captured_locals = if should_collect {
            self.collect_captured_local_regs(proto_id)
        } else {
            Vec::new()
        };
        #[cfg(feature = "jit")]
        let (can_compile, can_baseline, hit_no_room, eviction_count) = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .map_or((true, true, false, 0), |e| {
                let no_room = e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch);
                let evicted = self.is_eviction_blocked(e.evicted_in_cleanup_epoch);
                let can = e.compiled.is_none() && !e.disabled && !evicted && !no_room;
                (
                    can,
                    can && !e.baseline_unsupported,
                    no_room,
                    e.eviction_count,
                )
            });
        #[cfg(not(feature = "jit"))]
        let hit_no_room = false;
        #[cfg(feature = "jit")]
        let (proto_hotness, proto_code_len, proto_has_loop, tier2_worthwhile) = {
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
                if proto.has_loop {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_LOOP;
                }
            }
            let worth = self.sync_jit
                || self.baseline_threshold == u32::MAX
                || Self::proto_benefits_from_tier2(proto);
            (proto.hotness, proto.code.len(), proto.has_loop, worth)
        };
        #[cfg(not(feature = "jit"))]
        let (proto_hotness, _proto_code_len, _proto_has_loop, _tier2_worthwhile) = {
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
                if proto.has_loop {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_LOOP;
                }
            }
            (proto.hotness, proto.code.len(), proto.has_loop, false)
        };
        #[cfg(feature = "jit")]
        let target_baseline_threshold =
            self.effective_baseline_threshold(proto_code_len, eviction_count);
        #[cfg(feature = "jit")]
        let baseline_crossed = target_baseline_threshold > 0
            && target_baseline_threshold < u32::MAX
            && proto_hotness >= target_baseline_threshold
            && can_baseline;
        #[cfg(not(feature = "jit"))]
        let baseline_crossed = false;
        #[cfg(feature = "jit")]
        let target_jit_threshold =
            self.effective_jit_threshold(proto_code_len, proto_has_loop, eviction_count);
        #[cfg(feature = "jit")]
        let jit_crossed = tier2_worthwhile && proto_hotness >= target_jit_threshold && can_compile;
        #[cfg(not(feature = "jit"))]
        let jit_crossed = false;
        let is_hot = proto_hotness >= self.hot_threshold;
        #[cfg(feature = "jit")]
        if hit_no_room {
            self.poll_code_reclaim_timer();
        }
        #[cfg(not(feature = "jit"))]
        let _ = hit_no_room;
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
                Some(Some(e)) if e.disabled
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

    /// Returns `true` if `proto` contains enough natively-compiled operations to
    /// benefit from Tier-2 (Cranelift) compilation rather than staying in Baseline.
    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(crate) fn proto_benefits_from_tier2(proto: &crate::bytecode::FunctionProto) -> bool {
        (proto.call_flags & crate::bytecode::CALL_FLAG_BENEFITS_TIER2) != 0
    }

    /// Returns the realm property key for name constant `idx` of `proto_id`.
    ///
    /// Reads the key resolved at load time. Falls back to interning the constant text
    /// for prototypes that were not loaded through the VM.
    #[inline]
    pub(crate) fn const_key(&mut self, proto_id: u32, idx: u16) -> crate::atom::PropertyKey {
        if let Some(Some(k)) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.const_keys.get(idx as usize))
        {
            return *k;
        }
        let name = self.read_const_str_arc(proto_id, idx);
        self.shapes.atoms.key(name.as_deref().unwrap_or(""))
    }

    /// Reads static-key `super.prop` using a prototype-chain inline cache guarded by
    /// `home`'s shape, direct prototype, and validity cell.
    pub(crate) fn get_super_prop_ic(
        &mut self,
        home_val: JsValue,
        key_idx: u16,
        recv_val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        if let Some(home_h) = home_val.as_handle()
            && home_h.kind() == HeapKind::Object
            && let Some((home_shape, home_proto)) = self
                .heap
                .obj(home_h)
                .filter(|o| !o.is_dict())
                .map(|o| (o.shape(), o.proto()))
            && let Some((holder_handle, holder_slot)) = self
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.ic(ic_idx as usize))
                .and_then(|ic| {
                    let count = ic.proto_count();
                    ic.proto_entries()[..count]
                        .iter()
                        .flatten()
                        .find(|e| {
                            e.receiver_kind == HeapKind::Object
                                && e.receiver_shape == home_shape
                                && e.expected_proto == home_proto
                                && e.getter.is_none()
                                && e.is_cell_valid()
                        })
                        .map(|e| (e.holder_handle, e.holder_slot))
                })
            && let Some(val) = self
                .heap
                .obj(holder_handle)
                .filter(|h| !h.is_dict())
                .and_then(|h| {
                    if h.shape().has_accessor()
                        && self.shapes.slot_attrs(h.shape(), holder_slot).is_accessor()
                    {
                        return None;
                    }
                    self.heap.get_object_slot(holder_handle, holder_slot)
                })
        {
            self.stats.ic_hits += 1;
            return Ok(val);
        }

        let Some(home_h) = home_val.as_handle().filter(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) else {
            return Err(EcmaError::TypeError(
                "Cannot convert undefined or null to object".into(),
            ));
        };
        let proto = self.prototype_of_handle(home_h)?;
        let base_val = proto.map_or_else(JsValue::null, JsValue::from_handle);
        let name_arc = self.read_const_str_arc(proto_id, key_idx);
        let key_val = match name_arc.as_deref() {
            Some(s) => self.heap.alloc_string(s)?,
            None => JsValue::undefined(),
        };
        let out = crate::builtins::reflect_get_value(self, base_val, key_val, recv_val)?;

        if home_h.kind() == HeapKind::Object
            && let Some(proto_h) = proto
            && let Some((home_shape, home_proto)) = self
                .heap
                .obj(home_h)
                .filter(|o| !o.is_dict())
                .map(|o| (o.shape(), o.proto()))
            && home_proto == Some(proto_h)
            && name_arc.is_some()
        {
            let key = self.const_key(proto_id, key_idx);
            let mut cur = Some(proto_h);
            let mut guard = 0usize;
            let mut resolved = None;
            while let Some(h) = cur {
                if guard > 64 {
                    break;
                }
                guard += 1;
                match self.heap.cell(h) {
                    Some(crate::heap::CellRef::Object(o)) if !o.is_dict() => {
                        if let Some(slot) = self.shapes.lookup_key(o.shape(), key) {
                            if !self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
                                resolved = Some((h, slot));
                            }
                            break;
                        }
                        cur = o.proto();
                    }
                    _ => break,
                }
            }
            if let Some((holder_h, holder_slot)) = resolved {
                self.heap.mark_as_prototype(home_h);
                let mut mcur = Some(proto_h);
                let mut mguard = 0usize;
                while let Some(h) = mcur {
                    if mguard > 64 {
                        break;
                    }
                    mguard += 1;
                    self.heap.mark_as_prototype(h);
                    if h == holder_h {
                        break;
                    }
                    mcur = self.heap.obj(h).and_then(|o| o.proto());
                }
                let cell = self.validity_cell_guard_for(home_proto);
                let entry = crate::ic::ProtoIcEntry {
                    receiver_kind: HeapKind::Object,
                    receiver_shape: home_shape,
                    expected_proto: home_proto,
                    proto_shape: None,
                    holder_handle: holder_h,
                    holder_slot,
                    getter: None,
                    getter_proto_id: None,
                    getter_has_context: false,
                    fast_getter_id: None,
                    cell,
                };
                let new_live = crate::ic::LiveProtoIc::from_entry(&entry);
                let mut recorded_proto_ic = false;
                let mut ext_delta = 0usize;
                if let Some(proto_meta) = self.protos.get_mut(proto_id as usize) {
                    let prev_count = proto_meta
                        .ic(ic_idx as usize)
                        .map_or(0, |ic| ic.proto_count());
                    let prev_live_ok =
                        proto_meta
                            .live_proto_ics
                            .get(ic_idx as usize)
                            .is_some_and(|p| {
                                p.expected_version != u32::MAX
                                    && p.getter_proto_id == new_live.getter_proto_id
                                    && p.fast_getter_id == new_live.fast_getter_id
                            });
                    let recorded = if let Some((ic, ic_delta)) =
                        proto_meta.ic_mut_with_delta(ic_idx as usize)
                    {
                        ext_delta += ic_delta;
                        ic.record_proto(entry)
                    } else {
                        false
                    };
                    if recorded {
                        ext_delta += proto_meta.ensure_live_proto_ics();
                        recorded_proto_ic = true;
                        let new_count = proto_meta
                            .ic(ic_idx as usize)
                            .map_or(0, |ic| ic.proto_count());
                        let in_place = prev_count == 1 && new_count == 1 && prev_live_ok;
                        if let Some(live) = proto_meta.live_proto_ics.get_mut(ic_idx as usize) {
                            *live = new_live;
                        }
                        if !in_place {
                            proto_meta.ic_epoch = proto_meta.ic_epoch.wrapping_add(1);
                        }
                    }
                }
                if ext_delta > 0 {
                    self.add_proto_external_bytes(proto_id as usize, ext_delta);
                }
                if recorded_proto_ic {
                    self.mark_proto_ic_young(proto_id);
                }
            }
        }

        Ok(out)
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
                Constant::Utf16String(_) | Constant::Number(_) | Constant::BigInt(_) => None,
            })
    }

    pub(crate) fn record_index_fb(&mut self, proto_id: u32, pc: usize, obj: JsValue) {
        let bit = if let Some(oh) = obj.as_handle() {
            match oh.kind() {
                HeapKind::Array => crate::bytecode::IDX_FB_ARRAY,
                HeapKind::TypedArray => match self.heap.typed_array(oh) {
                    Some(ta) => match ta.kind {
                        crate::heap::TypedArrayKind::Float32 => crate::bytecode::IDX_FB_TA_F32,
                        crate::heap::TypedArrayKind::Int32 => crate::bytecode::IDX_FB_TA_I32,
                        crate::heap::TypedArrayKind::Float64 => crate::bytecode::IDX_FB_TA_F64,
                        crate::heap::TypedArrayKind::Uint8 => crate::bytecode::IDX_FB_TA_U8,
                        crate::heap::TypedArrayKind::Uint32 => crate::bytecode::IDX_FB_TA_U32,
                        crate::heap::TypedArrayKind::Int8 => crate::bytecode::IDX_FB_TA_I8,
                        crate::heap::TypedArrayKind::Uint8Clamped => crate::bytecode::IDX_FB_TA_U8C,
                        crate::heap::TypedArrayKind::Int16 => crate::bytecode::IDX_FB_TA_I16,
                        crate::heap::TypedArrayKind::Uint16 => crate::bytecode::IDX_FB_TA_U16,
                        _ => crate::bytecode::IDX_FB_OTHER,
                    },
                    _ => crate::bytecode::IDX_FB_OTHER,
                },
                _ => crate::bytecode::IDX_FB_OTHER,
            }
        } else {
            crate::bytecode::IDX_FB_OTHER
        };
        let ext_delta = if let Some(proto) = self.protos.get_mut(proto_id as usize) {
            let (changed, delta) = proto.record_index_feedback(pc, bit);
            if changed {
                proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
            }
            delta
        } else {
            0
        };
        if ext_delta > 0 {
            self.add_proto_external_bytes(proto_id as usize, ext_delta);
        }
    }

    /// Runs frame `entry_idx` until it returns, suspends, or throws.
    ///
    /// Calls to plain bytecode functions push a frame and continue in this loop.
    /// Every frame above `entry_idx` is popped before this returns.
    pub(super) fn run_frame_loop(&mut self, entry_idx: usize) -> EcmaResult<FrameExit> {
        if let Err(err) = self.check_native_stack() {
            while self.frames.len() > entry_idx + 1 {
                let _ = self.pop_frame();
            }
            return Err(err);
        }
        #[cfg(feature = "jit")]
        let paused_jit_seg = if let Some(seg) = self.jit_stack_segments.last_mut()
            && seg.1 == 0
        {
            let pause_anchor = 0u64;
            seg.1 = (&raw const pause_anchor as usize).saturating_sub(64);
            true
        } else {
            false
        };
        let res = self.run_frame_loop_inner(entry_idx);
        #[cfg(feature = "jit")]
        if paused_jit_seg && let Some(seg) = self.jit_stack_segments.last_mut() {
            seg.1 = 0;
        }
        while self.frames.len() > entry_idx + 1 {
            let _ = self.pop_frame();
        }
        res
    }

    /// Returns cached dispatch state for frame `frame_idx`.
    #[inline]
    fn frame_cursor(&self, frame_idx: usize) -> Option<FrameCursor> {
        let f = self.frames.get(frame_idx)?;
        let reg_end = f
            .reg_base
            .checked_add(f.reg_count)
            .filter(|&end| end <= self.reg_stack.len())?;
        let (code, constants, is_strict) = match self.protos.get(f.proto_id as usize) {
            Some(p) => (
                std::sync::Arc::clone(&p.code),
                std::sync::Arc::clone(&p.constants),
                p.is_strict,
            ),
            None => (
                std::sync::Arc::clone(&crate::bytecode::EMPTY_PROTO_CODE),
                std::sync::Arc::clone(&crate::bytecode::EMPTY_PROTO_CONSTANTS),
                false,
            ),
        };
        Some(FrameCursor {
            proto_id: f.proto_id,
            code,
            constants,
            is_strict,
            ip: f.ip,
            reg_base: f.reg_base,
            reg_end,
        })
    }

    /// Runs cooperative GC and stop-signal checks at loop back-edges and calls.
    #[inline]
    fn interp_safepoint(
        &mut self,
        safepoint_ticks: &mut u64,
        last_gc_tick: &mut u64,
        gc_interval: &mut u64,
    ) -> EcmaResult<()> {
        self.check_stop_signal()?;
        if self.heap.max_heap_bytes() > 0 && self.heap.live_bytes() >= self.heap.next_full_trigger()
        {
            self.gc_safepoint()?;
            *last_gc_tick = *safepoint_ticks;
            *gc_interval = 64;
        }
        let ticks = safepoint_ticks.wrapping_add(1);
        *safepoint_ticks = ticks;
        if (ticks & 63) == 0 {
            let max = self.heap.max_heap_bytes();
            if self.heap.should_stress_gc()
                || (self.heap.should_collect()
                    && ticks.saturating_sub(*last_gc_tick) >= *gc_interval)
            {
                let before_live = self.heap.live_bytes();
                self.gc_safepoint()?;
                let reclaimed = before_live.saturating_sub(self.heap.live_bytes());
                *last_gc_tick = ticks;
                if reclaimed < max / 16 {
                    *gc_interval = gc_interval.saturating_mul(2).min(4_096);
                } else {
                    *gc_interval = 64;
                }
            }
        }
        Ok(())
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

    #[inline(never)]
    fn exec_get_global_miss(
        &mut self,
        proto_id: u32,
        name_idx: u16,
        allow_missing_for_typeof: bool,
    ) -> EcmaResult<JsValue> {
        let p_idx = proto_id as usize;
        let n_idx = name_idx as usize;
        let epoch = self.heap.global_value_epoch;
        let (name_small, const_len) = self
            .protos
            .get(p_idx)
            .map(|p| {
                let name = p
                    .constants
                    .get(n_idx)
                    .and_then(|c| match c {
                        Constant::String(s) => Some(s.as_ref()),
                        Constant::Utf16String(_) | Constant::Number(_) | Constant::BigInt(_) => {
                            None
                        }
                    })
                    .unwrap_or("");
                (
                    crate::vm::ops::SmallKeyName::from_str(name),
                    p.constants.len(),
                )
            })
            .unwrap_or_else(|| (crate::vm::ops::SmallKeyName::from_str(""), 0));
        let name_str = name_small.as_str();
        let val = self.get_global_value(name_str, allow_missing_for_typeof)?;
        #[cfg(feature = "jit")]
        let var_cell = if self.current_realm.index() == 0 {
            self.global_var_cell_info(name_str)
        } else {
            None
        };
        #[cfg(not(feature = "jit"))]
        let var_cell: Option<()> = None;
        let is_plain = self.is_cacheable_plain_global(name_str);
        let cache_missing_typeof = allow_missing_for_typeof
            && self.current_realm.index() == 0
            && var_cell.is_none()
            && !is_plain
            && self.global_proto_chain_dynamic_link().is_none()
            && !self.cur_realm.globals.contains_key(name_str)
            && !self.has_property_str(self.cur_realm.global_this, name_str);
        if cache_missing_typeof
            && let Some(gt) = self.cur_realm.global_this.as_handle()
            && let Some(proto) = self.direct_proto_of_handle(gt)
        {
            self.mark_proto_chain_as_prototype(proto);
        }
        if var_cell.is_some() || is_plain || cache_missing_typeof {
            let struct_epoch = self.heap.global_struct_epoch;
            if self.proto_global_ic.len() <= p_idx {
                self.proto_global_ic.resize_with(p_idx + 1, Vec::new);
            }
            let min_len = const_len.max(n_idx + 1);
            let row = &mut self.proto_global_ic[p_idx];
            if row.len() < min_len {
                row.resize(min_len, crate::ic::GlobalIcSlot::EMPTY);
                #[cfg(feature = "jit")]
                if let Some(target) = self.jit_direct_targets.get_mut(p_idx) {
                    target.global_ics_ptr = row.as_ptr();
                    target.global_ics_len = row.len();
                }
            }
            let slot = &mut row[n_idx];
            #[cfg(feature = "jit")]
            if let Some(info) = var_cell {
                slot.lex_slot = u32::MAX;
                slot.lex_is_const = 0;
                slot.missing_typeof = 0;
                match info {
                    crate::vm::state::GlobalVarSlot::ArenaPtr(ptr, prop_slot, writable) => {
                        slot.var_cell_ptr = ptr;
                        slot.var_slot_idx = prop_slot;
                        slot.var_dict_idx = u32::MAX;
                        slot.var_writable = writable;
                    }
                    crate::vm::state::GlobalVarSlot::DictIdx(idx, writable) => {
                        slot.var_cell_ptr = std::ptr::null_mut();
                        slot.var_slot_idx = u32::MAX;
                        slot.var_dict_idx = idx;
                        slot.var_writable = writable;
                    }
                }
                slot.var_struct_epoch = struct_epoch;
                slot.e0.epoch = 0;
                slot.e1.epoch = 0;
                return Ok(val);
            }
            if is_plain {
                slot.missing_typeof = 0;
                if slot.e0.epoch == epoch {
                    slot.e0.value = val;
                } else if slot.e1.epoch == epoch {
                    slot.e1.value = val;
                } else {
                    slot.e1 = slot.e0;
                    slot.e0 = crate::vm::GlobalIcEntry { epoch, value: val };
                }
            } else if cache_missing_typeof {
                slot.lex_slot = u32::MAX;
                slot.lex_is_const = 0;
                slot.var_cell_ptr = std::ptr::null_mut();
                slot.var_slot_idx = u32::MAX;
                slot.var_dict_idx = u32::MAX;
                slot.var_writable = 0;
                slot.missing_typeof = 1;
                slot.var_struct_epoch = struct_epoch;
                slot.e0.epoch = 0;
                slot.e1.epoch = 0;
            }
        }
        Ok(val)
    }

    /// Records a writable own data property of realm 0's `globalThis` into
    /// `proto_global_ic[proto_id][name_idx]` when written via `globalThis.<name> = val`
    /// (`OpCode::SetPropIc` / `jit_set_prop`). Never clobbers a lexical (`let`/`const`) slot.
    #[cfg(feature = "jit")]
    pub(crate) fn record_global_this_set_ic(
        &mut self,
        proto_id: u32,
        name_idx: u16,
        obj_bits: u64,
        name: &str,
    ) {
        if self.current_realm.index() != 0
            || self.proxy_global_this().is_some()
            || obj_bits != self.cur_realm.global_this.to_bits()
        {
            return;
        }
        let Some(info) = self.global_var_cell_info(name) else {
            return;
        };
        let p_idx = proto_id as usize;
        let n_idx = name_idx as usize;
        let struct_epoch = self.heap.global_struct_epoch;
        if self.proto_global_ic.len() <= p_idx {
            self.proto_global_ic.resize_with(p_idx + 1, Vec::new);
        }
        let const_len = self
            .protos
            .get(p_idx)
            .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
        let row = &mut self.proto_global_ic[p_idx];
        if row.len() < const_len {
            row.resize(const_len, crate::ic::GlobalIcSlot::EMPTY);
            if let Some(target) = self.jit_direct_targets.get_mut(p_idx) {
                target.global_ics_ptr = row.as_ptr();
                target.global_ics_len = row.len();
            }
        }
        if let Some(slot) = row.get_mut(n_idx)
            && slot.lex_slot == u32::MAX
        {
            match info {
                crate::vm::state::GlobalVarSlot::ArenaPtr(ptr, prop_slot, writable) => {
                    slot.var_cell_ptr = ptr;
                    slot.var_slot_idx = prop_slot;
                    slot.var_dict_idx = u32::MAX;
                    slot.var_writable = writable;
                }
                crate::vm::state::GlobalVarSlot::DictIdx(idx, writable) => {
                    slot.var_cell_ptr = std::ptr::null_mut();
                    slot.var_slot_idx = u32::MAX;
                    slot.var_dict_idx = idx;
                    slot.var_writable = writable;
                }
            }
            slot.missing_typeof = 0;
            slot.var_struct_epoch = struct_epoch;
            slot.e0.epoch = 0;
            slot.e1.epoch = 0;
        }
    }

    #[inline(never)]
    fn exec_set_global_fast(
        &mut self,
        proto_id: u32,
        name_idx: u16,
        val: JsValue,
        is_strict: bool,
        is_top_level: bool,
    ) -> EcmaResult<()> {
        let name_owned = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.constants.get(name_idx as usize))
            .and_then(|c| match c {
                Constant::String(s) => Some(s.as_ref()),
                Constant::Utf16String(_) | Constant::Number(_) | Constant::BigInt(_) => None,
            })
            .unwrap_or("")
            .to_owned();
        self.set_global_value(&name_owned, val, is_strict, is_top_level)
    }

    #[inline(never)]
    fn exec_get_prop_ic_proxy(
        &mut self,
        proto_id: u32,
        name_idx: u16,
        h: Handle,
        receiver: JsValue,
    ) -> EcmaResult<JsValue> {
        let key_h = self.get_or_alloc_const_string(proto_id, u32::from(name_idx))?;
        crate::builtins::proxy_get_with_handle(self, h, key_h, receiver)
    }

    #[inline(never)]
    fn exec_set_prop_ic_proxy(
        &mut self,
        proto_id: u32,
        name_idx: u16,
        h: Handle,
        v: JsValue,
        receiver: JsValue,
    ) -> EcmaResult<()> {
        let key_h = self.get_or_alloc_const_string(proto_id, u32::from(name_idx))?;
        let ok = crate::builtins::proxy_set_with_handle(self, h, key_h, v, receiver)?;
        if !ok && self.is_current_frame_strict() {
            return Err(EcmaError::TypeError(
                "'set' on proxy: trap returned falsish".into(),
            ));
        }
        Ok(())
    }

    #[inline(never)]
    fn run_frame_loop_inner(&mut self, entry_idx: usize) -> EcmaResult<FrameExit> {
        if self.heap.should_stress_gc() {
            self.gc_safepoint()?;
        }
        let mut safepoint_ticks: u64 = 0;
        let mut last_gc_tick: u64 = 0;
        let mut gc_interval: u64 = 64;
        let mut frame_idx = entry_idx;
        let Some(FrameCursor {
            mut proto_id,
            mut code,
            mut constants,
            mut is_strict,
            mut ip,
            mut reg_base,
            mut reg_end,
        }) = self.frame_cursor(frame_idx)
        else {
            return Ok(FrameExit::Return(JsValue::undefined()));
        };

        macro_rules! load_cursor {
            ($idx:expr, $on_none:expr) => {
                match self.frame_cursor($idx) {
                    Some(c) => {
                        FrameCursor {
                            proto_id,
                            code,
                            constants,
                            is_strict,
                            ip,
                            reg_base,
                            reg_end,
                        } = c;
                    }
                    None => $on_none,
                }
            };
        }
        macro_rules! regs_ref {
            () => {
                &self.reg_stack[reg_base..reg_end]
            };
        }
        macro_rules! regs_mut {
            () => {
                &mut self.reg_stack[reg_base..reg_end]
            };
        }
        macro_rules! sync_reg_bounds {
            () => {
                if reg_end > self.reg_stack.len() {
                    load_cursor!(
                        frame_idx,
                        return Ok(FrameExit::Return(JsValue::undefined()))
                    );
                }
            };
        }
        macro_rules! finish_return {
            ($disp:lifetime, $val:expr) => {{
                let val = $val;
                if frame_idx > entry_idx {
                    frame_idx = self.flat_return(frame_idx, val);
                    load_cursor!(frame_idx, return Ok(FrameExit::Return(val)));
                    continue $disp;
                }
                return Ok(FrameExit::Return(val));
            }};
        }
        macro_rules! fallback_exec_one {
            ($disp:lifetime, $step:lifetime, $op:expr) => {{
                self.frames[frame_idx].ip = ip;
                let r = self.exec_one(frame_idx, proto_id, $op);
                ip = self.frames[frame_idx].ip;
                sync_reg_bounds!();
                match r {
                    Ok(None) => continue $disp,
                    Ok(Some(FrameExit::Return(val))) => finish_return!($disp, val),
                    Ok(Some(exit)) => {
                        if frame_idx > entry_idx {
                            break $step EcmaError::TypeError(
                                "Cannot suspend a frame entered by a plain call".into(),
                            );
                        }
                        return Ok(exit);
                    }
                    Err(err) => break $step err,
                }
            }};
        }

        'dispatch: loop {
            let op = if let Some(&op) = code.get(ip) {
                op
            } else {
                if frame_idx == entry_idx {
                    return Ok(FrameExit::Return(JsValue::undefined()));
                }
                frame_idx = self.flat_return(frame_idx, JsValue::undefined());
                load_cursor!(
                    frame_idx,
                    return Ok(FrameExit::Return(JsValue::undefined()))
                );
                continue 'dispatch;
            };
            let cur_ip = ip;
            ip += 1;

            let err: EcmaError = 'step: {
                match op {
                    OpCode::Nop => continue 'dispatch,
                    OpCode::LoadSmi { dst, val } => {
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = JsValue::from_int(val);
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoadUndef { dst } => {
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = JsValue::undefined();
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoadNull { dst } => {
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = JsValue::null();
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoadBool { dst, val } => {
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = JsValue::from_bool(val);
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoadThis { dst } => {
                        let t = self.frames[frame_idx].this_val;
                        if t.is_empty() {
                            break 'step EcmaError::ReferenceError(
                                "Must call super constructor in derived class before accessing 'this' or returning from derived constructor".into(),
                            );
                        }
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = t;
                        }
                        continue 'dispatch;
                    }
                    OpCode::Move { dst, src } => {
                        let regs = regs_mut!();
                        let v = regs
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let Some(slot) = regs.get_mut(dst as usize) {
                            *slot = v;
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoadConst { dst, idx } => match constants.get(idx as usize) {
                        Some(Constant::Number(n)) => {
                            let val = JsValue::from_f64(*n);
                            if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                                *slot = val;
                            }
                            continue 'dispatch;
                        }
                        Some(
                            Constant::String(_) | Constant::Utf16String(_) | Constant::BigInt(_),
                        ) => {
                            self.frames[frame_idx].ip = ip;
                            match self.get_or_alloc_const_string(proto_id, u32::from(idx)) {
                                Ok(h) => {
                                    if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                                        *slot = JsValue::from_handle(h);
                                    }
                                    continue 'dispatch;
                                }
                                Err(err) => break 'step err,
                            }
                        }
                        None => {
                            if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                                *slot = JsValue::undefined();
                            }
                            continue 'dispatch;
                        }
                    },
                    OpCode::GetGlobal { dst, name_idx } => {
                        let p_idx = proto_id as usize;
                        let n_idx = name_idx as usize;
                        let allow_missing_for_typeof = matches!(
                            code.get(ip),
                            Some(OpCode::Typeof { src, .. }) if *src == dst
                        );
                        let epoch = self.heap.global_value_epoch;
                        let struct_epoch = self.heap.global_struct_epoch;
                        let realm_idx = self.current_realm.index();
                        let cached = self
                            .proto_global_ic
                            .get(p_idx)
                            .and_then(|row| row.get(n_idx))
                            .and_then(|s| {
                                if allow_missing_for_typeof
                                    && realm_idx == 0
                                    && struct_epoch != 0
                                    && s.var_struct_epoch == struct_epoch
                                    && s.missing_typeof != 0
                                {
                                    Some(JsValue::undefined())
                                } else if s.e0.epoch == epoch {
                                    Some(s.e0.value)
                                } else if s.e1.epoch == epoch {
                                    Some(s.e1.value)
                                } else {
                                    None
                                }
                            });
                        let val = if let Some(v) = cached {
                            #[cfg(feature = "ic-check")]
                            self.ic_check_verify_global_const(
                                proto_id,
                                u32::from(name_idx),
                                v,
                                "GetGlobal",
                                "interp_global_ic",
                            );
                            v
                        } else {
                            self.frames[frame_idx].ip = ip;
                            match self.exec_get_global_miss(
                                proto_id,
                                name_idx,
                                allow_missing_for_typeof,
                            ) {
                                Ok(v) => v,
                                Err(err) => break 'step err,
                            }
                        };
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = val;
                        }
                        continue 'dispatch;
                    }
                    OpCode::SetGlobal { name_idx, src } => {
                        if self.frames.has_with(frame_idx) {
                            fallback_exec_one!('dispatch, 'step, op);
                        }
                        let val = regs_ref!()
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        self.frames[frame_idx].ip = ip;
                        if let Err(err) = self.exec_set_global_fast(
                            proto_id,
                            name_idx,
                            val,
                            is_strict,
                            frame_idx == 0,
                        ) {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::GetPropIc {
                        dst,
                        obj,
                        name_idx,
                        ic_idx,
                    } => {
                        let receiver = regs_ref!()
                            .get(obj as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        #[cfg(not(feature = "ic-check"))]
                        let fast_val = if let Some(handle) = receiver.as_handle()
                            && handle.kind() == HeapKind::Object
                            && !self.heap.is_host_collection(handle)
                            && let Some(o) = self.heap.obj(handle)
                            && !o.is_dict()
                            && !o.shape().has_accessor()
                            && let Some(slot) = self
                                .protos
                                .get(proto_id as usize)
                                .and_then(|p| p.ic_slot(ic_idx as usize))
                                .and_then(|ic| match ic {
                                    crate::ic::IcSlot::MonoOwn(entry) => {
                                        (entry.shape == o.shape()).then_some(entry.slot)
                                    }
                                    crate::ic::IcSlot::Full(full) => full.lookup(o.shape()),
                                    crate::ic::IcSlot::Empty => None,
                                })
                            && let Some(val) = self.heap.get_object_slot(handle, slot)
                        {
                            self.stats.ic_hits += 1;
                            Some(val)
                        } else {
                            self.try_get_prop_ic_fast(receiver, proto_id, ic_idx)
                        };
                        #[cfg(feature = "ic-check")]
                        let fast_val = self.try_get_prop_ic_fast(receiver, proto_id, ic_idx);
                        if let Some(val) = fast_val {
                            #[cfg(feature = "ic-check")]
                            self.ic_check_verify_prop_const(
                                receiver,
                                proto_id,
                                u32::from(name_idx),
                                ic_idx,
                                val,
                                "GetPropIc",
                                "interp_fast_ic",
                            );
                            if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                                *slot = val;
                            }
                            continue 'dispatch;
                        }
                        if let Some(h) = receiver.as_handle()
                            && h.kind() == HeapKind::Proxy
                        {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_get_prop_ic_proxy(proto_id, name_idx, h, receiver);
                            ip = self.frames[frame_idx].ip;
                            sync_reg_bounds!();
                            match r {
                                Ok(val) => {
                                    if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                                        *slot = val;
                                    }
                                    continue 'dispatch;
                                }
                                Err(err) => break 'step err,
                            }
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::SetPropIc {
                        obj,
                        name_idx,
                        val,
                        ic_idx,
                    } => {
                        let (receiver, v) = {
                            let regs = regs_ref!();
                            (
                                regs.get(obj as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                                regs.get(val as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                            )
                        };
                        #[cfg(not(feature = "ic-check"))]
                        let fast_ok = if let Some(handle) = receiver.as_handle()
                            && handle.kind() == HeapKind::Object
                            && !self.heap.is_host_collection(handle)
                            && let Some((shape, is_prototype)) =
                                self.heap.obj(handle).and_then(|o| {
                                    (!o.is_dict() && o.shape().is_plain() && !o.frozen())
                                        .then_some((o.shape(), o.is_prototype()))
                                })
                            && let Some(crate::ic::IcSlot::MonoOwn(entry)) = self
                                .protos
                                .get(proto_id as usize)
                                .and_then(|p| p.ic_slot(ic_idx as usize))
                            && entry.shape == shape
                            && self.heap.set_object_slot_in_place(handle, entry.slot, v)
                        {
                            if is_prototype {
                                self.on_proto_mutated(handle);
                            }
                            self.stats.ic_hits += 1;
                            true
                        } else {
                            self.try_set_prop_ic_fast(receiver, v, proto_id, ic_idx)
                        };
                        #[cfg(feature = "ic-check")]
                        let fast_ok = self.try_set_prop_ic_fast(receiver, v, proto_id, ic_idx);
                        if fast_ok {
                            continue 'dispatch;
                        }
                        if let Some(h) = receiver.as_handle()
                            && h.kind() == HeapKind::Proxy
                        {
                            self.frames[frame_idx].ip = ip;
                            let r = self.exec_set_prop_ic_proxy(proto_id, name_idx, h, v, receiver);
                            ip = self.frames[frame_idx].ip;
                            sync_reg_bounds!();
                            match r {
                                Ok(()) => continue 'dispatch,
                                Err(err) => break 'step err,
                            }
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::DefineOwnPropIc { .. } => fallback_exec_one!('dispatch, 'step, op),
                    OpCode::GetIndex { dst, obj, key } => {
                        let (o, k) = {
                            let regs = regs_ref!();
                            (
                                regs.get(obj as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                                regs.get(key as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                            )
                        };
                        self.record_index_fb(proto_id, cur_ip, o);
                        if let Some(oh) = o.as_handle()
                            && oh.kind() == HeapKind::Array
                            && !(self.array_props_len > 0 && self.array_props.contains_key(&oh))
                            && let Some(idx_i32) = k.as_int()
                            && idx_i32 >= 0
                            && let Some(a) = self.heap.array(oh)
                            && let Some(slot) = a.get(idx_i32 as usize)
                            && !slot.is_empty()
                        {
                            let val = *slot;
                            if let Some(dst_slot) = regs_mut!().get_mut(dst as usize) {
                                *dst_slot = val;
                            }
                            continue 'dispatch;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = self.get_index(o, k);
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        match r {
                            Ok(v) => {
                                if let Some(dst_slot) = regs_mut!().get_mut(dst as usize) {
                                    *dst_slot = v;
                                }
                                continue 'dispatch;
                            }
                            Err(err) => break 'step err,
                        }
                    }
                    OpCode::DefineOwnIndex { obj, key, val } => {
                        let (o, k, v) = {
                            let regs = regs_ref!();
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
                        };
                        if let Err(err) = self.define_own_index(o, k, v) {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::SetIndex { obj, key, val } => {
                        let (o, k, v) = {
                            let regs = regs_ref!();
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
                        };
                        self.record_index_fb(proto_id, cur_ip, o);
                        if let Some(oh) = o.as_handle()
                            && oh.kind() == HeapKind::Array
                            && !(self.array_props_len > 0 && self.array_props.contains_key(&oh))
                            && self.effective_builtin_proto(oh, self.cur_realm.array_proto)
                                == self.cur_realm.array_proto
                            && let Some(idx_i32) = k.as_int()
                            && idx_i32 >= 0
                            && let Some(mut a) = self.heap.array_mut(oh)
                            && let Some(slot) = a.get_mut(idx_i32 as usize)
                            && !slot.is_empty()
                        {
                            *slot = v;
                            continue 'dispatch;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = if is_strict {
                            self.set_index_strict(o, k, v)
                        } else {
                            self.set_index(o, k, v)
                        };
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        if let Err(err) = r {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                        let regs = regs_mut!();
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
                            continue 'dispatch;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_add_prim(frame_idx, dst, a, b);
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        if let Err(err) = r {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::IncLocal { dst } => {
                        let regs = regs_mut!();
                        let v = regs
                            .get(dst as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let Some(i) = v.as_int() {
                            let res = match i.checked_add(1) {
                                Some(n) => JsValue::from_int(n),
                                None => JsValue::from_f64(f64::from(i) + 1.0),
                            };
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = res;
                            }
                            continue 'dispatch;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_inc_local(frame_idx, dst);
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        if let Err(err) = r {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::DecLocal { dst } => {
                        let regs = regs_mut!();
                        let v = regs
                            .get(dst as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let Some(i) = v.as_int() {
                            let res = match i.checked_sub(1) {
                                Some(n) => JsValue::from_int(n),
                                None => JsValue::from_f64(f64::from(i) - 1.0),
                            };
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = res;
                            }
                            continue 'dispatch;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_dec_local(frame_idx, dst);
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        if let Err(err) = r {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::ToNumeric { dst, src } => {
                        let regs = regs_mut!();
                        let v = regs
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if v.is_number() || is_bigint_value(v) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = v;
                            }
                            continue 'dispatch;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_to_numeric(frame_idx, dst, src);
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        if let Err(err) = r {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::Sub { dst, a, b } => {
                        let regs = regs_mut!();
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            let res = match ia.checked_sub(ib) {
                                Some(diff) => JsValue::from_int(diff),
                                None => JsValue::from_f64(f64::from(ia) - f64::from(ib)),
                            };
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = res;
                            }
                            continue 'dispatch;
                        }
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = Self::number_to_value(x - y);
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Mul { dst, a, b } => {
                        let regs = regs_mut!();
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int())
                            && (ia != 0 || ib >= 0)
                            && (ib != 0 || ia >= 0)
                            && let Some(prod) = ia.checked_mul(ib)
                        {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = JsValue::from_int(prod);
                            }
                            continue 'dispatch;
                        }
                        if let (Some(x), Some(y)) = (va.as_number(), vb.as_number()) {
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = Self::number_to_value(x * y);
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Div { dst, a, b } => {
                        let regs = regs_mut!();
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
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Mod { dst, a, b } => {
                        let regs = regs_mut!();
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            if ib > 0 && ia >= 0 {
                                if let Some(slot) = regs.get_mut(dst as usize) {
                                    *slot = JsValue::from_int(ia % ib);
                                }
                                continue 'dispatch;
                            }
                            if ib != 0 && !(ia == i32::MIN && ib == -1) {
                                let r = ia % ib;
                                let res = if r == 0 && ia < 0 {
                                    JsValue::from_f64(-0.0)
                                } else {
                                    JsValue::from_int(r)
                                };
                                if let Some(slot) = regs.get_mut(dst as usize) {
                                    *slot = res;
                                }
                                continue 'dispatch;
                            }
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::BitOr { dst, a, b } => {
                        let regs = regs_mut!();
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
                                *slot = JsValue::from_int(ia | ib);
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::BitAnd { dst, a, b } => {
                        let regs = regs_mut!();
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
                                *slot = JsValue::from_int(ia & ib);
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::BitXor { dst, a, b } => {
                        let regs = regs_mut!();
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
                                *slot = JsValue::from_int(ia ^ ib);
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Shl { dst, a, b } => {
                        let regs = regs_mut!();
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
                                *slot = JsValue::from_int(ia.wrapping_shl((ib as u32) & 31));
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Shr { dst, a, b } => {
                        let regs = regs_mut!();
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
                                *slot = JsValue::from_int(ia.wrapping_shr((ib as u32) & 31));
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::UShr { dst, a, b } => {
                        let regs = regs_mut!();
                        let va = regs
                            .get(a as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let vb = regs
                            .get(b as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            let u = (ia as u32).wrapping_shr((ib as u32) & 31);
                            let res = if u <= i32::MAX as u32 {
                                JsValue::from_int(u as i32)
                            } else {
                                JsValue::from_f64(f64::from(u))
                            };
                            if let Some(slot) = regs.get_mut(dst as usize) {
                                *slot = res;
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                        let regs = regs_mut!();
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
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::LtEq { dst, a, b } => {
                        let regs = regs_mut!();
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
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::Gt { dst, a, b } => {
                        let regs = regs_mut!();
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
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::GtEq { dst, a, b } => {
                        let regs = regs_mut!();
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
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::StrictEq { dst, a, b } => {
                        let (va, vb) = {
                            let regs = regs_ref!();
                            (
                                regs.get(a as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                                regs.get(b as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                            )
                        };
                        let eq = if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            ia == ib
                        } else {
                            self.strict_eq(va, vb)
                        };
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = JsValue::from_bool(eq);
                        }
                        continue 'dispatch;
                    }
                    OpCode::StrictNe { dst, a, b } => {
                        let (va, vb) = {
                            let regs = regs_ref!();
                            (
                                regs.get(a as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                                regs.get(b as usize)
                                    .copied()
                                    .unwrap_or_else(JsValue::undefined),
                            )
                        };
                        let eq = if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                            ia == ib
                        } else {
                            self.strict_eq(va, vb)
                        };
                        if let Some(slot) = regs_mut!().get_mut(dst as usize) {
                            *slot = JsValue::from_bool(!eq);
                        }
                        continue 'dispatch;
                    }
                    OpCode::Jump { target } => {
                        let t = target as usize;
                        if t <= cur_ip {
                            if let Err(err) = self.consume_fuel() {
                                break 'step err;
                            }
                            if let Err(err) = self.interp_safepoint(
                                &mut safepoint_ticks,
                                &mut last_gc_tick,
                                &mut gc_interval,
                            ) {
                                break 'step err;
                            }
                        }
                        ip = t;
                        continue 'dispatch;
                    }
                    OpCode::JumpIfFalse { cond, target } => {
                        let val = regs_ref!()
                            .get(cond as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if !self.is_truthy(val) || self.is_html_dda_value(val) {
                            let t = target as usize;
                            if t <= cur_ip {
                                if let Err(err) = self.consume_fuel() {
                                    break 'step err;
                                }
                                if let Err(err) = self.interp_safepoint(
                                    &mut safepoint_ticks,
                                    &mut last_gc_tick,
                                    &mut gc_interval,
                                ) {
                                    break 'step err;
                                }
                            }
                            ip = t;
                        }
                        continue 'dispatch;
                    }
                    OpCode::JumpIfTrue { cond, target } => {
                        let val = regs_ref!()
                            .get(cond as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if self.is_truthy(val) && !self.is_html_dda_value(val) {
                            let t = target as usize;
                            if t <= cur_ip {
                                if let Err(err) = self.consume_fuel() {
                                    break 'step err;
                                }
                                if let Err(err) = self.interp_safepoint(
                                    &mut safepoint_ticks,
                                    &mut last_gc_tick,
                                    &mut gc_interval,
                                ) {
                                    break 'step err;
                                }
                            }
                            ip = t;
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoopBack { target } => {
                        if let Err(err) = self.consume_fuel() {
                            break 'step err;
                        }
                        if let Err(err) = self.interp_safepoint(
                            &mut safepoint_ticks,
                            &mut last_gc_tick,
                            &mut gc_interval,
                        ) {
                            break 'step err;
                        }
                        #[cfg(feature = "jit")]
                        self.poll_bg_compilations();
                        #[cfg(feature = "jit")]
                        let is_hot = {
                            let (hotness, code_len_p, worthwhile) = self
                                .protos
                                .get_mut(proto_id as usize)
                                .map_or((0, 0, false), |p| {
                                    p.hotness = p.hotness.saturating_add(1);
                                    (
                                        p.hotness,
                                        p.code.len(),
                                        (p.call_flags & crate::bytecode::CALL_FLAG_BENEFITS_TIER2)
                                            != 0,
                                    )
                                });
                            let evictions = self
                                .jit_table
                                .get(proto_id as usize)
                                .and_then(|e| e.as_ref())
                                .map_or(0, |e| e.eviction_count);
                            let osr_thresh = if self.baseline_threshold == u32::MAX {
                                self.effective_jit_threshold(code_len_p, true, evictions)
                            } else if self.sync_jit && self.hot_threshold < 1_000_000 {
                                self.effective_baseline_threshold(code_len_p, evictions)
                            } else {
                                self.effective_baseline_threshold(code_len_p, evictions)
                                    .max(self.hot_threshold)
                            };
                            (worthwhile || self.sync_jit || self.baseline_threshold == u32::MAX)
                                && hotness >= osr_thresh
                                && !matches!(
                                    self.jit_table.get(proto_id as usize),
                                    Some(Some(e)) if e.disabled
                                )
                        };
                        #[cfg(not(feature = "jit"))]
                        let is_hot = self.maybe_promote_tier1(proto_id);
                        if let Some(p) = self.protos.get(proto_id as usize)
                            && !std::sync::Arc::ptr_eq(&code, &p.code)
                        {
                            code = std::sync::Arc::clone(&p.code);
                        }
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
                                    finish_return!('dispatch, val);
                                }
                                crate::vm::exec_helpers::OsrOutcome::Error(err) => {
                                    break 'step err;
                                }
                                crate::vm::exec_helpers::OsrOutcome::Deopt => {
                                    ip = self.frames[frame_idx].ip;
                                    sync_reg_bounds!();
                                    continue 'dispatch;
                                }
                                crate::vm::exec_helpers::OsrOutcome::Skip => {
                                    ip = target as usize;
                                    continue 'dispatch;
                                }
                            }
                        }
                        #[cfg(not(feature = "jit"))]
                        {
                            let _ = is_hot;
                            ip = target as usize;
                            continue 'dispatch;
                        }
                    }
                    OpCode::Return { src } => {
                        let val = regs_ref!()
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        if val.is_undefined() && self.frames[frame_idx].is_derived_ctor() {
                            if self.frames[frame_idx].this_val.is_empty() {
                                let err = EcmaError::ReferenceError(
                                    "Must call super constructor in derived class before accessing 'this' or returning from derived constructor".into(),
                                );
                                if let Some(caller_realm) =
                                    self.frames.extras(frame_idx).and_then(|e| e.caller_realm)
                                {
                                    let prev = self.switch_realm(caller_realm);
                                    self.materialize_pending_error_in_current_realm(&err);
                                    self.switch_realm(prev);
                                }
                                break 'step err;
                            }
                            finish_return!('dispatch, self.frames[frame_idx].this_val);
                        }
                        finish_return!('dispatch, val);
                    }
                    OpCode::Call { .. }
                    | OpCode::CallMethod { .. }
                    | OpCode::CallSpread { .. }
                    | OpCode::CallMethodSpread { .. } => {
                        if let Err(err) = self.interp_safepoint(
                            &mut safepoint_ticks,
                            &mut last_gc_tick,
                            &mut gc_interval,
                        ) {
                            break 'step err;
                        }
                        self.frames[frame_idx].ip = ip;
                        match self.try_flat_call(frame_idx, op) {
                            Ok(FlatCall::Pushed(callee_idx)) => {
                                frame_idx = callee_idx;
                                load_cursor!(
                                    frame_idx,
                                    return Ok(FrameExit::Return(JsValue::undefined()))
                                );
                                continue 'dispatch;
                            }
                            #[cfg(feature = "jit")]
                            Ok(FlatCall::Done) => {
                                ip = self.frames[frame_idx].ip;
                                sync_reg_bounds!();
                                continue 'dispatch;
                            }
                            Ok(FlatCall::Fallback) => {
                                let r = self.exec_call_op(frame_idx, op);
                                ip = self.frames[frame_idx].ip;
                                sync_reg_bounds!();
                                if let Err(err) = r {
                                    break 'step err;
                                }
                                continue 'dispatch;
                            }
                            Err(err) => break 'step err,
                        }
                    }
                    OpCode::DirectCall { .. }
                    | OpCode::SuperCall { .. }
                    | OpCode::New { .. }
                    | OpCode::DirectCallSpread { .. }
                    | OpCode::SuperCallSpread { .. }
                    | OpCode::SuperCallForward { .. }
                    | OpCode::NewSpread { .. } => {
                        if let Err(err) = self.interp_safepoint(
                            &mut safepoint_ticks,
                            &mut last_gc_tick,
                            &mut gc_interval,
                        ) {
                            break 'step err;
                        }
                        self.frames[frame_idx].ip = ip;
                        let r = self.exec_call_op(frame_idx, op);
                        ip = self.frames[frame_idx].ip;
                        sync_reg_bounds!();
                        if let Err(err) = r {
                            break 'step err;
                        }
                        continue 'dispatch;
                    }
                    OpCode::LoadCtx { dst, depth, slot } => {
                        let ctx = self
                            .heap
                            .context_at(self.frames[frame_idx].context(), depth);
                        if let Some(v) = ctx.and_then(|c| self.heap.context_slot(c, slot)) {
                            let v = if v.is_empty() {
                                JsValue::undefined()
                            } else {
                                v
                            };
                            if let Some(s) = regs_mut!().get_mut(dst as usize) {
                                *s = v;
                            }
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    OpCode::StoreCtx { depth, slot, src } => {
                        let v = regs_ref!()
                            .get(src as usize)
                            .copied()
                            .unwrap_or_else(JsValue::undefined);
                        let ctx = self
                            .heap
                            .context_at(self.frames[frame_idx].context(), depth);
                        if ctx.is_some_and(|c| self.heap.set_context_slot(c, slot, v)) {
                            continue 'dispatch;
                        }
                        fallback_exec_one!('dispatch, 'step, op);
                    }
                    _ => fallback_exec_one!('dispatch, 'step, op),
                }
            };
            self.frames[frame_idx].ip = ip;
            self.record_error_frames_if_needed(&err);
            frame_idx = self.unwind_to_handler(entry_idx, frame_idx, &err)?;
            load_cursor!(frame_idx, return Err(err));
        }
    }

    /// Finds a handler for `err`, popping flat child frames down to `entry_idx`.
    ///
    /// Returns the frame index that resumes at its handler. Returns `err` when
    /// no frame up to and including `entry_idx` handles it.
    #[inline(never)]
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
            let switches_realm = self
                .frames
                .extras(frame_idx)
                .is_some_and(|e| e.caller_realm.is_some());
            if switches_realm {
                self.materialize_pending_error_in_current_realm(err);
            }
            let _ = self.pop_frame();
            frame_idx -= 1;
        }
    }

    fn get_template_object(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        idx: u16,
    ) -> EcmaResult<JsValue> {
        let Some(site) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.template_sites.get(idx as usize))
            .cloned()
        else {
            return Err(EcmaError::TypeError("Invalid template site index".into()));
        };
        let eval_id = self.frame_eval_id(frame_idx);
        if let Some(&cached) = self
            .eval_templates
            .get(&eval_id)
            .and_then(|sites| sites.get(&site.site_id))
        {
            return Ok(JsValue::from_handle(cached));
        }
        let mark = self.save_roots();
        let res = (|| -> EcmaResult<JsValue> {
            let mut cooked_elems = Vec::with_capacity(site.cooked.len());
            for s in site.cooked {
                let v = match s {
                    Some(s) => {
                        let v = self.heap.alloc_string(s)?;
                        self.push_root(v);
                        v
                    }
                    None => JsValue::undefined(),
                };
                cooked_elems.push(v);
            }
            let cooked_len = cooked_elems.len();
            let cooked_h = self.heap.alloc_array(cooked_elems.clone())?;
            self.push_root(JsValue::from_handle(cooked_h));

            let mut raw_elems = Vec::with_capacity(site.raw.len());
            for s in site.raw {
                let v = self.heap.alloc_string(s)?;
                self.push_root(v);
                raw_elems.push(v);
            }
            let raw_len = raw_elems.len();
            let raw_h = self.heap.alloc_array(raw_elems.clone())?;
            self.push_root(JsValue::from_handle(raw_h));

            let ro_elem = crate::property::PropertyDescriptor::data(
                crate::property::PropertyAttributes::new(false, true, false),
            );
            let ro_hidden = crate::property::PropertyDescriptor::data(
                crate::property::PropertyAttributes::new(false, false, false),
            );

            let raw_bag = self.resolve_prop_target(raw_h)?;
            for (i, val) in raw_elems.into_iter().enumerate() {
                let _ = self.heap.define_property(
                    raw_bag,
                    &i.to_string(),
                    val,
                    ro_elem,
                    &mut self.shapes,
                )?;
            }
            let _ = self.heap.define_property(
                raw_bag,
                "length",
                Self::number_to_value(raw_len as f64),
                ro_hidden,
                &mut self.shapes,
            )?;
            self.heap.freeze_object(raw_bag, &mut self.shapes)?;

            let bag = self.resolve_prop_target(cooked_h)?;
            for (i, val) in cooked_elems.into_iter().enumerate() {
                let _ = self.heap.define_property(
                    bag,
                    &i.to_string(),
                    val,
                    ro_elem,
                    &mut self.shapes,
                )?;
            }
            let _ = self.heap.define_property(
                bag,
                "length",
                Self::number_to_value(cooked_len as f64),
                ro_hidden,
                &mut self.shapes,
            )?;
            let _ = self.heap.define_property(
                bag,
                "raw",
                JsValue::from_handle(raw_h),
                ro_hidden,
                &mut self.shapes,
            )?;
            self.heap.freeze_object(bag, &mut self.shapes)?;
            self.eval_templates
                .entry(eval_id)
                .or_default()
                .insert(site.site_id, cooked_h);
            self.young_template_handles.push(cooked_h);
            Ok(JsValue::from_handle(cooked_h))
        })();
        self.restore_roots(mark);
        res
    }

    /// Materializes a catchable error object in the active realm before switching back to a caller.
    #[inline]
    pub(crate) fn materialize_pending_error_in_current_realm(&mut self, err: &EcmaError) {
        if self.pending_exception.is_none()
            && matches!(
                err,
                EcmaError::TypeError(_)
                    | EcmaError::ReferenceError(_)
                    | EcmaError::RangeError(_)
                    | EcmaError::SyntaxError(_)
                    | EcmaError::Host { .. }
            )
            && let Ok(val) = self.error_to_js_value(err)
        {
            self.pending_exception = Some(val);
        }
    }

    pub(crate) fn error_to_js_value(&mut self, err: &EcmaError) -> EcmaResult<JsValue> {
        if let Some(val) = self.pending_exception.take()
            && matches!(
                err,
                EcmaError::Thrown(_)
                    | EcmaError::TypeError(_)
                    | EcmaError::ReferenceError(_)
                    | EcmaError::RangeError(_)
                    | EcmaError::SyntaxError(_)
                    | EcmaError::Host { .. }
            )
        {
            self.pending_error_frames = PendingErrorFrames::None;
            return Ok(val);
        }
        match err {
            EcmaError::Thrown(m) => {
                self.pending_error_frames = PendingErrorFrames::None;
                self.heap.alloc_string(m.clone())
            }
            EcmaError::TypeError(m) => {
                crate::builtins::alloc_error_object_from_vm_error(self, "TypeError", m)
            }
            EcmaError::ReferenceError(m) => {
                crate::builtins::alloc_error_object_from_vm_error(self, "ReferenceError", m)
            }
            EcmaError::RangeError(m) => {
                crate::builtins::alloc_error_object_from_vm_error(self, "RangeError", m)
            }
            EcmaError::SyntaxError(m) => {
                crate::builtins::alloc_error_object_from_vm_error(self, "SyntaxError", m)
            }
            EcmaError::Host { name, message } => self.host_error_to_js_value(name, message),
            other => {
                self.pending_error_frames = PendingErrorFrames::None;
                self.heap.alloc_string(other.to_string())
            }
        }
    }

    pub(super) const GEN_RETURN_SENTINEL: &'static str = "\0__ecmar_gen_return__";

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
            let snapshot = match self.heap.generator_mut(gen_h) {
                Some(g) => match g.state {
                    GeneratorState::Executing => {
                        return Err(EcmaError::TypeError("Generator is already running".into()));
                    }
                    GeneratorState::SuspendedYield
                        if g.try_stack.iter().any(|&(_, _, ft, _, _)| ft != u32::MAX) =>
                    {
                        g.state = GeneratorState::Executing;
                        g.clone()
                    }
                    _ => {
                        let is_async = g.is_async;
                        let old_regs = g.regs.len();
                        g.state = GeneratorState::Completed;
                        g.regs.clear();
                        g.context = None;
                        g.try_stack.clear();
                        g.with_stack.clear();
                        g.pending_throws.clear();
                        self.heap.account_generator_regs_delta(old_regs, 0);
                        let res = crate::builtins::make_iter_result(self, return_val, true)?;
                        if is_async {
                            let p = self.heap.alloc_promise()?;
                            self.fulfill_promise_plain(p, res);
                            return Ok(JsValue::from_handle(p));
                        }
                        return Ok(res);
                    }
                },
                _ => return Err(EcmaError::TypeError("Expected Generator receiver".into())),
            };

            let frame_reg_count = self
                .protos
                .get(snapshot.proto_id as usize)
                .map_or(snapshot.regs.len(), |p| usize::from(p.reg_count))
                .max(snapshot.regs.len());
            let mut frame = Frame::new(snapshot.proto_id, 0, frame_reg_count, snapshot.this_val);
            frame.ip = snapshot.ip;
            frame.set_context(snapshot.context);
            frame.callee = snapshot.callee;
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
                    .map(TryHandler::from_saved)
                    .collect(),
                with_stack: snapshot.with_stack,
                pending_throws: snapshot.pending_throws,
                async_promise,
                generator: Some(gen_h),
                ..crate::vm::state::FrameExtras::default()
            };
            let saved_frame = crate::vm::state::SavedFrame {
                frame,
                extras: Some(extras),
            };

            let mut padded_regs = snapshot.regs;
            if padded_regs.len() < frame_reg_count {
                padded_regs.resize(frame_reg_count, JsValue::undefined());
            }
            let frame_idx = self.push_saved_frame_with_regs(saved_frame, &padded_regs)?;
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
                self.heap.update_generator(gen_h, |g| {
                    g.state = GeneratorState::Completed;
                    g.regs.clear();
                    g.context = None;
                    g.try_stack.clear();
                    g.with_stack.clear();
                    g.pending_throws.clear();
                });
                let step = crate::builtins::make_iter_result(self, val, true)?;
                if let Some(p) = async_promise {
                    self.fulfill_promise_plain(p, step);
                    return Ok(JsValue::from_handle(p));
                }
                return Ok(step);
            }

            let res = self.run_frame_loop(frame_idx);
            if let Ok(FrameExit::SuspendedYield { dst, .. }) = res {
                self.suspend_generator_frame(gen_h, frame_idx, dst);
            }
            let _ = self.pop_frame();
            match res {
                Ok(FrameExit::SuspendedYield { value, .. }) => {
                    let step = crate::builtins::make_iter_result(self, value, false)?;
                    if let Some(p) = async_promise {
                        self.fulfill_promise_plain(p, step);
                        Ok(JsValue::from_handle(p))
                    } else {
                        Ok(step)
                    }
                }
                Ok(FrameExit::Return(val)) => {
                    self.heap.update_generator(gen_h, |g| {
                        g.state = GeneratorState::Completed;
                        g.regs.clear();
                        g.context = None;
                        g.try_stack.clear();
                        g.with_stack.clear();
                        g.pending_throws.clear();
                    });
                    let step = crate::builtins::make_iter_result(self, val, true)?;
                    if let Some(p) = async_promise {
                        self.fulfill_promise_plain(p, step);
                        Ok(JsValue::from_handle(p))
                    } else {
                        Ok(step)
                    }
                }
                Ok(FrameExit::SuspendedAsync(p)) => {
                    if let Some(g) = self.heap.generator_mut(gen_h) {
                        g.state = GeneratorState::SuspendedYield;
                    }
                    Ok(JsValue::from_handle(p))
                }
                Err(err) => {
                    self.heap.update_generator(gen_h, |g| {
                        g.state = GeneratorState::Completed;
                        g.regs.clear();
                        g.context = None;
                        g.try_stack.clear();
                        g.with_stack.clear();
                        g.pending_throws.clear();
                    });
                    if matches!(&err, EcmaError::Thrown(s) if s == Self::GEN_RETURN_SENTINEL) {
                        let val = self.pending_exception.take().unwrap_or(return_val);
                        let step = crate::builtins::make_iter_result(self, val, true)?;
                        if let Some(p) = async_promise {
                            self.fulfill_promise_plain(p, step);
                            Ok(JsValue::from_handle(p))
                        } else {
                            Ok(step)
                        }
                    } else if matches!(
                        err,
                        EcmaError::FuelExhausted | EcmaError::OutOfMemory | EcmaError::Timeout
                    ) {
                        Err(err)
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
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.set_context(h.context);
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
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.set_context(h.context);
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
                    context: h.context,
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
            } => (
                dst,
                callee,
                Some(this_reg),
                ArgSource::Array(args_arr),
                None,
            ),
            _ => return Ok(FlatCall::Fallback),
        };
        let f = self.read_reg(frame_idx, callee_reg);
        let Some(handle) = f.as_handle().filter(|h| h.kind() == HeapKind::Function) else {
            return Ok(FlatCall::Fallback);
        };
        let eligible = self
            .heap
            .func(handle)
            .is_some_and(|func| !func.is_async() && !func.is_generator());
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
                match arr_v.as_handle().and_then(|h| self.heap.array(h)) {
                    Some(vec) if vec.len() <= INLINE_ARGS_CAP => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec.as_slice());
                        len
                    }
                    Some(_) => return Ok(FlatCall::Fallback),
                    None => 0,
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
            return Err(self.stack_limit_error());
        }
        #[cfg(not(feature = "jit"))]
        let _ = dst;
        match self.start_js_call(handle, this_val, &buf[..n], JsValue::undefined())? {
            #[cfg(feature = "jit")]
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
                callee: _,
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
                let caller_proto_id = self.frames[frame_idx].proto_id;
                let pc = self.frames[frame_idx].ip.saturating_sub(1) as u32;
                let f = self.resolve_super_ctor(frame_idx)?;
                let nt = self.frames.new_target(frame_idx);
                let n = argc as usize;
                let out = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.exec_super_call_at_site(caller_proto_id, pc, f, nt, &buf[..n])?
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.exec_super_call_at_site(caller_proto_id, pc, f, nt, &args);
                    self.give_args(args);
                    res?
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::New {
                dst,
                callee,
                base,
                argc,
            } => {
                let caller_proto_id = self.frames[frame_idx].proto_id;
                let pc = self.frames[frame_idx].ip.saturating_sub(1) as u32;
                let ctor = self.read_reg(frame_idx, callee);
                let n = argc as usize;
                let out = if n <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    for (i, slot) in buf[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, base + i as u16);
                    }
                    self.exec_new_at_site(caller_proto_id, pc, ctor, &buf[..n])?
                } else {
                    let args = self.take_reg_args(frame_idx, base, argc);
                    let res = self.exec_new_at_site(caller_proto_id, pc, ctor, &args);
                    self.give_args(args);
                    res?
                };
                self.write_reg(frame_idx, dst, out);
            }
            _ => return self.exec_call_spread_op(frame_idx, op),
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_call_spread_op(&mut self, frame_idx: usize, op: OpCode) -> EcmaResult<()> {
        match op {
            OpCode::CallSpread {
                dst,
                callee,
                args_arr,
            } => {
                let f = self.read_reg(frame_idx, callee);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                let out = match arr_v.as_handle().and_then(|h| self.heap.array(h)) {
                    Some(vec) if vec.len() <= INLINE_ARGS_CAP => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec.as_slice());
                        self.call_value(f, JsValue::undefined(), &buf[..len])?
                    }
                    Some(vec) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec.as_slice());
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
                let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                self.direct_eval_call = true;
                let res = match arr_v.as_handle().and_then(|h| self.heap.array(h)) {
                    Some(vec) if vec.len() <= INLINE_ARGS_CAP => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec.as_slice());
                        self.call_value(f, JsValue::undefined(), &buf[..len])
                    }
                    Some(vec) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec.as_slice());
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
                let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                let out = match arr_v.as_handle().and_then(|h| self.heap.array(h)) {
                    Some(vec) if vec.len() <= INLINE_ARGS_CAP => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec.as_slice());
                        self.call_value(f, this_val, &buf[..len])?
                    }
                    Some(vec) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec.as_slice());
                        let res = self.call_value(f, this_val, &args);
                        self.give_args(args);
                        res?
                    }
                    _ => self.call_value(f, this_val, &[])?,
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::SuperCallForward { dst } => {
                let (cur_this, caller_proto_id, pc, args_base, argc) = self
                    .frames
                    .get(frame_idx)
                    .map_or((JsValue::undefined(), 0, 0, 0, 0), |fr| {
                        (
                            fr.this_val,
                            fr.proto_id,
                            fr.ip.saturating_sub(1) as u32,
                            fr.reg_base + fr.reg_count,
                            usize::from(fr.argc),
                        )
                    });
                if !cur_this.is_empty() {
                    return Err(EcmaError::ReferenceError(
                        "Super constructor may only be called once".into(),
                    ));
                }
                let f = self.resolve_super_ctor(frame_idx)?;
                let nt = self.frames.new_target(frame_idx);
                let out = if argc <= INLINE_ARGS_CAP {
                    let mut buf = [JsValue::undefined(); INLINE_ARGS_CAP];
                    let end = args_base.saturating_add(argc).min(self.reg_stack.len());
                    let n = end.saturating_sub(args_base);
                    buf[..n].copy_from_slice(&self.reg_stack[args_base..end]);
                    self.exec_super_call_at_site(caller_proto_id, pc, f, nt, &buf[..argc])?
                } else {
                    let mut args = self.arg_pool.pop().unwrap_or_default();
                    let end = args_base.saturating_add(argc).min(self.reg_stack.len());
                    args.extend_from_slice(&self.reg_stack[args_base..end]);
                    args.resize(argc, JsValue::undefined());
                    let res = self.exec_super_call_at_site(caller_proto_id, pc, f, nt, &args);
                    self.give_args(args);
                    res?
                };
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::SuperCallSpread {
                dst,
                this_reg: _,
                callee: _,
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
                let f = self.resolve_super_ctor(frame_idx)?;
                let nt = self.frames.new_target(frame_idx);
                let is_native_builtin = f
                    .as_handle()
                    .and_then(|h| match self.heap.native_fn(h) {
                        Some(id) => Some(matches!(
                            self.natives.get(id.0 as usize),
                            Some(NativeCallable::Builtin(..))
                        )),
                        _ => None,
                    })
                    .unwrap_or(false);
                let arr_v = self.read_reg(frame_idx, args_arr);
                let mut buf = [JsValue::undefined(); 8];
                let out = match arr_v.as_handle().and_then(|h| self.heap.array(h)) {
                    Some(vec) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec.as_slice());
                        self.exec_new_with_target(f, &buf[..len], Some(nt))?
                    }
                    Some(vec) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec.as_slice());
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
                    && let Some(mut no) = self.heap.obj_mut(new_h)
                    && no.proto() != Some(op)
                {
                    no.set_proto(Some(op));
                    self.mark_proto_chain_as_prototype(op);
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
                let out = match arr_v.as_handle().and_then(|h| self.heap.array(h)) {
                    Some(vec) if vec.len() <= 8 => {
                        let len = vec.len();
                        buf[..len].copy_from_slice(vec.as_slice());
                        self.exec_new(ctor, &buf[..len])?
                    }
                    Some(vec) => {
                        let mut args = self.arg_pool.pop().unwrap_or_default();
                        args.extend_from_slice(vec.as_slice());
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
                    Some(Constant::String(_) | Constant::Utf16String(_) | Constant::BigInt(_)) => {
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
                let allow_missing_for_typeof = self
                    .frames
                    .get(frame_idx)
                    .map(|f| f.ip)
                    .and_then(|next_ip| {
                        self.protos
                            .get(proto_id as usize)
                            .and_then(|p| p.code.get(next_ip))
                    })
                    .is_some_and(|op| matches!(op, OpCode::Typeof { src, .. } if *src == dst));
                let val = self.get_global_value(name, allow_missing_for_typeof)?;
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
                            if self.with_object_has_binding(obj, &name)? {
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
                    if is_strict {
                        let still_has = if let Some(h) = target_obj.as_handle()
                            && h.kind() == HeapKind::Proxy
                        {
                            let key = self.heap.alloc_string(&name)?;
                            crate::builtins::proxy_has(self, h, key)?
                        } else {
                            self.has_property_str(target_obj, &name)
                        };
                        if !still_has {
                            return Err(EcmaError::ReferenceError(format!(
                                "{name} is not defined"
                            )));
                        }
                    }
                    self.set_property(target_obj, &name, val)?;
                } else {
                    self.set_global_value(&name, val, is_strict, frame_idx == 0)?;
                }
            }
            OpCode::PushContext { slots } => self.exec_push_context(frame_idx, slots)?,
            OpCode::PopContext => self.exec_pop_context(frame_idx),
            OpCode::CopyContext => self.exec_copy_context(frame_idx)?,
            OpCode::LoadCtx { dst, depth, slot } => {
                let val = self.load_ctx_slot(frame_idx, depth, slot)?;
                let val = if val.is_empty() {
                    JsValue::undefined()
                } else {
                    val
                };
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::LoadCtxChecked {
                dst,
                depth,
                slot,
                name_idx,
            } => {
                let val = self.load_ctx_slot(frame_idx, depth, slot)?;
                if val.is_empty() {
                    return Err(self.ctx_tdz_error(proto_id, name_idx));
                }
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::StoreCtx { depth, slot, src } => {
                let val = self.read_reg(frame_idx, src);
                self.store_ctx_slot(frame_idx, depth, slot, val)?;
            }
            OpCode::StoreCtxChecked {
                depth,
                slot,
                src,
                name_idx,
            } => {
                if self.load_ctx_slot(frame_idx, depth, slot)?.is_empty() {
                    return Err(self.ctx_tdz_error(proto_id, name_idx));
                }
                let val = self.read_reg(frame_idx, src);
                self.store_ctx_slot(frame_idx, depth, slot, val)?;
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
                    let key = self.const_key(proto_id, name_idx);
                    self.get_prop_ic_keyed(receiver, name, Some(key), proto_id, ic_idx)?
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
                        self.heap
                            .obj(h)
                            .is_some_and(|o| !o.shape().is_plain() || o.frozen() || !o.extensible())
                    })
                {
                    let key_h = self.get_or_alloc_const_string(proto_id, u32::from(name_idx))?;
                    self.set_index_strict(receiver, JsValue::from_handle(key_h), v)?;
                } else {
                    let name_arc = self.read_const_str_arc(proto_id, name_idx);
                    let name = name_arc.as_deref().unwrap_or("");
                    let key = self.const_key(proto_id, name_idx);
                    self.set_prop_ic_keyed(receiver, name, Some(key), v, proto_id, ic_idx)?;
                    #[cfg(feature = "jit")]
                    self.record_global_this_set_ic(proto_id, name_idx, receiver.to_bits(), name);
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
                let key = self.const_key(proto_id, name_idx);
                self.define_own_prop_ic_keyed(receiver, name, Some(key), v, proto_id, ic_idx)?;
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
            OpCode::DefineOwnIndex { obj, key, val } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let v = self.read_reg(frame_idx, val);
                self.define_own_index(o, k, v)?;
            }
            OpCode::NewObject { dst } => {
                let h = self.heap.alloc_object(self.cur_realm.object_proto)?;
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::NewArray { dst, start, count } => {
                let n = count as usize;
                let h = if n <= crate::heap::INLINE_ARRAY_CAP {
                    let mut bits = [0u64; crate::heap::INLINE_ARRAY_CAP];
                    for (i, slot) in bits[..n].iter_mut().enumerate() {
                        *slot = self.read_reg(frame_idx, start + i as u16).to_bits();
                    }
                    self.heap.alloc_inline_array_bits(&bits[..n])?
                } else {
                    let mut elems = Vec::with_capacity(n);
                    for i in 0..count {
                        elems.push(self.read_reg(frame_idx, start + i));
                    }
                    self.heap.alloc_array(elems)?
                };
                self.write_reg(frame_idx, dst, JsValue::from_handle(h));
            }
            OpCode::GetTemplateObject { dst, idx } => {
                let val = self.get_template_object(frame_idx, proto_id, idx)?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::GetArgCount { dst } => {
                let argc = self
                    .frames
                    .get(frame_idx)
                    .map_or(0i32, |f| i32::from(f.argc));
                self.write_reg(frame_idx, dst, JsValue::from_int(argc));
            }
            OpCode::GetArgIndex { dst, idx } => {
                let idx_val = self.read_reg(frame_idx, idx);
                let val = self.get_unescaped_arg_index(frame_idx, idx_val)?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::CallApplyArgs {
                dst,
                callee,
                this_arg,
                call_ic_idx,
            } => {
                let callee_val = self.read_reg(frame_idx, callee);
                let this_val = self.read_reg(frame_idx, this_arg);
                let (args_base, argc) = self
                    .frames
                    .get(frame_idx)
                    .map_or((0, 0), |f| (f.reg_base + f.reg_count, usize::from(f.argc)));
                let val = self.call_apply_args_value(
                    callee_val,
                    this_val,
                    args_base,
                    argc,
                    proto_id,
                    call_ic_idx,
                )?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::CallSpreadArgs {
                dst,
                callee,
                this_arg,
                call_ic_idx,
            } => {
                let callee_val = self.read_reg(frame_idx, callee);
                let this_val = self.read_reg(frame_idx, this_arg);
                let (args_base, argc) = self
                    .frames
                    .get(frame_idx)
                    .map_or((0, 0), |f| (f.reg_base + f.reg_count, usize::from(f.argc)));
                let val = self.call_spread_args_value(
                    callee_val,
                    this_val,
                    args_base,
                    argc,
                    proto_id,
                    call_ic_idx,
                )?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SliceArgs {
                dst,
                start,
                end,
                argc: slice_argc,
            } => {
                let start_val = if slice_argc >= 1 {
                    self.read_reg(frame_idx, start)
                } else {
                    JsValue::undefined()
                };
                let end_val = if slice_argc >= 2 {
                    self.read_reg(frame_idx, end)
                } else {
                    JsValue::undefined()
                };
                let (args_base, argc) = self
                    .frames
                    .get(frame_idx)
                    .map_or((0, 0), |f| (f.reg_base + f.reg_count, usize::from(f.argc)));
                let val =
                    self.slice_args_value(args_base, argc, slice_argc, start_val, end_val, true)?;
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::ArrayPush { arr, val } => {
                let a = self.read_reg(frame_idx, arr);
                let v = self.read_reg(frame_idx, val);
                self.op_array_push(a, v)?;
            }
            OpCode::ArraySpread { arr, src } => {
                let a = self.read_reg(frame_idx, arr);
                let s = self.read_reg(frame_idx, src);
                self.op_array_spread(a, s)?;
            }
            OpCode::ObjectSpread { dst, src } => {
                let d = self.read_reg(frame_idx, dst);
                let s = self.read_reg(frame_idx, src);
                self.op_object_spread(d, s)?;
            }
            OpCode::ArraySlice { dst, arr, start } => {
                let a = self.read_reg(frame_idx, arr);
                let out = self.op_array_slice(a, start as usize)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::ObjectRest {
                dst,
                src,
                exclude_arr,
            } => {
                let s = self.read_reg(frame_idx, src);
                let excl = self.read_reg(frame_idx, exclude_arr);
                let out = self.op_object_rest(s, excl)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::NewRegExp {
                dst,
                pattern_idx,
                flags_idx,
            } => {
                let out = self.op_new_regexp(proto_id, pattern_idx, flags_idx)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::GetPrivate {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => {
                let o = self.read_reg(frame_idx, obj);
                let val = match self.try_get_private_ic(o, proto_id, ic_idx) {
                    Some(v) => v,
                    None => {
                        let key = self.const_private_key(proto_id, name_idx);
                        self.exec_get_private(o, key, proto_id, ic_idx)?
                    }
                };
                self.write_reg(frame_idx, dst, val);
            }
            OpCode::SetPrivate {
                obj,
                name_idx,
                val,
                ic_idx,
            } => {
                let o = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                if !self.try_set_private_ic(o, v, proto_id, ic_idx) {
                    let key = self.const_private_key(proto_id, name_idx);
                    self.exec_set_private(o, key, v, proto_id, ic_idx)?;
                }
            }
            OpCode::InitPrivate { obj, name_idx, val } => {
                let o = self.read_reg(frame_idx, obj);
                let v = self.read_reg(frame_idx, val);
                let name_arc = self.read_const_str_arc(proto_id, name_idx);
                self.exec_init_private(o, name_arc.as_deref().unwrap_or(""), v)?;
            }
            OpCode::HasPrivate {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => {
                let o = self.read_reg(frame_idx, obj);
                let has = self.op_has_private(proto_id, o, name_idx, ic_idx)?;
                self.write_reg(frame_idx, dst, has);
            }
            OpCode::AttachAccessor {
                ctor,
                name_idx,
                func,
                is_static,
                is_setter,
            } => {
                if is_static {
                    let ctor_v = self.read_reg(frame_idx, ctor);
                    self.ensure_fn_intrinsic_props_order(ctor_v)?;
                }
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
                if is_static {
                    let ctor_v = self.read_reg(frame_idx, ctor);
                    self.ensure_fn_intrinsic_props_order(ctor_v)?;
                }
                self.exec_attach_accessor_key(frame_idx, ctor, key, func, is_static, is_setter)?;
            }
            OpCode::ObjectKeys { dst, obj, snap } => {
                let o = self.read_reg(frame_idx, obj);
                let out = self.op_object_keys(o)?;
                if snap != u16::MAX {
                    self.record_for_in_snapshot(frame_idx, snap, o);
                }
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::ForInHasKey {
                dst,
                obj,
                snap,
                key,
            } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let has = if snap != u16::MAX {
                    self.op_for_in_has_key_cached(frame_idx, snap, o, k)?
                } else {
                    self.op_for_in_has_key(o, k)?
                };
                self.write_reg(frame_idx, dst, JsValue::from_bool(has));
            }
            OpCode::AttachMethod {
                ctor,
                name_idx,
                func,
                is_static,
            } => {
                if is_static {
                    let ctor_v = self.read_reg(frame_idx, ctor);
                    self.ensure_fn_intrinsic_props_order(ctor_v)?;
                }
                self.exec_attach_method(frame_idx, proto_id, ctor, name_idx, func, is_static)?;
            }
            OpCode::AttachMethodKey {
                ctor,
                key,
                func,
                is_static,
            } => {
                self.coerce_property_key_reg(frame_idx, key)?;
                if is_static {
                    let ctor_v = self.read_reg(frame_idx, ctor);
                    self.ensure_fn_intrinsic_props_order(ctor_v)?;
                }
                self.exec_attach_method_key(frame_idx, ctor, key, func, is_static)?;
            }
            OpCode::InheritClass {
                sub_ctor,
                super_ctor,
            } => self.exec_inherit_class(frame_idx, sub_ctor, super_ctor)?,
            OpCode::GetSuperBase { dst, home } => {
                let home_val = self.read_reg(frame_idx, home);
                let Some(home_h) = home_val.as_handle().filter(|h| {
                    !matches!(
                        h.kind(),
                        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                    )
                }) else {
                    return Err(EcmaError::TypeError(
                        "Cannot convert undefined or null to object".into(),
                    ));
                };
                let proto = self.prototype_of_handle(home_h)?;
                self.write_reg(
                    frame_idx,
                    dst,
                    proto.map_or_else(JsValue::null, JsValue::from_handle),
                );
            }
            OpCode::GetSuperProp {
                dst,
                base,
                key,
                receiver,
            } => {
                let base_val = self.read_reg(frame_idx, base);
                let key_val = self.read_reg(frame_idx, key);
                let recv_val = self.read_reg(frame_idx, receiver);
                let out = crate::builtins::reflect_get_value(self, base_val, key_val, recv_val)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::GetSuperPropIc {
                dst,
                home,
                key_idx,
                receiver,
                ic_idx,
            } => {
                let home_val = self.read_reg(frame_idx, home);
                let recv_val = self.read_reg(frame_idx, receiver);
                let out = self.get_super_prop_ic(home_val, key_idx, recv_val, proto_id, ic_idx)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::SetSuperProp {
                dst,
                base,
                key,
                val,
                receiver,
            } => {
                let base_val = self.read_reg(frame_idx, base);
                let key_val = self.read_reg(frame_idx, key);
                let val_val = self.read_reg(frame_idx, val);
                let recv_val = self.read_reg(frame_idx, receiver);
                let out =
                    crate::builtins::reflect_set_value(self, base_val, key_val, val_val, recv_val)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                self.exec_add_prim(frame_idx, dst, a, b)?;
            }
            OpCode::IncLocal { dst } => {
                self.exec_inc_local(frame_idx, dst)?;
            }
            OpCode::DecLocal { dst } => {
                self.exec_dec_local(frame_idx, dst)?;
            }
            OpCode::ToNumeric { dst, src } => {
                self.exec_to_numeric(frame_idx, dst, src)?;
            }
            OpCode::Sub { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_js_bigint(ba.sub(&bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_js_bigint(ba.mul(&bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let q = ba
                            .div(&bb)
                            .ok_or_else(|| EcmaError::RangeError("Division by zero".into()))?;
                        let r = self.heap.alloc_js_bigint(q)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let rem = ba
                            .rem(&bb)
                            .ok_or_else(|| EcmaError::RangeError("Division by zero".into()))?;
                        let r = self.heap.alloc_js_bigint(rem)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
                        ));
                    }
                    (None, None) => {
                        let res = self.to_number(lnum) % self.to_number(rnum);
                        self.write_reg(frame_idx, dst, Self::number_to_value(res));
                    }
                }
            }
            OpCode::Pow { dst, a, b } => {
                let va = self.read_reg(frame_idx, a);
                let vb = self.read_reg(frame_idx, b);
                let out = self.op_pow(va, vb)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::BitAnd { dst, a, b } => {
                let (lnum, rnum) = self.read_numeric_pair(frame_idx, a, b)?;
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_js_bigint(ba.bit_and(&bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_js_bigint(ba.bit_or(&bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let r = self.heap.alloc_js_bigint(ba.bit_xor(&bb))?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let shifted = ba
                            .shl(&bb)
                            .map_err(|msg| EcmaError::RangeError(msg.into()))?;
                        let r = self.heap.alloc_js_bigint(shifted)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                    (Some(ba), Some(bb)) => {
                        let shifted = ba
                            .shr(&bb)
                            .map_err(|msg| EcmaError::RangeError(msg.into()))?;
                        let r = self.heap.alloc_js_bigint(shifted)?;
                        self.write_reg(frame_idx, dst, r);
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(EcmaError::TypeError(
                            "Cannot mix BigInt and other types, use explicit conversions".into(),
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
                if is_bigint_value(lnum) || is_bigint_value(rnum) {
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
                let has = self.op_in_unified(key, obj)?;
                self.write_reg(frame_idx, dst, has);
            }
            OpCode::Instanceof { dst, a, b } => {
                let inst = self.read_reg(frame_idx, a);
                let ctor = self.read_reg(frame_idx, b);
                let pc = self
                    .frames
                    .get(frame_idx)
                    .map_or(0, |f| f.ip.saturating_sub(1)) as u32;
                let found = self.exec_instanceof_ic(proto_id, pc, inst, ctor)?;
                self.write_reg(frame_idx, dst, JsValue::from_bool(found));
            }
            OpCode::Neg { dst, src } => {
                let val = self.read_reg(frame_idx, src);
                let num = self.to_numeric_checked(val)?;
                if let Some(bi) = self.heap.as_js_bigint(num) {
                    let r = self.heap.alloc_js_bigint(bi.neg())?;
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
                if let Some(bi) = self.heap.as_js_bigint(num) {
                    let r = self.heap.alloc_js_bigint(bi.bit_not())?;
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
                let out = self.op_to_string(val)?;
                self.write_reg(frame_idx, dst, out);
            }
            OpCode::ConcatN {
                dst,
                base,
                count,
                is_template,
            } => {
                let out = if is_template {
                    self.concat_n(frame_idx, base, count)?
                } else {
                    self.concat_n_add(frame_idx, base, count)?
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
                self.poll_bg_compilations();
                #[cfg(feature = "jit")]
                let is_hot = {
                    let (hotness, code_len, worthwhile) = self
                        .protos
                        .get_mut(proto_id as usize)
                        .map_or((0, 0, false), |p| {
                            p.hotness = p.hotness.saturating_add(1);
                            (
                                p.hotness,
                                p.code.len(),
                                (p.call_flags & crate::bytecode::CALL_FLAG_BENEFITS_TIER2) != 0,
                            )
                        });
                    let evictions = self
                        .jit_table
                        .get(proto_id as usize)
                        .and_then(|e| e.as_ref())
                        .map_or(0, |e| e.eviction_count);
                    let osr_thresh = if self.baseline_threshold == u32::MAX {
                        self.effective_jit_threshold(code_len, true, evictions)
                    } else if self.sync_jit && self.hot_threshold < 1_000_000 {
                        self.effective_baseline_threshold(code_len, evictions)
                    } else {
                        self.effective_baseline_threshold(code_len, evictions)
                            .max(self.hot_threshold)
                    };
                    (worthwhile || self.sync_jit || self.baseline_threshold == u32::MAX)
                        && hotness >= osr_thresh
                        && !matches!(
                            self.jit_table.get(proto_id as usize),
                            Some(Some(e)) if e.disabled
                        )
                };
                #[cfg(not(feature = "jit"))]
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
            | OpCode::SuperCallForward { .. }
            | OpCode::NewSpread { .. } => {
                self.exec_call_op(frame_idx, op)?;
            }
            OpCode::Return { src } => {
                return Ok(Some(FrameExit::Return(self.read_reg(frame_idx, src))));
            }
            OpCode::Throw { src } => {
                let val = self.read_reg(frame_idx, src);
                return Err(self.op_throw(val));
            }
            OpCode::ThrowTypeError { msg_idx } => {
                return Err(self.exec_throw_type_error(frame_idx, proto_id, msg_idx));
            }
            OpCode::PrepareIndexKey { obj, key } => {
                let obj_val = self.read_reg(frame_idx, obj);
                if obj_val.is_null() || obj_val.is_undefined() {
                    let key_val = self.read_reg(frame_idx, key);
                    return Err(EcmaError::TypeError(
                        self.nullish_read_index_error(obj_val, key_val),
                    ));
                }
                self.coerce_property_key_reg(frame_idx, key)?;
            }
            OpCode::PushTry {
                catch_target,
                catch_reg,
                finally_target,
            } => {
                self.exec_push_try(frame_idx, catch_target, catch_reg, finally_target);
            }
            OpCode::PopTry => self.exec_pop_try(frame_idx),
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
                min_depth,
                max_depth,
            } => {
                let depths = min_depth..max_depth;
                self.exec_has_with_prop(frame_idx, proto_id, dst, name_idx, out_obj, depths)?;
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
                let root_mark = self.save_roots();
                self.push_root(JsValue::from_handle(promise));
                let outcome: EcmaResult<(String, Option<String>)> = (|| {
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
                    let referrer = self.current_module_url_for_frame(frame_idx);
                    let Some(loader) = self.module_loader.as_ref() else {
                        return Err(EcmaError::TypeError(format!(
                            "No ModuleLoader registered to resolve '{spec}'"
                        )));
                    };
                    let resolved = loader.resolve(&spec, &referrer)?;
                    Ok((resolved, import_type))
                })();
                let import_res = match outcome {
                    Ok((resolved, import_type)) => {
                        self.start_dynamic_import(promise, resolved, import_type, phase)
                    }
                    Err(err) => Err(err),
                };
                if let Err(err) = import_res {
                    if matches!(err, EcmaError::Timeout) {
                        self.restore_roots(root_mark);
                        return Err(err);
                    }
                    let reason = self
                        .pending_exception
                        .take()
                        .or_else(|| self.error_to_js_value(&err).ok())
                        .unwrap_or_else(JsValue::undefined);
                    self.queue_settle_promise(promise, reason, false);
                }
                self.restore_roots(root_mark);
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
                if !self.try_link_mapped_arg(frame_idx, obj, key, func, is_setter) {
                    self.exec_define_object_accessor(frame_idx, obj, key, func, is_setter)?;
                }
            }
            OpCode::DeleteProp { dst, obj, key } => {
                let o = self.read_reg(frame_idx, obj);
                let k = self.read_reg(frame_idx, key);
                let ok = self.op_delete_prop(proto_id, o, k)?;
                self.write_reg(frame_idx, dst, ok);
            }
        }
        Ok(None)
    }

    /// Intercepts compiler-emitted `OpCode::DefineObjectAccessor` links for sloppy-mode
    /// mapped `arguments` objects (ES §10.4.4), populating `ArgumentsData`'s
    /// `[[ParameterMap]]` instead of installing getter/setter accessors.
    fn try_link_mapped_arg(
        &mut self,
        frame_idx: usize,
        obj: u16,
        key: u16,
        func: u16,
        is_setter: bool,
    ) -> bool {
        if is_setter {
            return false;
        }
        let Some(args_h) = self.read_reg(frame_idx, obj).as_handle() else {
            return false;
        };
        if args_h.kind() != HeapKind::Object
            || !self.heap.obj(args_h).is_some_and(|o| o.has_host_data())
            || self
                .heap
                .host_data::<crate::builtins::ArgumentsData>(args_h)
                .is_none()
        {
            return false;
        }
        let Some(fn_h) = self.read_reg(frame_idx, func).as_handle() else {
            return false;
        };
        if fn_h.kind() != HeapKind::Function {
            return false;
        }
        let (proto_id, ctx_opt) = match self.heap.func(fn_h) {
            Some(f) => (f.proto_id(), f.context()),
            None => return false,
        };
        let Some(ctx_h) = ctx_opt else {
            return false;
        };
        let Some(proto) = self.protos.get(proto_id as usize) else {
            return false;
        };
        if proto.param_count != 0 || proto.code.len() != 2 {
            return false;
        }
        let (
            OpCode::LoadCtx {
                dst: 0,
                depth: 0,
                slot,
            },
            OpCode::Return { src: 0 },
        ) = (&proto.code[0], &proto.code[1])
        else {
            return false;
        };
        let key_v = self.read_reg(frame_idx, key);
        let Ok(idx) = self.to_property_key(key_v).parse::<usize>() else {
            return false;
        };
        if let Some(ad) = self
            .heap
            .host_data_mut::<crate::builtins::ArgumentsData>(args_h)
        {
            ad.link(idx, JsValue::from_handle(ctx_h), *slot);
            return true;
        }
        false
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
    /// Coerces `[base..base+count]` using `ToPrimitive(Default)` then `ToString`
    /// left-to-right (matching `+` string concatenation) and concatenates them.
    fn concat_n_add(&mut self, frame_idx: usize, base: u16, count: u16) -> EcmaResult<JsValue> {
        let count_usize = count as usize;
        if count_usize == 0 {
            return Ok(JsValue::from_handle(self.heap.alloc_str("")?));
        }
        let mut stack_vals = [JsValue::undefined(); 16];
        let mut heap_vals;
        let vals: &mut [JsValue] = if count_usize <= stack_vals.len() {
            for (i, slot) in stack_vals[..count_usize].iter_mut().enumerate() {
                *slot = self.read_reg(frame_idx, base.saturating_add(i as u16));
            }
            &mut stack_vals[..count_usize]
        } else {
            heap_vals = Vec::with_capacity(count_usize);
            for i in 0..count_usize {
                heap_vals.push(self.read_reg(frame_idx, base.saturating_add(i as u16)));
            }
            &mut heap_vals
        };
        if vals.iter().all(|&v| is_primitive_value(v)) {
            return self.concat_n_values(vals);
        }
        let saved_roots = self.save_roots();
        let res = (|| {
            for &v in vals.iter() {
                if v.as_handle().is_some() {
                    self.push_root(v);
                }
            }
            for slot in vals.iter_mut() {
                let v = *slot;
                if let Some(h) = v.as_handle()
                    && h.kind() == HeapKind::Symbol
                {
                    return Err(EcmaError::TypeError(
                        "Cannot convert a Symbol value to a string".into(),
                    ));
                }
                if !is_primitive_value(v) {
                    let prim = self.to_primitive_hint(v, "default")?;
                    if let Some(h) = prim.as_handle()
                        && h.kind() == HeapKind::Symbol
                    {
                        return Err(EcmaError::TypeError(
                            "Cannot convert a Symbol value to a string".into(),
                        ));
                    }
                    if prim.as_handle().is_some() {
                        self.push_root(prim);
                    }
                    *slot = prim;
                }
            }
            self.concat_n_values(vals)
        })();
        self.restore_roots(saved_roots);
        res
    }

    /// Converts `val` to a primitive value using ES2024 `ToPrimitive(val, hint)`.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_primitive_hint(&mut self, val: JsValue, hint: &str) -> EcmaResult<JsValue> {
        if is_primitive_value(val) {
            return Ok(val);
        }
        self.with_temp_roots(&[val], |vm| {
            if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied()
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
        let Some(op) = self.cur_realm.object_proto else {
            return false;
        };
        let Some(o) = self.heap.obj(op) else {
            return false;
        };
        let Some(slot) = self.shapes.lookup(o.shape(), "toString") else {
            return false;
        };
        if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
            return false;
        }
        self.heap.get_object_slot(op, slot) == Some(method)
    }

    /// Converts `val` to a numeric primitive (Number or BigInt) via ES2024 `ToNumeric`.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_numeric_checked(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        if is_bigint_value(val) {
            return Ok(val);
        }
        let prim = self.to_primitive_hint(val, "number")?;
        if is_bigint_value(prim) {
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
        self.numeric_pair(va, vb)
    }

    /// Implements ES2024 `ApplyStringOrNumericBinaryOperator` for `+` with `ToPrimitive(x, "default")`.
    pub(crate) fn add_values(&mut self, a: JsValue, b: JsValue) -> EcmaResult<JsValue> {
        let lprim = if is_primitive_value(a) {
            a
        } else {
            self.with_temp_roots(&[b], |vm| vm.to_primitive_hint(a, "default"))?
        };
        let rprim = if is_primitive_value(b) {
            b
        } else {
            self.with_temp_roots(&[lprim], |vm| vm.to_primitive_hint(b, "default"))?
        };
        if let (Some(ia), Some(ib)) = (lprim.as_int(), rprim.as_int()) {
            Ok(match ia.checked_add(ib) {
                Some(sum) => JsValue::from_int(sum),
                None => JsValue::from_f64(f64::from(ia) + f64::from(ib)),
            })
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
                Ok(JsValue::from_handle(h))
            } else if let (Some(ha), Some(bi)) = (lprim.as_handle(), rprim.as_int())
                && ha.kind() == HeapKind::String
            {
                use std::fmt::Write;
                if let Some((sa, _)) = self.heap.flatten_string_info(ha) {
                    let mut out = String::with_capacity(sa.len() + 12);
                    out.push_str(sa);
                    let _ = write!(&mut out, "{bi}");
                    self.heap.alloc_string(out)
                } else {
                    let mut out = Vec::with_capacity(self.heap.str_utf16_len(ha).unwrap_or(0) + 12);
                    self.heap.append_utf16_to(ha, &mut out);
                    let mut num_buf = String::with_capacity(12);
                    let _ = write!(&mut num_buf, "{bi}");
                    out.extend(num_buf.encode_utf16());
                    self.heap
                        .alloc_utf16_string_vec(out)
                        .map(JsValue::from_handle)
                }
            } else if let (Some(ai), Some(hb)) = (lprim.as_int(), rprim.as_handle())
                && hb.kind() == HeapKind::String
            {
                use std::fmt::Write;
                if let Some((sb, _)) = self.heap.flatten_string_info(hb) {
                    let mut out = String::with_capacity(sb.len() + 12);
                    let _ = write!(&mut out, "{ai}");
                    out.push_str(sb);
                    self.heap.alloc_string(out)
                } else {
                    let mut out = Vec::with_capacity(self.heap.str_utf16_len(hb).unwrap_or(0) + 12);
                    let mut num_buf = String::with_capacity(12);
                    let _ = write!(&mut num_buf, "{ai}");
                    out.extend(num_buf.encode_utf16());
                    self.heap.append_utf16_to(hb, &mut out);
                    self.heap
                        .alloc_utf16_string_vec(out)
                        .map(JsValue::from_handle)
                }
            } else {
                let l_utf16 = lprim.as_handle().filter(|h| {
                    h.kind() == HeapKind::String && self.heap.flatten_string_info(*h).is_none()
                });
                let r_utf16 = rprim.as_handle().filter(|h| {
                    h.kind() == HeapKind::String && self.heap.flatten_string_info(*h).is_none()
                });
                if l_utf16.is_some() || r_utf16.is_some() {
                    let mut out = Vec::new();
                    if let Some(ha) = l_utf16 {
                        self.heap.append_utf16_to(ha, &mut out);
                    } else {
                        let sa = self.to_js_string(lprim)?;
                        out.extend(sa.encode_utf16());
                    }
                    if let Some(hb) = r_utf16 {
                        self.heap.append_utf16_to(hb, &mut out);
                    } else {
                        let sb = self.to_js_string(rprim)?;
                        out.extend(sb.encode_utf16());
                    }
                    self.heap
                        .alloc_utf16_string_vec(out)
                        .map(JsValue::from_handle)
                } else {
                    let sa = self.to_js_string(lprim)?;
                    let sb = self.to_js_string(rprim)?;
                    let mut out = String::with_capacity(sa.len() + sb.len());
                    out.push_str(&sa);
                    out.push_str(&sb);
                    self.heap.alloc_string(out)
                }
            }
        } else {
            let lnum = self.with_temp_roots(&[rprim], |vm| vm.to_numeric_checked(lprim))?;
            let rnum = self.with_temp_roots(&[lnum], |vm| vm.to_numeric_checked(rprim))?;
            match (self.heap.as_js_bigint(lnum), self.heap.as_js_bigint(rnum)) {
                (Some(ba), Some(bb)) => self.heap.alloc_js_bigint(ba.add(&bb)),
                (Some(_), None) | (None, Some(_)) => Err(EcmaError::TypeError(
                    "Cannot mix BigInt and other types, use explicit conversions".into(),
                )),
                (None, None) => Ok(Self::number_to_value(
                    self.to_number(lnum) + self.to_number(rnum),
                )),
            }
        }
    }

    /// Executes `OpCode::Add` / `OpCode::AddInt` with ES2024 `ToPrimitive(x, "default")`.
    fn exec_add_prim(&mut self, frame_idx: usize, dst: u16, a: u16, b: u16) -> EcmaResult<()> {
        let va = self.read_reg(frame_idx, a);
        let vb = self.read_reg(frame_idx, b);
        let res = self.add_values(va, vb)?;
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
        if let (Some(ba), Some(bb)) = (self.heap.as_js_bigint(a), self.heap.as_js_bigint(b)) {
            return Ok(Some(ba.cmp(&bb)));
        }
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
        if let (Some(ha), Some(hb)) = (lprim.as_handle(), rprim.as_handle())
            && ha.kind() == HeapKind::String
            && hb.kind() == HeapKind::String
        {
            return Ok(Some(self.heap.string_cmp(ha, hb)));
        }
        if let (Some(ba), Some(sb)) = (self.heap.as_js_bigint(lprim), self.heap.as_str(rprim)) {
            return Ok(crate::bigint::JsBigInt::parse_js_str(&sb).map(|bb| ba.cmp(&bb)));
        }
        if let (Some(sa), Some(bb)) = (self.heap.as_str(lprim), self.heap.as_js_bigint(rprim)) {
            return Ok(crate::bigint::JsBigInt::parse_js_str(&sa).map(|ba| ba.cmp(&bb)));
        }
        let nx = self.with_temp_roots(&[rprim], |vm| vm.to_numeric_checked(lprim))?;
        let ny = self.with_temp_roots(&[nx], |vm| vm.to_numeric_checked(rprim))?;
        match (self.heap.as_js_bigint(nx), self.heap.as_js_bigint(ny)) {
            (Some(ba), Some(bb)) => Ok(Some(ba.cmp(&bb))),
            (Some(ba), None) => Ok(ba.cmp_f64(self.to_number(ny))),
            (None, Some(bb)) => Ok(bb.cmp_f64(self.to_number(nx)).map(|o| o.reverse())),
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
            if let Some(bi) = self.heap.as_js_bigint(num) {
                self.heap
                    .alloc_js_bigint(bi.add(&crate::bigint::JsBigInt::Small(1)))?
            } else {
                Self::number_to_value(self.to_number(num) + 1.0)
            }
        };
        self.write_reg(frame_idx, dst, res);
        Ok(())
    }
    /// Executes `OpCode::DecLocal` with ES2024 `ToNumeric` semantics.
    fn exec_dec_local(&mut self, frame_idx: usize, dst: u16) -> EcmaResult<()> {
        let v = self.read_reg(frame_idx, dst);
        let res = if let Some(i) = v.as_int() {
            match i.checked_sub(1) {
                Some(n) => JsValue::from_int(n),
                None => JsValue::from_f64(f64::from(i) - 1.0),
            }
        } else {
            let num = self.to_numeric_checked(v)?;
            if let Some(bi) = self.heap.as_js_bigint(num) {
                self.heap
                    .alloc_js_bigint(bi.sub(&crate::bigint::JsBigInt::Small(1)))?
            } else {
                Self::number_to_value(self.to_number(num) - 1.0)
            }
        };
        self.write_reg(frame_idx, dst, res);
        Ok(())
    }

    /// Executes `OpCode::ToNumeric`, preserving `int`, `f64` (including `-0.0`/`NaN`), and `BigInt`.
    fn exec_to_numeric(&mut self, frame_idx: usize, dst: u16, src: u16) -> EcmaResult<()> {
        let v = self.read_reg(frame_idx, src);
        let res = if v.is_number() || is_bigint_value(v) {
            v
        } else {
            self.to_numeric_checked(v)?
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

/// Returns `true` when `val` is a `BigInt` primitive, without reading its cell.
#[inline]
fn is_bigint_value(val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|h| h.kind() == HeapKind::BigInt)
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

/// Skips ASCII whitespace and `/* ... */` block comments backwards from `i`.
fn skip_ws_and_comments_back(bytes: &[u8], mut i: usize) -> usize {
    loop {
        while i > 0 && bytes.get(i - 1).is_some_and(u8::is_ascii_whitespace) {
            i -= 1;
        }
        if i >= 2 && bytes.get(i - 2..i) == Some(b"*/") {
            let mut j = i - 2;
            let mut found = false;
            while j >= 2 {
                if bytes.get(j - 2..j) == Some(b"/*") {
                    i = j - 2;
                    found = true;
                    break;
                }
                j -= 1;
            }
            if found {
                continue;
            }
        }
        break;
    }
    i
}

/// Walks backwards from `dot_pos` (index of a `.` or immediately after a callee)
/// to find the start byte index of the receiver/callee expression for error messages.
fn scan_member_receiver_start(bytes: &[u8], dot_pos: usize) -> usize {
    let mut i = dot_pos;
    // Skip optional chaining `?` before `.`.
    if i > 0 && bytes.get(i - 1) == Some(&b'?') {
        i -= 1;
    }
    i = skip_ws_and_comments_back(bytes, i);
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    while i > 0 {
        let Some(&b) = bytes.get(i - 1) else {
            break;
        };
        match b {
            b')' => {
                paren += 1;
                i -= 1;
            }
            b'(' => {
                if paren == 0 {
                    break;
                }
                paren -= 1;
                i -= 1;
            }
            b']' => {
                bracket += 1;
                i -= 1;
            }
            b'[' => {
                if bracket == 0 {
                    break;
                }
                bracket -= 1;
                i -= 1;
            }
            b'}' => {
                brace += 1;
                i -= 1;
            }
            b'{' => {
                if brace == 0 {
                    break;
                }
                brace -= 1;
                i -= 1;
            }
            _ if paren > 0 || bracket > 0 || brace > 0 => {
                i -= 1;
            }
            b'.' | b'?' => {
                i -= 1;
            }
            b'#' if i >= 2 && bytes.get(i - 2) == Some(&b'.') => {
                i -= 1;
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$' => {
                i -= 1;
            }
            b'/' if i >= 2 && bytes.get(i - 2) == Some(&b'*') => {
                let skipped = skip_ws_and_comments_back(bytes, i);
                if skipped == i {
                    break;
                }
                i = skipped;
            }
            _ => break,
        }
    }
    i
}

/// Replaces inner call argument lists with `(...)` to match V8 error formatting
/// (e.g. `o.a.toString().foo` -> `o.a.toString(...).foo`).
fn elide_inner_call_args(expr: &str) -> String {
    let bytes = expr.as_bytes();
    if !bytes.contains(&b'(') {
        return expr.to_owned();
    }
    let mut out = String::with_capacity(expr.len() + 3);
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut prev_non_ws: Option<u8> = None;
    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if let Some(q) = quote {
            out.push(char::from(b));
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if matches!(b, b'\'' | b'"' | b'`') {
            quote = Some(b);
            prev_non_ws = Some(b);
            out.push(char::from(b));
            i += 1;
            continue;
        }
        if b == b'('
            && prev_non_ws.is_some_and(|p| {
                p.is_ascii_alphanumeric() || matches!(p, b'_' | b'$' | b')' | b']')
            })
        {
            // Find matching closing `)`.
            let mut depth = 1usize;
            let mut j = i + 1;
            let mut inner_quote: Option<u8> = None;
            let mut inner_esc = false;
            while j < bytes.len() && depth > 0 {
                let Some(&cb) = bytes.get(j) else {
                    break;
                };
                if let Some(q) = inner_quote {
                    if inner_esc {
                        inner_esc = false;
                    } else if cb == b'\\' {
                        inner_esc = true;
                    } else if cb == q {
                        inner_quote = None;
                    }
                } else {
                    match cb {
                        b'\'' | b'"' | b'`' => inner_quote = Some(cb),
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                }
                j += 1;
            }
            if depth == 0 {
                out.push_str("(...)");
                prev_non_ws = Some(b')');
                i = j;
                continue;
            }
        }
        if !b.is_ascii_whitespace() {
            prev_non_ws = Some(b);
        }
        if let Some(ch) = expr.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Extracts the callee expression source text at `offset` (cold error path only).
/// When `offset` points at the property name of a member call (e.g. `zz` in
/// `({}).zz()`), walks backwards across the preceding `.`/`?.` to include the
/// receiver expression. When `offset` points at `(`, walks backwards skipping
/// whitespace and comments to recover the callee expression.
fn extract_callee_expr(src: &str, offset: usize) -> Option<String> {
    let tail = src.get(offset..)?;
    let bytes = tail.as_bytes();
    let mut i = 0usize;
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    let start_in_tail = i;
    let abs_start = offset + start_in_tail;
    let (raw_start, end) = if bytes.get(start_in_tail) == Some(&b'(') {
        let src_bytes = src.as_bytes();
        let back_end = skip_ws_and_comments_back(src_bytes, abs_start);
        let back_start = scan_member_receiver_start(src_bytes, back_end);
        (back_start, back_end)
    } else {
        let mut paren = 0usize;
        let mut bracket = 0usize;
        let mut brace = 0usize;
        let mut quote: Option<u8> = None;
        let mut escaped = false;
        while let Some(&b) = bytes.get(i) {
            if let Some(q) = quote {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == q {
                    quote = None;
                }
                i += 1;
                continue;
            }
            match b {
                b'\'' | b'"' | b'`' => quote = Some(b),
                b'(' => {
                    if paren == 0 && bracket == 0 && brace == 0 && i > start_in_tail {
                        break;
                    }
                    paren += 1;
                }
                b')' => {
                    if paren == 0 {
                        break;
                    }
                    paren -= 1;
                }
                b'[' => bracket += 1,
                b']' => {
                    if bracket == 0 {
                        break;
                    }
                    bracket -= 1;
                }
                b'{' => brace += 1,
                b'}' => {
                    if brace == 0 {
                        break;
                    }
                    brace -= 1;
                }
                b';' | b',' if paren == 0 && bracket == 0 && brace == 0 => break,
                b'\n' | b'\r' if paren == 0 && bracket == 0 && brace == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let end = offset + i;
        let raw_start = if let Some(prefix) = src.get(..abs_start) {
            let trimmed_end = skip_ws_and_comments_back(prefix.as_bytes(), prefix.len());
            let after_hash = if let Some(hash_pos) = trimmed_end.checked_sub(1)
                && prefix.as_bytes().get(hash_pos) == Some(&b'#')
            {
                hash_pos
            } else {
                trimmed_end
            };
            if let Some(dot_pos) = after_hash.checked_sub(1)
                && prefix.as_bytes().get(dot_pos) == Some(&b'.')
            {
                scan_member_receiver_start(prefix.as_bytes(), dot_pos)
            } else {
                abs_start
            }
        } else {
            abs_start
        };
        (raw_start, end)
    };
    let raw = src.get(raw_start..end)?.trim();
    if raw.is_empty() {
        return None;
    }
    // Match V8 pretty-printing: `({}).zz()` -> `{}.zz`.
    let normalized = if let Some(rest) = raw.strip_prefix("({")
        && let Some(close) = rest.find("})")
        && rest.get(close + 2..).is_some_and(|s| s.starts_with('.'))
    {
        let mut out = String::with_capacity(raw.len() - 2);
        out.push('{');
        if let Some(inner) = rest.get(..close) {
            out.push_str(inner);
        }
        out.push('}');
        if let Some(after) = rest.get(close + 2..) {
            out.push_str(after);
        }
        out
    } else {
        raw.to_owned()
    };
    let elided = elide_inner_call_args(&normalized);
    Some(normalize_private_member_expr(
        &normalize_bracket_ident_access(&elided),
    ))
}

/// Rewrites `.#ident` outside string literals to `[#ident]` to match V8's TypeError
/// callee/constructor formatting (e.g. `o.#f` -> `o[#f]`).
fn normalize_private_member_expr(expr: &str) -> String {
    if !expr.contains(".#") {
        return expr.to_owned();
    }
    let bytes = expr.as_bytes();
    let mut out = String::with_capacity(expr.len() + 2);
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    while let Some(&b) = bytes.get(i) {
        if let Some(q) = quote {
            out.push(char::from(b));
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if matches!(b, b'\'' | b'"' | b'`') {
            quote = Some(b);
            out.push(char::from(b));
            i += 1;
            continue;
        }
        if b == b'.' && bytes.get(i + 1) == Some(&b'#') {
            let mut j = i + 2;
            while let Some(&cb) = bytes.get(j) {
                if cb.is_ascii_alphanumeric() || matches!(cb, b'_' | b'$') {
                    j += 1;
                } else {
                    break;
                }
            }
            if j > i + 2 {
                out.push('[');
                if let Some(seg) = expr.get(i + 1..j) {
                    out.push_str(seg);
                }
                out.push(']');
                i = j;
                continue;
            }
        }
        if let Some(ch) = expr.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Rewrites `['ident']` and `["ident"]` where `ident` matches `[A-Za-z_$][A-Za-z0-9_$]*`
/// to `.ident` to match V8's TypeError callee formatting (e.g. `o['zz']` -> `o.zz`).
fn normalize_bracket_ident_access(expr: &str) -> String {
    let bytes = expr.as_bytes();
    if !bytes.contains(&b'[') {
        return expr.to_owned();
    }
    let mut out = String::with_capacity(expr.len());
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    while let Some(&b) = bytes.get(i) {
        if let Some(q) = quote {
            out.push(char::from(b));
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if matches!(b, b'\'' | b'"' | b'`') {
            quote = Some(b);
            out.push(char::from(b));
            i += 1;
            continue;
        }
        if b == b'['
            && let Some(&q @ (b'\'' | b'"')) = bytes.get(i + 1)
        {
            let id_start = i + 2;
            let mut j = id_start;
            while let Some(&cb) = bytes.get(j) {
                if cb == q {
                    break;
                }
                j += 1;
            }
            if bytes.get(j) == Some(&q)
                && bytes.get(j + 1) == Some(&b']')
                && let Some(ident) = bytes.get(id_start..j)
                && let Some(&first) = ident.first()
                && (first.is_ascii_alphabetic() || matches!(first, b'_' | b'$'))
                && ident[1..]
                    .iter()
                    .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$'))
                && let Ok(ident_str) = std::str::from_utf8(ident)
            {
                out.push('.');
                out.push_str(ident_str);
                i = j + 2;
                continue;
            }
        }
        if let Some(ch) = expr.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Extracts the constructor expression source text after `new` at `offset` (cold error path only).
fn extract_new_target_expr(src: &str, offset: usize) -> Option<String> {
    let tail = src.get(offset..)?;
    let rest = tail.strip_prefix("new")?;
    let mut i = 0usize;
    let bytes = rest.as_bytes();
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    let rest = rest.get(i..)?;
    let bytes = rest.as_bytes();
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut pos = 0usize;
    while let Some(&b) = bytes.get(pos) {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            pos += 1;
            continue;
        }
        match b {
            b'\'' | b'"' | b'`' => quote = Some(b),
            b'(' => {
                if paren == 0 && bracket == 0 && brace == 0 && pos > 0 {
                    break;
                }
                paren += 1;
            }
            b')' => {
                if paren == 0 {
                    break;
                }
                paren -= 1;
                if paren == 0 && bracket == 0 && brace == 0 {
                    pos += 1;
                    break;
                }
            }
            b'[' => bracket += 1,
            b']' => {
                if bracket == 0 {
                    break;
                }
                bracket -= 1;
            }
            b'{' => brace += 1,
            b'}' => {
                if brace == 0 {
                    break;
                }
                brace -= 1;
            }
            b';' | b',' | b'\n' | b'\r' if paren == 0 && bracket == 0 && brace == 0 => break,
            _ => {}
        }
        pos += 1;
    }
    let raw = rest.get(..pos)?.trim();
    if raw.is_empty() {
        None
    } else {
        Some(normalize_private_member_expr(raw))
    }
}

/// Extracts `(property_name, target_expr)` for a simple object destructuring failure
/// such as `const {a} = u` (cold error path only).
fn extract_destructure_info(src: &str, offset: usize) -> Option<(String, String)> {
    let bytes = src.as_bytes();
    let clamped = offset.min(bytes.len());
    let mut start = clamped;
    while start > 0 {
        let prev = bytes.get(start - 1).copied()?;
        if matches!(prev, b';' | b'\n' | b'\r') {
            break;
        }
        start -= 1;
    }
    let mut end = clamped;
    while let Some(&b) = bytes.get(end) {
        if matches!(b, b';' | b'\n' | b'\r') {
            break;
        }
        end += 1;
    }
    let stmt = src.get(start..end)?;
    let local = clamped.saturating_sub(start).min(stmt.len());
    let open = stmt.get(..=local)?.rfind('{').or_else(|| stmt.find('{'))?;
    let close_rel = stmt.get(open + 1..)?.find('}')?;
    let close = open + 1 + close_rel;
    let inner = stmt.get(open + 1..close)?.trim();
    let first_prop = inner.split(',').next()?.trim();
    let prop = first_prop.split(':').next()?.split('=').next()?.trim();
    if prop.is_empty()
        || !prop
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
    {
        return None;
    }
    let after_brace = stmt.get(close + 1..)?;
    let eq_rel = after_brace.find('=')?;
    let rhs = after_brace.get(eq_rel + 1..)?.trim_start();
    let mut target_end = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    for (idx, b) in rhs.bytes().enumerate() {
        match b {
            b'(' => paren += 1,
            b')' => {
                if paren == 0 {
                    target_end = idx;
                    break;
                }
                paren -= 1;
            }
            b'[' => bracket += 1,
            b']' => {
                if bracket == 0 {
                    target_end = idx;
                    break;
                }
                bracket -= 1;
            }
            b'}' | b',' | b';' | b'\n' | b'\r' if paren == 0 && bracket == 0 => {
                target_end = idx;
                break;
            }
            _ => {}
        }
        target_end = idx + 1;
    }
    let target = rhs.get(..target_end)?.trim();
    if target.is_empty() {
        None
    } else {
        Some((prop.to_owned(), target.to_owned()))
    }
}
