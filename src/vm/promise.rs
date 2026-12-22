//! Promise settlement, reactions, and FIFO microtask queue execution.

use crate::error::EcmaResult;
use crate::heap::{HeapObject, PromiseReaction, PromiseState};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::state::{Microtask, Vm};

impl Vm {
    /// Returns `true` if `val` is a callable ECMAScript function, native function, or proxy.
    #[inline]
    pub(crate) fn is_callable_value(val: JsValue) -> bool {
        val.as_handle().is_some_and(|h| {
            matches!(
                h.kind(),
                HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
            )
        })
    }

    /// Fulfills a promise and enqueues any attached reactions in FIFO order.
    ///
    /// Implements ECMA-262 Promise resolution adoption when `value` is a `Promise`
    /// or a custom thenable with a callable `.then` method.
    pub(crate) fn fulfill_promise(&mut self, handle: Handle, value: JsValue) {
        let is_pending = matches!(
            self.heap.get(handle),
            Some(HeapObject::Promise(p)) if matches!(p.state, PromiseState::Pending)
        );
        if !is_pending {
            return;
        }
        if let Some(inner) = value.as_handle() {
            if inner.kind() == HeapKind::Promise {
                if inner == handle {
                    if let Ok(err_val) =
                        self.error_to_js_value(&crate::error::EcmaError::TypeError(
                            "Chaining cycle detected for promise".into(),
                        ))
                    {
                        self.reject_promise(handle, err_val);
                    }
                    return;
                }
                let inner_state = match self.heap.get(inner) {
                    Some(HeapObject::Promise(p)) => p.state.clone(),
                    _ => PromiseState::Fulfilled(JsValue::undefined()),
                };
                match inner_state {
                    PromiseState::Fulfilled(v) => {
                        self.fulfill_promise(handle, v);
                        return;
                    }
                    PromiseState::Rejected(r) => {
                        self.reject_promise(handle, r);
                        return;
                    }
                    PromiseState::Pending => {
                        if let Some(HeapObject::Promise(p)) = self.heap.get_mut(inner) {
                            p.reactions.push(PromiseReaction::Then {
                                result_promise: handle,
                                on_fulfilled: None,
                                on_rejected: None,
                            });
                        }
                        return;
                    }
                }
            }
            if matches!(
                inner.kind(),
                HeapKind::Object | HeapKind::Function | HeapKind::Proxy
            ) {
                let root_mark = self.save_roots();
                self.push_root(JsValue::from_handle(handle));
                self.push_root(value);
                let then_res = self.get_property(value, "then");
                self.restore_roots(root_mark);
                match then_res {
                    Ok(then_val) if Self::is_callable_value(then_val) => {
                        self.microtasks.push_back(Microtask::ResolveThenable {
                            promise: handle,
                            thenable: value,
                            then_fn: then_val,
                        });
                        return;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let reason = self
                            .pending_exception
                            .take()
                            .or_else(|| self.error_to_js_value(&err).ok())
                            .unwrap_or_else(JsValue::undefined);
                        self.reject_promise(handle, reason);
                        return;
                    }
                }
            }
        }
        let reactions = match self.heap.get_mut(handle) {
            Some(HeapObject::Promise(p)) if matches!(p.state, PromiseState::Pending) => {
                p.state = PromiseState::Fulfilled(value);
                std::mem::take(&mut p.reactions)
            }
            _ => return,
        };
        for r in reactions {
            match r {
                PromiseReaction::Then {
                    result_promise,
                    on_fulfilled,
                    on_rejected: _,
                } => {
                    self.microtasks.push_back(Microtask::RunReaction {
                        result_promise,
                        handler: on_fulfilled,
                        value,
                        is_fulfill: true,
                    });
                }
                PromiseReaction::Await { continuation_id } => {
                    self.microtasks.push_back(Microtask::ResumeAsync {
                        continuation_id,
                        value,
                        is_fulfill: true,
                    });
                }
            }
        }
    }

    /// Rejects a promise and enqueues any attached reactions in FIFO order.
    pub(crate) fn reject_promise(&mut self, handle: Handle, reason: JsValue) {
        let reactions = match self.heap.get_mut(handle) {
            Some(HeapObject::Promise(p)) if matches!(p.state, PromiseState::Pending) => {
                p.state = PromiseState::Rejected(reason);
                std::mem::take(&mut p.reactions)
            }
            _ => return,
        };
        if reactions.is_empty() {
            let text = self.format_rejection_reason(reason);
            self.unhandled_rejections.push((handle, text));
            return;
        }
        for r in reactions {
            match r {
                PromiseReaction::Then {
                    result_promise,
                    on_fulfilled: _,
                    on_rejected,
                } => {
                    self.microtasks.push_back(Microtask::RunReaction {
                        result_promise,
                        handler: on_rejected,
                        value: reason,
                        is_fulfill: false,
                    });
                }
                PromiseReaction::Await { continuation_id } => {
                    self.microtasks.push_back(Microtask::ResumeAsync {
                        continuation_id,
                        value: reason,
                        is_fulfill: false,
                    });
                }
            }
        }
    }

    /// Attaches `then(on_fulfilled, on_rejected)` handlers to a promise.
    pub(crate) fn promise_then(
        &mut self,
        promise: Handle,
        on_fulfilled: Option<JsValue>,
        on_rejected: Option<JsValue>,
    ) -> EcmaResult<JsValue> {
        let result_promise = self.heap.alloc_promise()?;
        let state = match self.heap.get(promise) {
            Some(HeapObject::Promise(p)) => p.state.clone(),
            _ => PromiseState::Fulfilled(JsValue::undefined()),
        };
        if on_rejected.is_some() {
            self.unhandled_rejections.retain(|(h, _)| *h != promise);
        }
        match state {
            PromiseState::Pending => {
                if let Some(HeapObject::Promise(p)) = self.heap.get_mut(promise) {
                    p.reactions.push(PromiseReaction::Then {
                        result_promise,
                        on_fulfilled,
                        on_rejected,
                    });
                }
            }
            PromiseState::Fulfilled(v) => {
                self.microtasks.push_back(Microtask::RunReaction {
                    result_promise,
                    handler: on_fulfilled,
                    value: v,
                    is_fulfill: true,
                });
            }
            PromiseState::Rejected(r) => {
                self.microtasks.push_back(Microtask::RunReaction {
                    result_promise,
                    handler: on_rejected,
                    value: r,
                    is_fulfill: false,
                });
            }
        }
        Ok(JsValue::from_handle(result_promise))
    }

    /// Drains and returns formatted unhandled promise rejection reasons.
    pub fn take_unhandled_rejections(&mut self) -> Vec<String> {
        self.unhandled_rejections
            .drain(..)
            .map(|(_, msg)| msg)
            .collect()
    }

    fn format_rejection_reason(&mut self, reason: JsValue) -> String {
        if let Some(h) = reason.as_handle()
            && matches!(self.heap.get(h), Some(HeapObject::Object(_)))
        {
            let name = self
                .get_property(reason, "name")
                .ok()
                .filter(|v| !v.is_undefined())
                .map(|v| self.format_value(v));
            let msg = self
                .get_property(reason, "message")
                .ok()
                .filter(|v| !v.is_undefined())
                .map(|v| self.format_value(v));
            match (name, msg) {
                (Some(n), Some(m)) if !m.is_empty() => return format!("{n}: {m}"),
                (Some(n), _) => return n,
                (None, Some(m)) if !m.is_empty() => return m,
                _ => {}
            }
        }
        self.format_value(reason)
    }

    /// Executes all queued Promise microtask jobs in strict FIFO order.
    pub fn drain_microtasks(&mut self) -> EcmaResult<()> {
        while let Some(task) = self.microtasks.pop_front() {
            match task {
                Microtask::RunReaction {
                    result_promise,
                    handler,
                    value,
                    is_fulfill,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(result_promise));
                    if let Some(cb) = handler {
                        self.push_root(cb);
                    }
                    self.push_root(value);
                    let step_res = self.run_microtask(result_promise, handler, value, is_fulfill);
                    self.restore_roots(root_mark);
                    step_res?;
                }
                Microtask::RunCallback(cb) => {
                    let root_mark = self.save_roots();
                    self.push_root(cb);
                    let step_res = self.call_value(cb, JsValue::undefined(), &[]);
                    self.restore_roots(root_mark);
                    let _ = step_res?;
                }
                Microtask::ResumeAsync {
                    continuation_id,
                    value,
                    is_fulfill,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(value);
                    let step_res =
                        self.resume_async_continuation(continuation_id, value, is_fulfill);
                    self.restore_roots(root_mark);
                    step_res?;
                }
                Microtask::RunFinalizer {
                    callback,
                    held_value,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(callback);
                    self.push_root(held_value);
                    let step_res = self.call_value(callback, JsValue::undefined(), &[held_value]);
                    self.restore_roots(root_mark);
                    let _ = step_res?;
                }
                Microtask::ResolveThenable {
                    promise,
                    thenable,
                    then_fn,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(promise));
                    self.push_root(thenable);
                    self.push_root(then_fn);
                    let step_res = self.run_thenable_job(promise, thenable, then_fn);
                    self.restore_roots(root_mark);
                    step_res?;
                }
            }
        }
        Ok(())
    }

    fn run_thenable_job(
        &mut self,
        promise: Handle,
        thenable: JsValue,
        then_fn: JsValue,
    ) -> EcmaResult<()> {
        let already_resolved = std::rc::Rc::new(std::cell::Cell::new(false));
        let promise_val = JsValue::from_handle(promise);
        let res_flag = std::rc::Rc::clone(&already_resolved);
        let resolve_fn = self.alloc_host_method_rooted(
            Box::new(move |vm, _this, args| {
                if res_flag.replace(true) {
                    return Ok(JsValue::undefined());
                }
                let val = args.first().copied().unwrap_or_else(JsValue::undefined);
                vm.fulfill_promise(promise, val);
                Ok(JsValue::undefined())
            }),
            &[promise_val],
        )?;
        let rej_flag = std::rc::Rc::clone(&already_resolved);
        let reject_fn = self.alloc_host_method_rooted(
            Box::new(move |vm, _this, args| {
                if rej_flag.replace(true) {
                    return Ok(JsValue::undefined());
                }
                let reason = args.first().copied().unwrap_or_else(JsValue::undefined);
                vm.reject_promise(promise, reason);
                Ok(JsValue::undefined())
            }),
            &[promise_val],
        )?;
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(promise));
        self.push_root(thenable);
        self.push_root(then_fn);
        self.push_root(resolve_fn);
        self.push_root(reject_fn);
        let call_res = self.call_value(then_fn, thenable, &[resolve_fn, reject_fn]);
        self.restore_roots(root_mark);
        if let Err(err) = call_res {
            let pending = self.pending_exception.take();
            if !already_resolved.replace(true) {
                let reason = pending
                    .or_else(|| self.error_to_js_value(&err).ok())
                    .unwrap_or_else(JsValue::undefined);
                self.reject_promise(promise, reason);
            }
        }
        Ok(())
    }

    fn run_microtask(
        &mut self,
        result_promise: Handle,
        handler: Option<JsValue>,
        value: JsValue,
        is_fulfill: bool,
    ) -> EcmaResult<()> {
        match handler {
            Some(cb) => {
                let saved = self.save_roots();
                self.push_root(JsValue::from_handle(result_promise));
                self.push_root(cb);
                self.push_root(value);
                let call_res = self.call_value(cb, JsValue::undefined(), &[value]);
                let result = match call_res {
                    Ok(out) => {
                        if let Some(h) = out.as_handle()
                            && h.kind() == HeapKind::Promise
                        {
                            let inner_state = match self.heap.get(h) {
                                Some(HeapObject::Promise(p)) => p.state.clone(),
                                _ => PromiseState::Fulfilled(JsValue::undefined()),
                            };
                            match inner_state {
                                PromiseState::Fulfilled(v) => {
                                    self.fulfill_promise(result_promise, v);
                                }
                                PromiseState::Rejected(r) => {
                                    self.reject_promise(result_promise, r);
                                }
                                PromiseState::Pending => {
                                    if let Some(HeapObject::Promise(p)) = self.heap.get_mut(h) {
                                        p.reactions.push(PromiseReaction::Then {
                                            result_promise,
                                            on_fulfilled: None,
                                            on_rejected: None,
                                        });
                                    }
                                }
                            }
                        } else {
                            self.fulfill_promise(result_promise, out);
                        }
                        Ok(())
                    }
                    Err(err) => match self.heap.alloc_string(err.to_string()) {
                        Ok(reason) => {
                            self.reject_promise(result_promise, reason);
                            Ok(())
                        }
                        Err(alloc_err) => Err(alloc_err),
                    },
                };
                self.restore_roots(saved);
                result
            }
            None => {
                if is_fulfill {
                    self.fulfill_promise(result_promise, value);
                } else {
                    self.reject_promise(result_promise, value);
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::value::JsValue;

    #[test]
    fn promise_resolver_roots_pending_promise_across_minor_and_major_gc()
    -> Result<(), crate::error::EcmaError> {
        let mut realm = crate::Realm::with_config(crate::VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..crate::VmConfig::default()
        })?;
        realm.eval(
            r#"
            globalThis.result = undefined;
            new Promise((r) => {
                globalThis.onload = () => r(42);
            }).then((v) => {
                globalThis.result = v;
            });
            "#,
        )?;
        // Heavy young-object allocation churn to trigger minor GC.
        realm.eval(
            r#"
            for (let i = 0; i < 8000; i++) {
                globalThis._junk = { a: i, b: "payload_" + i };
            }
            globalThis._junk = null;
            "#,
        )?;
        assert!(
            realm.vm().heap.minor_gc_runs() > 0,
            "expected minor GC to run during allocation churn"
        );
        // Explicit major GC.
        realm.vm_mut().collect_garbage();
        assert!(
            realm.vm().heap.native_fn_roots_len() > 0,
            "expected resolver closure to keep native_fn_roots alive"
        );
        // Now resolve the promise and drain microtasks.
        realm.eval("globalThis.onload();")?;
        realm.vm_mut().drain_microtasks()?;
        let res = realm.eval("globalThis.result;")?;
        assert_eq!(res, JsValue::from_int(42));
        // Clear the resolver reference and run major GC: verify zero leak.
        realm.eval("globalThis.onload = null;")?;
        realm.vm_mut().collect_garbage();
        assert_eq!(
            realm.vm().heap.native_fn_roots_len(),
            0,
            "expected native_fn_roots to be swept after resolver is unreachable"
        );
        Ok(())
    }

    #[test]
    fn async_and_then_chain_root_result_promise_across_minor_gc()
    -> Result<(), crate::error::EcmaError> {
        let mut realm = crate::Realm::with_config(crate::VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..crate::VmConfig::default()
        })?;
        realm.eval(
            r#"
            globalThis.asyncOut = undefined;
            globalThis.thenOut = undefined;
            const p = Promise.resolve(42);
            async function fetchData() {
                const x = await p;
                for (let i = 0; i < 8000; i++) {
                    globalThis._junk = { a: i, b: "payload_" + i };
                }
                globalThis._junk = null;
                return x + 1;
            }
            fetchData().then((v) => {
                globalThis.asyncOut = v;
            });
            Promise.resolve(10)
                .then((v) => {
                    for (let i = 0; i < 8000; i++) {
                        globalThis._junk = { a: i, b: "payload_" + i };
                    }
                    globalThis._junk = null;
                    return v + 5;
                })
                .then((v) => {
                    globalThis.thenOut = v;
                });
            "#,
        )?;
        realm.vm_mut().drain_microtasks()?;
        assert!(
            realm.vm().heap.minor_gc_runs() > 0,
            "expected minor GC to run during microtask allocation churn"
        );
        assert_eq!(realm.eval("globalThis.asyncOut;")?, JsValue::from_int(43));
        assert_eq!(realm.eval("globalThis.thenOut;")?, JsValue::from_int(15));

        realm.eval(
            r#"
            globalThis.suspendedAsyncOut = undefined;
            const pending = new Promise(r => {
                globalThis.fireAsync = () => r(100);
            });
            async function waitPending() {
                const v = await pending;
                for (let i = 0; i < 8000; i++) {
                    globalThis._junk = { a: i, b: "payload_" + i };
                }
                globalThis._junk = null;
                return v + 7;
            }
            waitPending().then((v) => {
                globalThis.suspendedAsyncOut = v;
            });
            globalThis.fireAsync();
            "#,
        )?;
        let gc_before_pending = realm.vm().heap.minor_gc_runs();
        realm.vm_mut().drain_microtasks()?;
        assert!(realm.vm().heap.minor_gc_runs() > gc_before_pending);
        assert_eq!(
            realm.eval("globalThis.suspendedAsyncOut;")?,
            JsValue::from_int(107)
        );
        Ok(())
    }
}
