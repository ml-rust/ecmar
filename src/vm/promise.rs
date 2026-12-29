//! Promise settlement, reactions, and FIFO microtask queue execution.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{AsyncGenJob, PromiseReaction, PromiseState};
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
        let is_pending = self
            .heap
            .promise(handle)
            .is_some_and(|p| matches!(p.state, PromiseState::Pending));
        if !is_pending {
            return;
        }
        if let Some(inner) = value.as_handle() {
            if inner.kind() == HeapKind::Promise && inner == handle {
                if let Ok(err_val) = self.error_to_js_value(&crate::error::EcmaError::TypeError(
                    "Chaining cycle detected for promise".into(),
                )) {
                    self.reject_promise(handle, err_val);
                }
                return;
            }
            if !matches!(
                inner.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
                let root_mark = self.save_roots();
                self.push_root(JsValue::from_handle(handle));
                self.push_root(value);
                let then_res = self.get_property(value, "then");
                match then_res {
                    Ok(then_val) if Self::is_callable_value(then_val) => {
                        self.restore_roots(root_mark);
                        self.microtasks.push_back(Microtask::ResolveThenable {
                            promise: handle,
                            thenable: value,
                            then_fn: then_val,
                        });
                        return;
                    }
                    Ok(_) => {
                        self.restore_roots(root_mark);
                    }
                    Err(err) => {
                        let reason = self
                            .pending_exception
                            .take()
                            .or_else(|| self.error_to_js_value(&err).ok())
                            .unwrap_or_else(JsValue::undefined);
                        self.reject_promise(handle, reason);
                        self.restore_roots(root_mark);
                        return;
                    }
                }
            }
        }
        self.fulfill_promise_plain(handle, value);
    }

    /// Fulfills a pending promise with `value` without reading `value.then`. Only for
    /// internal step promises, whose resolution the outer promise performs.
    pub(crate) fn fulfill_promise_plain(&mut self, handle: Handle, value: JsValue) {
        let reactions = match self.heap.promise_mut(handle) {
            Some(p) if matches!(p.state, PromiseState::Pending) => {
                p.state = PromiseState::Fulfilled(value);
                std::mem::take(&mut p.reactions)
            }
            _ => return,
        };
        for r in reactions {
            self.queue_reaction(r, value, true);
        }
    }

    /// Queues the job of one reaction of a settled promise. Async generator step links
    /// run at once, because the specification settles the request promise directly.
    fn queue_reaction(&mut self, reaction: PromiseReaction, value: JsValue, is_fulfill: bool) {
        let task = match reaction {
            PromiseReaction::AsyncGen {
                generator,
                job: job @ (AsyncGenJob::Settle { .. } | AsyncGenJob::Chain { .. }),
                ..
            } => {
                self.run_step_link(generator, job, value, is_fulfill);
                return;
            }
            PromiseReaction::AsyncGen {
                result,
                generator,
                job,
            } => Microtask::AsyncGen {
                result,
                generator,
                job,
                value,
                is_fulfill,
            },
            PromiseReaction::Forward { promise } => Microtask::ForwardPromise {
                promise,
                value,
                is_fulfill,
            },
            PromiseReaction::AllElement {
                cap_promise,
                results,
                index,
                remaining,
            } => Microtask::AllElement {
                cap_promise,
                results,
                index,
                remaining,
                value,
                is_fulfill,
            },
            PromiseReaction::Await { continuation_id } => Microtask::ResumeAsync {
                continuation_id,
                value,
                is_fulfill,
            },
            PromiseReaction::Then {
                result_promise,
                on_fulfilled,
                on_rejected,
                realm,
            } => {
                let handler = if is_fulfill {
                    on_fulfilled
                } else {
                    on_rejected
                };
                let realm = handler
                    .map(|h| self.get_function_realm(h).unwrap_or(realm))
                    .unwrap_or(realm);
                Microtask::RunReaction {
                    result_promise,
                    handler,
                    value,
                    is_fulfill,
                    realm,
                }
            }
        };
        self.microtasks.push_back(task);
    }

    /// Passes the settlement of an async generator step promise to its request.
    fn run_step_link(
        &mut self,
        generator: Handle,
        job: AsyncGenJob,
        value: JsValue,
        is_fulfill: bool,
    ) {
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(generator));
        self.push_root(value);
        if let Some(target) = job.target() {
            self.push_root(JsValue::from_handle(target));
        }
        match job {
            AsyncGenJob::Chain { to } => {
                if is_fulfill {
                    self.fulfill_promise_plain(to, value);
                } else {
                    self.reject_promise(to, value);
                    self.unhandled_rejections.retain(|(h, _)| *h != to);
                }
            }
            AsyncGenJob::Settle { out } => {
                if is_fulfill {
                    self.fulfill_promise(out, value);
                } else {
                    self.reject_promise(out, value);
                }
                crate::builtins::generator::async_gen_drain_next(self, generator);
            }
            _ => {}
        }
        self.restore_roots(root_mark);
    }

    /// Rejects a promise and enqueues any attached reactions in FIFO order.
    pub(crate) fn reject_promise(&mut self, handle: Handle, reason: JsValue) {
        let reactions = match self.heap.promise_mut(handle) {
            Some(p) if matches!(p.state, PromiseState::Pending) => {
                p.state = PromiseState::Rejected(reason);
                std::mem::take(&mut p.reactions)
            }
            _ => return,
        };
        if reactions.is_empty() {
            let root_mark = self.save_roots();
            self.push_root(JsValue::from_handle(handle));
            self.push_root(reason);
            let text = self.format_rejection_reason(reason);
            self.restore_roots(root_mark);
            self.unhandled_rejections.push((handle, text));
            return;
        }
        for r in reactions {
            self.queue_reaction(r, reason, false);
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
        let settled = match self.heap.promise(promise) {
            Some(p) => match &p.state {
                PromiseState::Pending => None,
                PromiseState::Fulfilled(v) => Some((true, *v)),
                PromiseState::Rejected(r) => Some((false, *r)),
            },
            None => Some((true, JsValue::undefined())),
        };
        if on_rejected.is_some() {
            self.unhandled_rejections.retain(|(h, _)| *h != promise);
        }
        let fallback_realm = self.current_realm;
        match settled {
            None => {
                if let Some(p) = self.heap.promise_mut(promise) {
                    p.reactions.push(PromiseReaction::Then {
                        result_promise,
                        on_fulfilled,
                        on_rejected,
                        realm: fallback_realm,
                    });
                }
            }
            Some((is_fulfill, value)) => {
                let handler = if is_fulfill {
                    on_fulfilled
                } else {
                    on_rejected
                };
                let realm = if self.realms.len() == 1 {
                    fallback_realm
                } else {
                    handler
                        .map(|h| self.get_function_realm(h).unwrap_or(fallback_realm))
                        .unwrap_or(fallback_realm)
                };
                self.microtasks.push_back(Microtask::RunReaction {
                    result_promise,
                    handler,
                    value,
                    is_fulfill,
                    realm,
                });
            }
        }
        Ok(JsValue::from_handle(result_promise))
    }

    /// Registers `reaction` on a native promise whose `then` is unobservable, or queues
    /// its job when the promise already settled. Mirrors `then` with both handlers.
    pub(crate) fn promise_react(&mut self, promise: Handle, reaction: PromiseReaction) {
        let state = match self.heap.promise(promise) {
            Some(p) => p.state.clone(),
            _ => PromiseState::Fulfilled(JsValue::undefined()),
        };
        self.unhandled_rejections.retain(|(h, _)| *h != promise);
        let (value, is_fulfill) = match state {
            PromiseState::Pending => {
                if let Some(p) = self.heap.promise_mut(promise) {
                    p.reactions.push(reaction);
                }
                return;
            }
            PromiseState::Fulfilled(v) => (v, true),
            PromiseState::Rejected(r) => (r, false),
        };
        self.queue_reaction(reaction, value, is_fulfill);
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
            && self.heap.obj(h).is_some()
        {
            let root_mark = self.save_roots();
            self.push_root(reason);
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
            self.restore_roots(root_mark);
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
        loop {
            if let Err(err) = self.check_stop_signal() {
                self.acknowledge_stop();
                return Err(err);
            }
            // Each job boundary is a safepoint. Code that only awaits never reaches a loop
            // back-edge or call safepoint, so nothing else would collect its garbage. The
            // queue is a root set, so collect before taking the next job off it.
            if !self.microtasks.is_empty() && self.needs_safepoint() {
                self.gc_safepoint()?;
            }
            let Some(task) = self.microtasks.pop_front() else {
                break;
            };
            self.microtasks_scanned_prefix = self.microtasks_scanned_prefix.saturating_sub(1);
            match task {
                Microtask::RunReaction {
                    result_promise,
                    handler,
                    value,
                    is_fulfill,
                    realm,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(result_promise));
                    if let Some(cb) = handler {
                        self.push_root(cb);
                    }
                    self.push_root(value);
                    let prev_realm = if realm != self.current_realm {
                        Some(self.switch_realm(realm))
                    } else {
                        None
                    };
                    let step_res = self.run_microtask(result_promise, handler, value, is_fulfill);
                    if let Some(prev) = prev_realm {
                        self.switch_realm(prev);
                    }
                    self.restore_roots(root_mark);
                    if let Err(err) = step_res {
                        if matches!(err, EcmaError::Timeout) {
                            self.acknowledge_stop();
                        }
                        return Err(err);
                    }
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
                    if let Err(err) = step_res {
                        if matches!(err, EcmaError::Timeout) {
                            self.acknowledge_stop();
                        }
                        return Err(err);
                    }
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
                    if let Err(err) = step_res {
                        if matches!(err, EcmaError::Timeout) {
                            self.acknowledge_stop();
                        }
                        return Err(err);
                    }
                }
                Microtask::AsyncGen {
                    result,
                    generator,
                    job,
                    value,
                    is_fulfill,
                } => {
                    let root_mark = self.save_roots();
                    if let Some(result) = result {
                        self.push_root(JsValue::from_handle(result));
                    }
                    self.push_root(JsValue::from_handle(generator));
                    self.push_root(value);
                    let outcome = crate::builtins::generator::run_async_gen_job(
                        self, generator, job, value, is_fulfill,
                    );
                    if let Some(result) = result {
                        match outcome {
                            // The capability of an async-from-sync iterator resolves
                            // like any promise.
                            Ok(v) if matches!(job, AsyncGenJob::FromSync { .. }) => {
                                self.fulfill_promise(result, v);
                            }
                            Ok(v) => match v.as_handle() {
                                // The next step promise: settle `result` with it.
                                Some(step) if step.kind() == HeapKind::Promise => {
                                    self.push_root(v);
                                    self.promise_react(
                                        step,
                                        PromiseReaction::AsyncGen {
                                            result: None,
                                            generator,
                                            job: AsyncGenJob::Chain { to: result },
                                        },
                                    );
                                }
                                _ => self.fulfill_promise_plain(result, v),
                            },
                            Err(err) => {
                                let reason = match self.pending_exception.take() {
                                    Some(exc) => exc,
                                    None => self.error_to_js_value(&err)?,
                                };
                                self.reject_promise(result, reason);
                            }
                        }
                    }
                    self.restore_roots(root_mark);
                }
                Microtask::ForwardPromise {
                    promise,
                    value,
                    is_fulfill,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(promise));
                    self.push_root(value);
                    if is_fulfill {
                        self.fulfill_promise(promise, value);
                    } else {
                        self.reject_promise(promise, value);
                    }
                    self.restore_roots(root_mark);
                }
                Microtask::AllElement {
                    cap_promise,
                    results,
                    index,
                    remaining,
                    value,
                    is_fulfill,
                } => {
                    let root_mark = self.save_roots();
                    self.push_root(JsValue::from_handle(cap_promise));
                    self.push_root(JsValue::from_handle(results));
                    self.push_root(value);
                    if is_fulfill {
                        let mut wrote = false;
                        if let Some(mut elems) = self.heap.array_mut(results)
                            && elems.set(index as usize, value)
                        {
                            wrote = true;
                        }
                        if wrote && value.as_handle().is_some() {
                            self.heap.write_barrier(results.index() as usize);
                        }
                        let left = remaining.get().saturating_sub(1);
                        remaining.set(left);
                        if left == 0 {
                            self.fulfill_promise(cap_promise, JsValue::from_handle(results));
                        }
                    } else {
                        self.reject_promise(cap_promise, value);
                    }
                    self.restore_roots(root_mark);
                }
            }
        }
        Ok(())
    }

    fn set_resolving_fn_meta(&mut self, fn_val: JsValue) -> EcmaResult<()> {
        let Some(h) = fn_val.as_handle() else {
            return Ok(());
        };
        let bag = self.resolve_prop_target(h)?;
        let desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = self.heap.define_property(
            bag,
            "length",
            JsValue::from_int(1),
            desc,
            &mut self.shapes,
        )?;
        let name_val = self.heap.alloc_string("")?;
        let _ = self
            .heap
            .define_property(bag, "name", name_val, desc, &mut self.shapes)?;
        Ok(())
    }
    fn run_thenable_job(
        &mut self,
        promise: Handle,
        thenable: JsValue,
        then_fn: JsValue,
    ) -> EcmaResult<()> {
        if let Some(source) = thenable.as_handle()
            && crate::builtins::then_is_unobservable(self, source, then_fn)
        {
            self.promise_react(source, PromiseReaction::Forward { promise });
            return Ok(());
        }
        let root_mark = self.save_roots();
        let promise_val = JsValue::from_handle(promise);
        self.push_root(promise_val);
        self.push_root(thenable);
        self.push_root(then_fn);
        let already_resolved = std::rc::Rc::new(std::cell::Cell::new(false));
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
        self.push_root(resolve_fn);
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
        self.push_root(reject_fn);
        self.set_resolving_fn_meta(resolve_fn)?;
        self.set_resolving_fn_meta(reject_fn)?;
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
                // `drain_microtasks` already roots `result_promise`, `cb`, and `value`.
                let call_res = self.call_value(cb, JsValue::undefined(), &[value]);
                match call_res {
                    Ok(out) => {
                        self.fulfill_promise(result_promise, out);
                        Ok(())
                    }
                    Err(err) => {
                        let reason = self
                            .pending_exception
                            .take()
                            .or_else(|| self.error_to_js_value(&err).ok())
                            .unwrap_or_else(JsValue::undefined);
                        self.reject_promise(result_promise, reason);
                        Ok(())
                    }
                }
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
        // Built-in resolving functions reference their promise from the native table.
        let resolvers = |realm: &crate::Realm| {
            realm
                .vm()
                .natives
                .iter()
                .filter(|n| matches!(n, crate::vm::NativeCallable::PromiseResolve { .. }))
                .count()
        };
        realm.vm_mut().collect_garbage();
        let resolvers_before = resolvers(&realm);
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
        assert_eq!(
            resolvers(&realm),
            resolvers_before + 1,
            "expected the captured resolver to stay alive"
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
            resolvers(&realm),
            resolvers_before,
            "expected the resolver to be swept once unreachable"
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
