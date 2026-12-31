//! Run JavaScript, expose Rust functions and manage queued callbacks with [`Realm`].

use std::sync::Arc;

use crate::builtins::install_builtins;
pub use crate::bytecode::ScriptOrigin;
use crate::error::{EcmaError, EcmaResult, EvalPhase};
use crate::modules::ModuleLoader;
use crate::property::{HostCollection, HostData, PropertyAttributes};
use crate::shape::ShapeTable;
use crate::value::{Handle, JsValue};
use crate::vm::{
    ConsoleEntry, HostDataFn, HostFn, HostMethodFn, JitDetailStatsSnapshot, OptFnCodeSize, RealmId,
    Vm, VmConfig, VmStats,
};
pub use crate::vm::{FastGetterFn, FastGetterSpec, FastHostFn, FastHostSpec};

/// A JavaScript environment with its own global variables and heap.
///
/// Reuse a realm to share definitions between scripts. Create another one
/// for independent state. Realms share the host process and provide no
/// security boundary for untrusted code.
pub struct Realm {
    vm: Vm,
}

impl std::fmt::Debug for Realm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Realm").field("vm", &self.vm).finish()
    }
}

impl Realm {
    /// Creates a new realm with default heap, fuel, and Tier-1 thresholds.
    pub fn new() -> EcmaResult<Self> {
        Self::with_config(VmConfig::default())
    }

    /// Creates a new realm using the supplied [`VmConfig`].
    pub fn with_config(mut config: VmConfig) -> EcmaResult<Self> {
        const BOOTSTRAP_HEADROOM: usize = 4 * 1024 * 1024;
        let user_limit = config.max_heap_bytes;
        config.max_heap_bytes = user_limit.saturating_add(BOOTSTRAP_HEADROOM);
        let mut vm = Vm::new(config);
        install_builtins(&mut vm)?;
        if vm.cur_realm.global_this.is_undefined() {
            let g = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            vm.heap.mark_global_object(g);
            let gv = JsValue::from_handle(g);
            vm.cur_realm.global_this = gv;
            vm.cur_realm.globals.insert("globalThis".into(), gv);
        }
        let cap = vm.heap.live_bytes().saturating_add(user_limit);
        vm.heap.set_max_heap_bytes(cap);
        Ok(Self { vm })
    }

    /// Runs a script and returns its completion value, often the last expression.
    ///
    /// Evaluate modules with [`Self::eval_module`]. Call [`Self::drain_microtasks`]
    /// separately to run pending Promise callbacks.
    pub fn eval(&mut self, source: &str) -> EcmaResult<JsValue> {
        self.vm.eval_source(source)
    }

    /// Runs a shared script source, retaining its `Arc<str>` allocation in the script cache
    /// without copying.
    pub fn eval_shared(&mut self, source: Arc<str>) -> EcmaResult<JsValue> {
        self.vm.eval_source_shared(source)
    }

    /// Runs a script with an explicit [`ScriptOrigin`] for stack trace locations.
    pub fn eval_with_origin(&mut self, source: &str, origin: ScriptOrigin) -> EcmaResult<JsValue> {
        self.vm.eval_with_origin(source, origin)
    }

    /// Runs a shared script source with an explicit [`ScriptOrigin`] for stack trace locations.
    pub fn eval_shared_with_origin(
        &mut self,
        source: Arc<str>,
        origin: ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.vm.eval_shared_with_origin(source, origin)
    }

    /// Turns GC stress mode on or off (runs a full GC at every collecting allocation).
    pub fn set_gc_stress(&mut self, on: bool) {
        self.vm.heap.set_gc_stress(on);
    }

    /// Enables or disables post-minor-GC verification of outgoing edges from live `Old` cells.
    #[cfg(any(test, feature = "gc-verify-edges"))]
    pub fn set_verify_minor_gc_edges(&mut self, enabled: bool) {
        self.vm.set_verify_minor_gc_edges(enabled);
    }

    /// Runs a script and returns its completion value, or the [`EvalPhase`] and
    /// [`EcmaError`] if parsing, compilation, or evaluation fails.
    pub fn eval_with_phase(&mut self, source: &str) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.vm.eval_source_with_phase(source)
    }

    /// Runs a shared script source, retaining its `Arc<str>` allocation in the script cache
    /// without copying, and reporting the [`EvalPhase`] on failure.
    pub fn eval_shared_with_phase(
        &mut self,
        source: Arc<str>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.vm.eval_source_shared_with_phase(source)
    }

    /// Returns the identifier of the currently active realm.
    #[inline]
    pub fn current_realm(&self) -> RealmId {
        self.vm.current_realm()
    }

    /// Returns the realm that called into the running native function.
    ///
    /// See [`Vm::caller_realm`].
    #[inline]
    pub fn caller_realm(&self) -> RealmId {
        self.vm.caller_realm()
    }

    /// Creates a new isolated realm sharing this VM's heap, shapes, and caches.
    pub fn create_realm(&mut self) -> EcmaResult<RealmId> {
        self.vm.create_realm()
    }

    /// Detaches and schedules reclamation of `id`. Returns `false` if invalid or root.
    pub fn drop_realm(&mut self, id: RealmId) -> bool {
        self.vm.drop_realm(id)
    }

    /// Runs `f` with `id` installed as the current realm, restoring the previous realm on exit.
    pub fn with_realm<R>(
        &mut self,
        id: RealmId,
        f: impl FnOnce(&mut Vm) -> EcmaResult<R>,
    ) -> EcmaResult<R> {
        self.vm.with_realm(id, f)
    }

    /// Evaluates `source` inside realm `id`.
    pub fn eval_in_realm(&mut self, id: RealmId, source: &str) -> EcmaResult<JsValue> {
        self.vm.eval_in_realm(id, source)
    }

    /// Evaluates a shared `source` inside realm `id` without copying it into the script cache.
    pub fn eval_in_realm_shared(&mut self, id: RealmId, source: Arc<str>) -> EcmaResult<JsValue> {
        self.vm.eval_in_realm_shared(id, source)
    }

    /// Evaluates `source` inside realm `id` with an explicit [`ScriptOrigin`].
    pub fn eval_in_realm_with_origin(
        &mut self,
        id: RealmId,
        source: &str,
        origin: ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.vm.eval_in_realm_with_origin(id, source, origin)
    }

    /// Evaluates a shared `source` inside realm `id` with an explicit [`ScriptOrigin`].
    pub fn eval_in_realm_shared_with_origin(
        &mut self,
        id: RealmId,
        source: Arc<str>,
        origin: ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.vm.eval_in_realm_shared_with_origin(id, source, origin)
    }

    /// Evaluates `source` inside realm `id`, reporting the [`EvalPhase`] on failure.
    pub fn eval_in_realm_with_phase(
        &mut self,
        id: RealmId,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.vm.eval_in_realm_with_phase(id, source)
    }

    /// Evaluates a shared `source` inside realm `id` without copying it into the script cache,
    /// reporting the [`EvalPhase`] on failure.
    pub fn eval_in_realm_shared_with_phase(
        &mut self,
        id: RealmId,
        source: Arc<str>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.vm.eval_in_realm_shared_with_phase(id, source)
    }

    /// Stores opaque host data typed as `T` on realm `id`. Returns `false` if unavailable.
    pub fn set_realm_data<T: std::any::Any + 'static>(&mut self, id: RealmId, data: T) -> bool {
        self.vm.set_realm_data(id, data)
    }

    /// Returns a shared reference to the host data stored on realm `id`, if present and typed `T`.
    pub fn realm_data<T: std::any::Any + 'static>(&self, id: RealmId) -> Option<&T> {
        self.vm.realm_data::<T>(id)
    }

    /// Returns a mutable reference to the host data stored on realm `id`, if present and typed `T`.
    pub fn realm_data_mut<T: std::any::Any + 'static>(&mut self, id: RealmId) -> Option<&mut T> {
        self.vm.realm_data_mut::<T>(id)
    }

    /// Returns the global object of realm `id`, or `None` if `id` is not live.
    #[inline]
    pub fn realm_global(&self, id: RealmId) -> Option<JsValue> {
        self.vm.realm_global(id)
    }

    /// Returns the persistent global proxy object for realm `id`.
    pub fn global_proxy(&mut self, id: RealmId) -> EcmaResult<JsValue> {
        self.vm.global_proxy(id)
    }

    /// Re-targets `proxy` to delegate to `new_realm` while keeping its identity stable.
    pub fn navigate_global_proxy(&mut self, proxy: JsValue, new_realm: RealmId) -> EcmaResult<()> {
        self.vm.navigate_global_proxy(proxy, new_realm)
    }

    /// Installs or clears the host [`ModuleLoader`] for ES module imports.
    pub fn set_module_loader(&mut self, loader: Option<Box<dyn ModuleLoader>>) {
        self.vm.set_module_loader(loader);
    }

    /// Evicts a single cached ES module by its resolved URL. Returns `true` if it was present.
    pub fn evict_module(&mut self, url: &str) -> bool {
        self.vm.evict_module(url)
    }

    /// Evicts all cached ES modules whose resolved URL starts with `prefix`.
    /// Returns the number of evicted entries.
    pub fn evict_modules_with_prefix(&mut self, prefix: &str) -> usize {
        self.vm.evict_modules_with_prefix(prefix)
    }

    /// Clears all cached ES module namespaces from this realm. Returns the number of evicted entries.
    pub fn clear_modules(&mut self) -> usize {
        self.vm.clear_modules()
    }

    /// Parses, links, and evaluates an ES module source string at `url`.
    ///
    /// Returns the module's live namespace object.
    pub fn eval_module(&mut self, url: &str, source: &str) -> EcmaResult<JsValue> {
        self.vm.eval_module(url, source)
    }

    /// Parses, links, and evaluates a shared ES module source at `url`, retaining its
    /// `Arc<str>` allocation in the script cache without copying.
    pub fn eval_module_shared(&mut self, url: &str, source: Arc<str>) -> EcmaResult<JsValue> {
        self.vm.eval_module_shared(url, source)
    }

    /// Parses, links, and evaluates an ES module source string at `url`,
    /// reporting the [`EvalPhase`] if an error occurs.
    ///
    /// Returns the module's live namespace object.
    pub fn eval_module_with_phase(
        &mut self,
        url: &str,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.vm.eval_module_with_phase(url, source)
    }

    /// Parses, links, and evaluates a shared ES module source at `url`, retaining its
    /// `Arc<str>` allocation in the script cache without copying, and reporting the
    /// [`EvalPhase`] if an error occurs.
    pub fn eval_module_shared_with_phase(
        &mut self,
        url: &str,
        source: Arc<str>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.vm.eval_module_shared_with_phase(url, source)
    }

    /// Starts loading and evaluating an ES module whose entry source is already available.
    ///
    /// Static dependencies are requested through [`ModuleLoader::request`], allowing any
    /// dependency to return [`crate::ModuleSource::Pending`]. Returns a Promise that settles once
    /// the reachable static graph finishes loading and evaluating.
    pub fn start_module(&mut self, url: &str, source: &str) -> EcmaResult<JsValue> {
        self.vm.start_module(url, source)
    }

    /// Starts loading and evaluating an ES module whose shared entry source is already available,
    /// retaining its `Arc<str>` allocation without copying.
    pub fn start_module_shared(&mut self, url: &str, source: Arc<str>) -> EcmaResult<JsValue> {
        self.vm.start_module_shared(url, source)
    }

    /// Completes a previously pending [`ModuleLoader::request`] for `(resolved, import_type)`.
    ///
    /// Call this outside a running turn. One `finish_module_load` call answers **all** live
    /// realms waiting for `(resolved, import_type)`—a host with multiple fetches for one URL
    /// makes only **one** `finish_module_load` call.
    ///
    /// The arrived source or error is stored into every waiting realm first, and each realm is
    /// then advanced. If any realm returns an error (such as [`EcmaError::Timeout`]), the first
    /// error is returned after all waiting realms have been processed.
    ///
    /// Returns `Ok(())` and does nothing if the request was cancelled by realm teardown or
    /// module eviction.
    pub fn finish_module_load(
        &mut self,
        resolved: &str,
        import_type: Option<&str>,
        result: EcmaResult<String>,
    ) -> EcmaResult<()> {
        self.vm.finish_module_load(resolved, import_type, result)
    }

    /// Completes a previously pending [`ModuleLoader::request`] for `(resolved, import_type)`
    /// with a shared `Arc<str>` source, sharing the same allocation across all waiting realms
    /// and the script cache without copying.
    pub fn finish_module_load_shared(
        &mut self,
        resolved: &str,
        import_type: Option<&str>,
        result: EcmaResult<Arc<str>>,
    ) -> EcmaResult<()> {
        self.vm
            .finish_module_load_shared(resolved, import_type, result)
    }

    /// Detaches an `ArrayBuffer`, clearing its backing store and marking it dirty.
    pub fn detach_array_buffer(&mut self, value: JsValue) -> EcmaResult<()> {
        self.vm.detach_array_buffer(value)
    }

    /// Takes and clears the pending thrown exception value, if any.
    pub fn take_pending_exception(&mut self) -> Option<JsValue> {
        self.vm.take_pending_exception()
    }

    /// Runs queued jobs, including Promise callbacks, in the order they were added.
    ///
    /// A callback may queue additional jobs. This call does not drive network
    /// requests or timers supplied by your application.
    pub fn drain_microtasks(&mut self) -> EcmaResult<()> {
        self.vm.drain_microtasks()
    }

    /// Registers a Rust host callback as a global binding in this realm.
    pub fn register_host_fn(&mut self, name: &str, f: HostFn) -> EcmaResult<()> {
        self.vm.register_host_fn(name, f)
    }

    /// Allocates a `this`-receiving host method callable.
    pub fn alloc_host_method(&mut self, f: HostMethodFn) -> EcmaResult<JsValue> {
        self.vm.alloc_host_method(f)
    }

    /// Allocates a re-entrant host function with attached [`HostData`], `name`, and `length`.
    pub fn alloc_host_fn_with_data(
        &mut self,
        f: HostDataFn,
        data: Box<dyn HostData>,
        name: &str,
        length: usize,
    ) -> EcmaResult<JsValue> {
        self.vm.alloc_host_fn_with_data(f, data, name, length)
    }

    /// Allocates a `this`-receiving host method callable with extra GC roots.
    ///
    /// [`JsValue`] handles are GC-managed and not automatically rooted in Rust locals across
    /// JS calls or allocations. Use this for long-lived references captured by host methods,
    /// or [`Vm::with_gc_roots`] for temporary locals.
    pub fn alloc_host_method_rooted(
        &mut self,
        f: HostMethodFn,
        roots: &[JsValue],
    ) -> EcmaResult<JsValue> {
        self.vm.alloc_host_method_rooted(f, roots)
    }

    /// Attaches a `this`-receiving host method onto an object or prototype.
    pub fn register_host_method(
        &mut self,
        target: Handle,
        name: &str,
        f: HostMethodFn,
    ) -> EcmaResult<()> {
        self.vm.register_host_method(target, name, f)
    }

    /// Sets the embedder internal slot for `obj`.
    pub fn set_embedder_slot(&mut self, obj: Handle, val: u64) {
        self.vm.set_embedder_slot(obj, val);
    }

    /// Reads the embedder internal slot for `obj`, returning `0` if unset.
    pub fn get_embedder_slot(&self, obj: Handle) -> u64 {
        self.vm.get_embedder_slot(obj)
    }

    /// Allocates a V8-style fast-path host method paired with its `slow` fallback closure.
    ///
    /// # Safety
    /// See [`Vm::alloc_host_method_fast`].
    #[allow(unsafe_code)]
    pub unsafe fn alloc_host_method_fast(
        &mut self,
        slow: HostMethodFn,
        fast: FastHostSpec,
    ) -> EcmaResult<JsValue> {
        // SAFETY: Caller upholds `Vm::alloc_host_method_fast`.
        #[allow(unsafe_code)]
        unsafe {
            self.vm.alloc_host_method_fast(slow, fast)
        }
    }

    /// Attaches a V8-style fast-path host method onto an object or prototype.
    ///
    /// # Safety
    /// See [`Vm::register_host_method_fast`].
    #[allow(unsafe_code)]
    pub unsafe fn register_host_method_fast(
        &mut self,
        target: Handle,
        name: &str,
        slow: HostMethodFn,
        fast: FastHostSpec,
    ) -> EcmaResult<()> {
        // SAFETY: Caller upholds `Vm::register_host_method_fast`.
        #[allow(unsafe_code)]
        unsafe {
            self.vm.register_host_method_fast(target, name, slow, fast)
        }
    }

    /// Allocates a V8-style fast-path host getter paired with its `slow` fallback closure.
    ///
    /// # Safety
    /// See [`Vm::alloc_host_getter_fast`].
    #[allow(unsafe_code)]
    pub unsafe fn alloc_host_getter_fast(
        &mut self,
        slow: HostMethodFn,
        fast: FastGetterSpec,
    ) -> EcmaResult<JsValue> {
        // SAFETY: Caller upholds `Vm::alloc_host_getter_fast`.
        #[allow(unsafe_code)]
        unsafe {
            self.vm.alloc_host_getter_fast(slow, fast)
        }
    }

    /// Creates a native host constructor paired with a fresh `.prototype` object.
    ///
    /// Returns `(constructor_handle, prototype_handle)`.
    pub fn create_constructor(&mut self, ctor: HostMethodFn) -> EcmaResult<(Handle, Handle)> {
        self.vm.create_constructor(ctor)
    }

    /// Creates a native host constructor, registers it globally under `name`,
    /// and returns its `.prototype` handle.
    pub fn register_constructor(&mut self, name: &str, ctor: HostMethodFn) -> EcmaResult<Handle> {
        self.vm.register_constructor(name, ctor)
    }

    /// Defines a data property with explicit attributes on `obj`.
    pub fn define_property(
        &mut self,
        obj: Handle,
        key: &str,
        value: JsValue,
        attrs: PropertyAttributes,
    ) -> EcmaResult<()> {
        self.vm.define_property(obj, key, value, attrs)
    }

    /// Defines an accessor property (getter and/or setter) on `obj`.
    pub fn define_accessor(
        &mut self,
        obj: Handle,
        key: &str,
        getter: Option<JsValue>,
        setter: Option<JsValue>,
        attrs: PropertyAttributes,
    ) -> EcmaResult<()> {
        self.vm.define_accessor(obj, key, getter, setter, attrs)
    }

    /// Attaches opaque Rust [`HostData`] to an ordinary object.
    pub fn set_host_data(&mut self, obj: Handle, data: Box<dyn HostData>) -> EcmaResult<()> {
        self.vm.set_host_data(obj, data)
    }

    /// Returns a typed shared reference to the [`HostData`] attached to `obj`.
    pub fn host_data<T: HostData>(&self, obj: Handle) -> Option<&T> {
        self.vm.host_data::<T>(obj)
    }

    /// Returns a typed mutable reference to the [`HostData`] attached to `obj`.
    pub fn host_data_mut<T: HostData>(&mut self, obj: Handle) -> Option<&mut T> {
        self.vm.host_data_mut::<T>(obj)
    }

    /// Attaches a [`HostCollection`] to an ordinary object and converts it to
    /// dictionary mode so normal shape inline caches do not bypass collection hooks.
    pub fn set_host_collection(
        &mut self,
        obj: Handle,
        coll: std::rc::Rc<dyn HostCollection>,
    ) -> EcmaResult<()> {
        self.vm.set_host_collection(obj, coll)
    }

    /// Returns a cloned [`Rc`](std::rc::Rc) handle to the [`HostCollection`] attached to `obj`.
    #[inline]
    pub fn host_collection_rc(&self, obj: Handle) -> Option<std::rc::Rc<dyn HostCollection>> {
        self.vm.host_collection_rc(obj)
    }

    /// Enqueues a standalone callback onto the FIFO microtask queue.
    pub fn enqueue_microtask(&mut self, callback: JsValue) {
        self.vm.enqueue_microtask(callback);
    }

    /// Returns a cloneable, `Send + Sync` handle for requesting stops from another thread.
    #[inline]
    pub fn stop_handle(&self) -> crate::StopHandle {
        self.vm.stop_handle()
    }

    /// Starts a new turn, clears any pending stop bit, and returns its turn identifier.
    #[inline]
    pub fn begin_turn(&mut self) -> u64 {
        self.vm.begin_turn()
    }

    /// Ends the current turn, invalidating its identifier and clearing any pending stop bit.
    #[inline]
    pub fn end_turn(&mut self) {
        self.vm.end_turn();
    }

    /// Returns the active turn identifier.
    #[inline]
    pub fn current_turn(&self) -> u64 {
        self.vm.current_turn()
    }

    /// Runs tracing mark-sweep garbage collection and returns bytes reclaimed.
    pub fn collect_garbage(&mut self) -> usize {
        self.vm.collect_garbage()
    }

    /// Returns the shortest retaining path from a GC root to `target` using the
    /// same root set and edge traversal as a full GC, or `None` if unreachable.
    pub fn retaining_path(&self, target: JsValue) -> Option<Vec<crate::RetainEdge>> {
        self.vm.retaining_path(target)
    }

    /// Captures a snapshot of `obj`'s own properties, descriptors, `[[Prototype]]`,
    /// and extensible/frozen flags.
    pub fn own_property_snapshot(&mut self, obj: Handle) -> EcmaResult<crate::OwnPropertySnapshot> {
        self.vm.own_property_snapshot(obj)
    }

    /// Restores `snap.target()` to the exact state captured in `snap`.
    /// Writes nothing when nothing changed; otherwise updates all dependent VM/JIT caches.
    pub fn restore_own_properties(&mut self, snap: &crate::OwnPropertySnapshot) -> EcmaResult<()> {
        self.vm.restore_own_properties(snap)
    }

    /// Returns the number of live heap bytes currently accounted against the cap.
    #[inline]
    pub fn live_bytes(&self) -> usize {
        self.vm.heap.live_bytes()
    }

    /// Returns tracked off-heap function data bytes (counted in the full-GC trigger only).
    #[inline]
    pub fn external_bytes(&self) -> usize {
        self.vm.external_bytes()
    }

    /// Returns total heap bytes owned by inline property caches across all live prototypes.
    #[inline]
    pub fn total_ic_memory_bytes(&self) -> usize {
        self.vm.total_ic_memory_bytes()
    }

    /// Returns a read-only snapshot of internal VM and GC memory usage.
    #[inline]
    pub fn memory_breakdown(&self) -> crate::vm::MemoryBreakdown {
        self.vm.memory_breakdown()
    }

    /// Returns the tracked heap limit including the cost of built-in objects.
    /// This limit covers only part of the memory used by the host process.
    #[inline]
    pub fn max_heap_bytes(&self) -> usize {
        self.vm.heap.max_heap_bytes()
    }

    /// Sets the remaining cooperative fuel budget.
    #[inline]
    pub fn set_fuel(&mut self, fuel: u64) {
        self.vm.set_fuel(fuel);
    }

    /// Sets the native OS thread stack size budget in bytes for the stack guard (`0` = default 8 MiB).
    #[inline]
    pub fn set_native_stack_size(&mut self, bytes: usize) {
        self.vm.set_native_stack_size(bytes);
    }

    /// Requests native JavaScript compilation or switches back to bytecode.
    /// Enabling compilation requires the `jit` feature and permission to
    /// allocate executable memory. See [`Vm::set_jit_enabled`].
    #[inline]
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        self.vm.set_jit_enabled(enabled);
    }

    /// Returns the remaining cooperative fuel budget.
    #[inline]
    pub fn fuel(&self) -> u64 {
        self.vm.fuel
    }

    /// Returns accumulated VM execution telemetry.
    #[inline]
    pub fn stats(&self) -> VmStats {
        self.vm.stats()
    }

    /// Installs or clears a test-only function name that forces a panic inside Cranelift compilation.
    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn set_test_compile_panic_fn(name: Option<&str>) {
        crate::jit::cranelift::set_test_compile_panic_fn(name);
    }

    /// Returns up to `limit` largest Cranelift-compiled functions, sorted descending by code size.
    #[inline]
    pub fn largest_optimized_fns(&self, limit: usize) -> Vec<OptFnCodeSize> {
        self.vm.largest_optimized_fns(limit)
    }

    /// Returns whether detailed `JITSTATS=1` telemetry collection is enabled.
    #[inline]
    pub fn jit_stats_enabled(&self) -> bool {
        self.vm.jit_stats_enabled()
    }

    /// Enables or disables detailed `JITSTATS` telemetry collection on this realm.
    #[inline]
    pub fn set_jit_stats_enabled(&mut self, enabled: bool) {
        self.vm.set_jit_stats_enabled(enabled);
    }

    /// Returns a snapshot of detailed `JITSTATS=1` telemetry, if enabled.
    #[inline]
    pub fn jit_detail_stats_snapshot(&self) -> Option<JitDetailStatsSnapshot> {
        self.vm.jit_detail_stats_snapshot()
    }

    /// Formats the detailed `JITSTATS=1` summary report, if enabled.
    #[inline]
    pub fn format_jit_detail_stats(&self) -> Option<String> {
        self.vm.format_jit_detail_stats()
    }

    /// Returns the number of dead function IDs currently pinned because live or retired
    /// compiled code still embeds them as constants.
    #[inline]
    pub fn pinned_dead_proto_count(&self) -> usize {
        self.vm.pinned_dead_proto_count()
    }

    /// Returns total bytes held by prototype validity cells in this realm.
    #[inline]
    pub fn validity_cell_bytes(&self) -> usize {
        self.vm.validity_cell_bytes()
    }

    /// Formats a [`JsValue`] into its human-readable ECMAScript string form.
    pub fn format_value(&self, val: JsValue) -> String {
        self.vm.format_value(val)
    }

    /// Returns captured console messages in order, including earlier evaluations.
    /// The host decides whether to print them or forward them to another log.
    #[inline]
    pub fn console_output(&self) -> &[ConsoleEntry] {
        &self.vm.console
    }

    /// Borrows the realm's hidden-class [`ShapeTable`].
    #[inline]
    pub fn shapes(&self) -> &ShapeTable {
        &self.vm.shapes
    }

    /// Borrows the underlying [`Vm`].
    #[inline]
    pub fn vm(&self) -> &Vm {
        &self.vm
    }

    /// Mutably borrows the underlying [`Vm`].
    #[inline]
    pub fn vm_mut(&mut self) -> &mut Vm {
        &mut self.vm
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn set_jit_clock_for_test(&mut self, clock_fn: fn() -> u64) {
        self.vm.jit_clock_fn = clock_fn;
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn compiled_opt_bytes_for_test(&self, name: &str) -> Option<Vec<u8>> {
        for (pid, proto) in self.vm.protos.iter().enumerate() {
            if proto.name.as_deref() == Some(name)
                && let Some(Some(entry)) = self.vm.jit_table.get(pid)
                && let Some(compiled) = entry.compiled.as_deref()
                && compiled.used_opt()
            {
                return Some(compiled.code_bytes().to_vec());
            }
        }
        None
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn proto_id_by_name_for_test(&self, name: &str) -> Option<u32> {
        self.vm
            .protos
            .iter()
            .position(|p| p.name.as_deref() == Some(name))
            .map(|i| i as u32)
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn proto_hotness_for_test(&self, proto_id: u32) -> Option<u32> {
        self.vm.protos.get(proto_id as usize).map(|p| p.hotness)
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn set_proto_hotness_for_test(&mut self, proto_id: u32, hotness: u32) {
        if let Some(p) = self.vm.protos.get_mut(proto_id as usize) {
            p.hotness = hotness;
            p.compile_countdown = 0;
        }
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn insert_osr_no_room_placeholder_for_test(&mut self, proto_id: u32, entry_pc: u32) {
        self.vm.mark_osr_unboxed_no_room(&(proto_id, entry_pc));
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn mark_proto_no_room_for_test(&mut self, proto_id: u32) {
        self.vm.mark_proto_no_room(proto_id);
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn evict_proto_for_test(&mut self, proto_id: u32) -> u64 {
        let idx = proto_id as usize;
        let epoch = self.vm.code_cleanup_epoch;
        let now = self.vm.jit_clock_now_ms();
        self.vm.last_code_reclaim_ms = now;
        if let Some(Some(entry)) = self.vm.jit_table.get_mut(idx) {
            entry.compiled = None;
            entry.optimized = false;
            entry.fast_execs = 0;
            entry.used = false;
            entry.evicted_in_cleanup_epoch = Some(epoch);
            entry.no_room_cleanup_epoch = None;
        }
        if let Some(target) = self.vm.jit_direct_targets.get_mut(idx) {
            *target = crate::jit::runtime::DirectCallTarget::default();
        }
        if let Some(p) = self.vm.protos.get_mut(idx) {
            p.compile_countdown = 0;
        }
        now
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn reclaim_code_for_test(&mut self) {
        self.vm.reclaim_code();
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn code_reclaim_wait_ms_for_test(&self) -> u64 {
        self.vm.code_reclaim_wait_ms
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn set_code_cache_full_for_test(&mut self, full: bool, wait_ms: u64) {
        self.vm.code_cache_full = full;
        self.vm.code_reclaim_wait_ms = wait_ms;
        self.vm.code_reclaim_first_full_pending = false;
        self.vm.last_code_reclaim_ms = self.vm.jit_clock_now_ms();
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn poll_code_reclaim_timer_for_test(&mut self) {
        self.vm.poll_code_reclaim_timer();
    }

    #[doc(hidden)]
    #[cfg(feature = "jit")]
    pub fn code_reclaim_due_for_test(&self) -> bool {
        self.vm.code_reclaim_due
    }
}
