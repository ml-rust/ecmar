//! Per-realm execution state owned by [`crate::vm::Vm`].

use std::any::Any;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use super::{LastRegExpMatch, ValidityCell};
use crate::builtins::regexp_fast::RegExpFast;
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::heap::{FAST_ARRAY_ITER_SLOTS, FastArrayIter};
use crate::ic::BUILTIN_ID_COUNT;
use crate::value::{Handle, JsValue};

/// Lazy built-in group bit: `Temporal`.
pub(crate) const LAZY_TEMPORAL: u16 = 1 << 0;
/// Lazy built-in group bit: `Intl`.
pub(crate) const LAZY_INTL: u16 = 1 << 1;
/// Lazy built-in group bit: `DisposableStack`, `AsyncDisposableStack`, `SuppressedError`.
pub(crate) const LAZY_DISPOSABLE: u16 = 1 << 2;
/// Lazy built-in group bit: `WeakMap`, `WeakSet`, `WeakRef`, `FinalizationRegistry`.
pub(crate) const LAZY_WEAK: u16 = 1 << 3;
/// Lazy built-in group bit: `BigInt`.
pub(crate) const LAZY_BIGINT: u16 = 1 << 4;
/// Lazy built-in group bit: `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Atomics`, TypedArrays.
pub(crate) const LAZY_TYPED_ARRAY: u16 = 1 << 5;
/// Lazy built-in group bit: `Proxy`, `Reflect`.
pub(crate) const LAZY_PROXY: u16 = 1 << 6;
/// Lazy built-in group bit: `Date`.
pub(crate) const LAZY_DATE: u16 = 1 << 7;
/// Lazy built-in group bit: `ShadowRealm`.
pub(crate) const LAZY_SHADOW_REALM: u16 = 1 << 8;
/// Mask with all lazy built-in groups installed.
pub(crate) const LAZY_ALL: u16 = (1 << 9) - 1;

/// Per-realm state swapped into [`crate::vm::Vm::cur_realm`] when switching realms.
pub(crate) struct RealmState {
    // ── Globals ────────────────────────────────────────────────────────────────
    /// Global environment bindings.
    pub(crate) globals: FxHashMap<String, JsValue>,
    /// Top-level script `const` binding names.
    pub(crate) global_consts: FxHashSet<String>,
    /// Top-level classic script `let`/`const`/`class` declaration names.
    pub(crate) global_lex_decls: FxHashSet<String>,
    /// Top-level classic script `var`/`function` declaration names (including Annex B hoisted block functions).
    pub(crate) global_var_decls: FxHashSet<String>,
    /// Cached `globalThis` value (`JsValue::undefined()` until initialized).
    pub(crate) global_this: JsValue,
    /// Global property names redefined on `globalThis` as accessors or non-writable data.
    pub(crate) global_non_plain: FxHashSet<String>,
    /// Set once `Object.freeze`, `Object.seal`, or `Object.preventExtensions` touches `globalThis`.
    pub(crate) global_this_sealed: bool,
    /// Monotonic epoch incremented on every global mutation and GC run.
    pub(crate) global_epoch: u64,
    /// Optional global proxy object standing in front of `global_this` (used by `global_proxy`).
    pub(crate) global_proxy: Option<Handle>,

    // ── Built-in prototypes & constructors ─────────────────────────────────────
    /// Cached `Object.prototype` handle.
    pub(crate) object_proto: Option<Handle>,
    /// Cached `Function.prototype` handle.
    pub(crate) function_proto: Option<Handle>,
    /// Cached `Array.prototype` handle.
    pub(crate) array_proto: Option<Handle>,
    /// Cached `String.prototype` handle.
    pub(crate) string_proto: Option<Handle>,
    /// Cached `Number.prototype` handle.
    pub(crate) number_proto: Option<Handle>,
    /// Cached `Boolean.prototype` handle.
    pub(crate) bool_proto: Option<Handle>,
    /// Cached `Promise.prototype` handle.
    pub(crate) promise_proto: Option<Handle>,
    /// Cached intrinsic `%Promise%` constructor handle.
    pub(crate) promise_ctor: Option<Handle>,
    /// Last `Promise.prototype` validity-cell version matching the unmodified default state.
    pub(crate) promise_proto_init_ver: u32,
    /// Last `%Promise%` constructor validity-cell version matching the unmodified default state.
    pub(crate) promise_ctor_bag_init_ver: u32,
    /// Cached `ValidityCell` for `Promise.prototype`.
    pub(crate) promise_proto_cell: Option<Arc<ValidityCell>>,
    /// Cached `ValidityCell` for `%Promise%` constructor.
    pub(crate) promise_ctor_bag_cell: Option<Arc<ValidityCell>>,
    /// Cached `Map.prototype` handle.
    pub(crate) map_proto: Option<Handle>,
    /// Cached `Set.prototype` handle.
    pub(crate) set_proto: Option<Handle>,
    /// Cached `Symbol.prototype` handle.
    pub(crate) symbol_proto: Option<Handle>,
    /// Cached `TypedArray.prototype` handle.
    pub(crate) typed_array_proto: Option<Handle>,
    /// Cached per-kind `TypedArray` subclass prototypes indexed by `TypedArrayKind as usize`.
    pub(crate) typed_array_protos: [Option<Handle>; 12],
    /// Cached `RegExp.prototype` handle.
    pub(crate) regexp_proto: Option<Handle>,
    /// Cached `Error.prototype` handle.
    pub(crate) error_proto: Option<Handle>,
    /// Shared getter builtin for own `stack` accessors on `Error` instances.
    pub(crate) error_stack_get: Option<Handle>,
    /// Shared setter builtin for own `stack` accessors on `Error` instances.
    pub(crate) error_stack_set: Option<Handle>,
    /// Shared prototype for `CallSite` objects passed to `Error.prepareStackTrace`.
    pub(crate) call_site_proto: Option<Handle>,
    /// Cached `Generator.prototype` handle.
    pub(crate) generator_proto: Option<Handle>,
    /// Cached `GeneratorFunction.prototype` handle.
    pub(crate) generator_fn_proto: Option<Handle>,
    /// Cached `AsyncFunction.prototype` handle.
    pub(crate) async_fn_proto: Option<Handle>,
    /// Cached `AsyncGenerator.prototype` handle.
    pub(crate) async_generator_proto: Option<Handle>,
    /// Cached `AsyncGeneratorFunction.prototype` handle.
    pub(crate) async_generator_fn_proto: Option<Handle>,
    /// Cached `WeakMap.prototype` handle.
    pub(crate) weak_map_proto: Option<Handle>,
    /// Raw NaN-boxed `JsValue` bits of built-in `WeakMap.prototype.get` (`0` when unset).
    pub(crate) weakmap_get_bits: u64,
    /// Cached `WeakSet.prototype` handle.
    pub(crate) weak_set_proto: Option<Handle>,
    /// Cached `WeakRef.prototype` handle.
    pub(crate) weak_ref_proto: Option<Handle>,
    /// Cached `FinalizationRegistry.prototype` handle.
    pub(crate) finalization_registry_proto: Option<Handle>,
    /// Cached `BigInt.prototype` handle.
    pub(crate) bigint_proto: Option<Handle>,
    /// Cached `DataView.prototype` handle.
    pub(crate) data_view_proto: Option<Handle>,
    /// Cached `ArrayBuffer.prototype` handle.
    pub(crate) array_buffer_proto: Option<Handle>,
    /// Cached `SharedArrayBuffer.prototype` handle.
    pub(crate) shared_array_buffer_proto: Option<Handle>,
    /// Cached `Iterator.prototype` handle.
    pub(crate) iterator_proto: Option<Handle>,
    /// Cached `Date.prototype` handle.
    pub(crate) date_proto: Option<Handle>,
    /// Cached prototype handles for `Error` subclasses keyed by constructor name.
    pub(crate) error_protos: FxHashMap<String, Handle>,
    /// Prototypes of built-in constructors without a field of their own, keyed by name.
    pub(crate) named_protos: FxHashMap<String, Handle>,

    // ── Intrinsic function identities ──────────────────────────────────────────
    /// Raw NaN-boxed `JsValue` bits of tagged native builtins, indexed by `BuiltinId::index()`.
    pub(crate) builtin_fn_bits: [u64; BUILTIN_ID_COUNT],
    /// Cached raw NaN-boxed `JsValue` bits of built-in `Function.prototype.call` (`0` when unset).
    #[cfg(feature = "jit")]
    pub(crate) fn_call_bits: u64,
    /// Cached raw NaN-boxed `JsValue` bits of built-in `Function.prototype.apply` (`0` when unset).
    #[cfg(feature = "jit")]
    pub(crate) fn_apply_bits: u64,
    /// Canonical `%ThrowTypeError%` intrinsic singleton.
    pub(crate) throw_type_error: Option<Handle>,

    // ── Modules ────────────────────────────────────────────────────────────────
    /// Cache mapping resolved module URLs to their live namespace objects.
    pub(crate) modules: FxHashMap<String, Handle>,
    /// URL of the currently executing ES module (used by `import.meta` and dynamic `import()`).
    pub(crate) current_module_url: Option<String>,
    /// Static export/re-export metadata for resolved modules in this realm.
    pub(crate) module_export_meta: FxHashMap<String, crate::modules::ModuleExportMeta>,
    /// Module URLs currently being evaluated in this realm.
    pub(crate) module_evaluating: FxHashSet<String>,
    /// Cached runtime evaluation errors per resolved module URL in this realm.
    pub(crate) module_eval_errors: FxHashMap<String, (crate::EcmaError, Option<crate::JsValue>)>,
    /// ECMA-262 module evaluation records keyed by `cache_key`.
    pub(crate) module_records: FxHashMap<String, crate::modules::ModuleEvalRecord>,
    /// Monotonic counter assigning `async_eval_order` to async modules.
    pub(crate) next_async_eval_order: u64,
    /// Pending asynchronous module graph state owned by this realm.
    pub(crate) pending_modules: crate::modules::PendingModuleState,

    // ── RegExp, iteration & scalar-repl intact flags ───────────────────────────
    /// Bitmask of unmodified built-in iteration protocols (`ITER_INTACT_*`).
    /// Bit `ITER_GUARD_INIT` is set once watched prototypes have been flagged.
    pub(crate) iteration_intact: u8,
    /// Direct-mapped cache of live `ArrayIterator` cursors for inline JIT stepping.
    pub(crate) fast_array_iters: [FastArrayIter; FAST_ARRAY_ITER_SLOTS],
    /// Last `regexp_proto` validity-cell version at which `RegExp.prototype[Symbol.replace]` was checked.
    pub(crate) regexp_proto_replace_ver: u32,
    /// Whether `RegExp.prototype` defines a callable `[Symbol.replace]`.
    pub(crate) regexp_proto_has_custom_replace: bool,
    /// State of the unmodified-`RegExp` fast paths.
    pub(crate) regexp_fast: RegExpFast,
    /// Most recent successful `RegExp` match backing lazy static getters.
    pub(crate) last_regexp_match: Option<LastRegExpMatch>,
    /// Dedicated validity cell guarding `Object.prototype` and `Array.prototype` having
    /// no setters or read-only data properties (scalar replacement / inline object alloc).
    pub(crate) scalar_repl_cell: Arc<ValidityCell>,
    /// Version bumped only when a tracked prototype cell is invalidated or reclaimed;
    /// used by the `for..in` snapshot register pair alongside the receiver's direct prototype.
    pub(crate) for_in_proto_ver: u32,
    /// Cached `(scalar_repl_cell.version(), is_clean)` result for `is_virtual_alloc_proto_clean`.
    pub(crate) virtual_alloc_clean_cache: Cell<(u32, bool)>,
    /// Cached `(object_proto_cell.version(), is_clean)` result for `object_proto` having no
    /// enumerable keys and no `Proxy` along its prototype chain.
    pub(crate) for_in_object_proto_clean: Cell<(u32, bool)>,
    /// Bitmask of deferred built-in namespaces already installed in this realm (`LAZY_*`).
    pub(crate) lazy_builtins: u16,
}

impl RealmState {
    /// Constructs a fresh, unbootstrapped realm state with `initial_global_epoch`.
    pub(crate) fn new(
        initial_global_epoch: u64,
        validity_cell_live_count: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            globals: FxHashMap::default(),
            global_consts: FxHashSet::default(),
            global_lex_decls: FxHashSet::default(),
            global_var_decls: FxHashSet::default(),
            global_this: JsValue::undefined(),
            global_non_plain: FxHashSet::default(),
            global_this_sealed: false,
            global_epoch: initial_global_epoch,
            global_proxy: None,

            object_proto: None,
            function_proto: None,
            array_proto: None,
            string_proto: None,
            number_proto: None,
            bool_proto: None,
            promise_proto: None,
            promise_ctor: None,
            promise_proto_init_ver: 0,
            promise_ctor_bag_init_ver: 0,
            promise_proto_cell: None,
            promise_ctor_bag_cell: None,
            map_proto: None,
            set_proto: None,
            symbol_proto: None,
            typed_array_proto: None,
            typed_array_protos: [None; 12],
            regexp_proto: None,
            error_proto: None,
            error_stack_get: None,
            error_stack_set: None,
            call_site_proto: None,
            generator_proto: None,
            generator_fn_proto: None,
            async_fn_proto: None,
            async_generator_proto: None,
            async_generator_fn_proto: None,
            weak_map_proto: None,
            weakmap_get_bits: 0,
            weak_set_proto: None,
            weak_ref_proto: None,
            finalization_registry_proto: None,
            bigint_proto: None,
            data_view_proto: None,
            array_buffer_proto: None,
            shared_array_buffer_proto: None,
            iterator_proto: None,
            date_proto: None,
            error_protos: FxHashMap::default(),
            named_protos: FxHashMap::default(),

            builtin_fn_bits: [0; BUILTIN_ID_COUNT],
            #[cfg(feature = "jit")]
            fn_call_bits: 0,
            #[cfg(feature = "jit")]
            fn_apply_bits: 0,
            throw_type_error: None,

            modules: FxHashMap::default(),
            current_module_url: None,
            module_export_meta: FxHashMap::default(),
            module_evaluating: FxHashSet::default(),
            module_eval_errors: FxHashMap::default(),
            module_records: FxHashMap::default(),
            next_async_eval_order: 0,
            pending_modules: crate::modules::PendingModuleState::default(),

            iteration_intact: 0,
            fast_array_iters: [FastArrayIter::default(); FAST_ARRAY_ITER_SLOTS],
            regexp_proto_replace_ver: 0,
            regexp_proto_has_custom_replace: false,
            regexp_fast: Default::default(),
            last_regexp_match: None,
            scalar_repl_cell: Arc::new(ValidityCell::new(validity_cell_live_count)),
            for_in_proto_ver: 1,
            virtual_alloc_clean_cache: Cell::new((0, false)),
            for_in_object_proto_clean: Cell::new((0, false)),
            lazy_builtins: 0,
        }
    }

    /// Returns the intrinsic `[[Prototype]]` of this realm's functions of the given kind.
    #[inline]
    pub(crate) fn fn_proto_for(&self, is_async: bool, is_generator: bool) -> Option<Handle> {
        match (is_async, is_generator) {
            (true, true) => self.async_generator_fn_proto,
            (false, true) => self.generator_fn_proto,
            (true, false) => self.async_fn_proto,
            (false, false) => None,
        }
        .or(self.function_proto)
    }

    /// Visits every GC root owned by this realm.
    pub(crate) fn trace_roots(&self, f: &mut impl FnMut(&'static str, JsValue)) {
        for &v in self.globals.values() {
            f("globals", v);
        }
        if self.global_this.as_handle().is_some() {
            f("global_this", self.global_this);
        }
        if let Some(proxy) = self.global_proxy {
            f("global_proxy", JsValue::from_handle(proxy));
        }
        for v in self.regexp_fast.roots() {
            f("regexp_fast", v);
        }
        for ns in self.modules.values() {
            f("modules", JsValue::from_handle(*ns));
        }
        for (_, exc_val) in self.module_eval_errors.values() {
            if let Some(val) = exc_val
                && val.as_handle().is_some()
            {
                f("module_eval_errors", *val);
            }
        }
        for rec in self.module_records.values() {
            rec.trace_roots(f);
        }
        self.pending_modules.trace_roots(f);
        for proto in [
            self.object_proto,
            self.function_proto,
            self.throw_type_error,
            self.array_proto,
            self.string_proto,
            self.number_proto,
            self.bool_proto,
            self.promise_proto,
            self.promise_ctor,
            self.map_proto,
            self.set_proto,
            self.symbol_proto,
            self.typed_array_proto,
            self.regexp_proto,
            self.error_proto,
            self.error_stack_get,
            self.error_stack_set,
            self.call_site_proto,
            self.generator_proto,
            self.generator_fn_proto,
            self.async_fn_proto,
            self.async_generator_proto,
            self.async_generator_fn_proto,
            self.weak_map_proto,
            self.weak_set_proto,
            self.weak_ref_proto,
            self.finalization_registry_proto,
            self.bigint_proto,
            self.data_view_proto,
            self.array_buffer_proto,
            self.shared_array_buffer_proto,
            self.iterator_proto,
            self.date_proto,
        ]
        .into_iter()
        .flatten()
        {
            f("protos", JsValue::from_handle(proto));
        }
        for proto in self.typed_array_protos.iter().copied().flatten() {
            f("protos", JsValue::from_handle(proto));
        }
        for proto in self.error_protos.values().chain(self.named_protos.values()) {
            f("protos", JsValue::from_handle(*proto));
        }
        if let Some(m) = &self.last_regexp_match {
            f("last_regexp_match", JsValue::from_handle(m.input));
        }
    }
}

impl RealmSlot {
    /// Returns `true` if a full GC may reclaim this realm when nothing refers to it.
    #[inline]
    pub(crate) fn is_collectable(&self) -> bool {
        self.dropped || self.script_owned
    }
}

/// Slot in [`crate::vm::Vm::realms`] storing an inactive realm or metadata for the active one.
pub(crate) struct RealmSlot {
    pub(crate) generation: u32,
    /// `None` when this slot is currently active in `Vm::cur_realm`, or when freed.
    pub(crate) state: Option<Box<RealmState>>,
    /// `true` once `drop_realm` was called (keeps alive until GC finds no references).
    pub(crate) dropped: bool,
    /// `true` for the realm of a `ShadowRealm`, which stays usable but is reclaimed like a
    /// dropped realm once nothing refers to it.
    pub(crate) script_owned: bool,
    /// Host embedder data attached to this realm (`realm_data::<T>`).
    pub(crate) data: Option<Box<dyn Any>>,
}
