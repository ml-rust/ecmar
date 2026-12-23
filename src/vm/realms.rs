//! Several global environments that share one [`Vm`] and heap.
//!
//! The active environment lives directly in the [`Vm`] fields, so single-realm
//! code pays nothing. Entering another realm swaps those fields.

use crate::error::{EcmaError, EcmaResult};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{NativeCallable, Vm};

/// Identifies an environment created by [`Vm::create_realm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RealmId(u32);

/// Mutable global bindings of one realm.
pub(crate) struct GlobalTables<'a> {
    pub(crate) globals: &'a mut FxHashMap<String, JsValue>,
    pub(crate) non_plain: &'a mut FxHashSet<String>,
    pub(crate) sealed: &'a mut bool,
}

impl NativeCallable {
    /// Returns the `prototype` object of a built-in or host constructor.
    fn ctor_prototype(&self) -> Option<Handle> {
        match self {
            Self::BuiltinCtor { prototype, .. } | Self::HostCtor { prototype, .. } => {
                Some(*prototype)
            }
            _ => None,
        }
    }
}

macro_rules! realm_state {
    ($($field:ident: $ty:ty = $init:expr,)*) => {
        /// Saved [`Vm`] fields of a realm that is not running.
        pub(crate) struct RealmState {
            $(pub(crate) $field: $ty,)*
        }

        impl RealmState {
            fn new() -> Self {
                Self { $($field: $init,)* }
            }

            fn swap(&mut self, vm: &mut Vm) {
                $(std::mem::swap(&mut self.$field, &mut vm.$field);)*
            }
        }
    };
}

macro_rules! with_protos {
    ($cb:ident! { $($rest:tt)* } [$($p:ident,)*]) => {
        $cb! { $($rest)* $($p: Option<Handle> = None,)* }

        /// Maps intrinsic prototype `proto` of the running realm to the one in `st`.
        fn counterpart(vm: &Vm, st: &RealmState, proto: Handle) -> Option<Handle> {
            $(if vm.$p == Some(proto) {
                return st.$p;
            })*
            let i = vm.typed_array_protos.iter().position(|p| *p == Some(proto))?;
            st.typed_array_protos[i]
        }

        impl RealmState {
            fn proto_roots(&self) -> impl Iterator<Item = Handle> {
                let protos = [$(self.$p,)*];
                protos.into_iter().chain(self.typed_array_protos).flatten()
            }
        }
    };
}

with_protos! {
    realm_state! {
        globals: FxHashMap<String, JsValue> = FxHashMap::default(),
        global_consts: FxHashSet<String> = FxHashSet::default(),
        global_lex_decls: FxHashSet<String> = FxHashSet::default(),
        global_var_decls: FxHashSet<String> = FxHashSet::default(),
        global_this: JsValue = JsValue::undefined(),
        global_non_plain: FxHashSet<String> = FxHashSet::default(),
        global_this_sealed: bool = false,
        iteration_intact: u8 = 0,
        builtin_fn_bits: [u64; crate::ic::BUILTIN_ID_COUNT] = [0; crate::ic::BUILTIN_ID_COUNT],
        typed_array_protos: [Option<Handle>; 12] = [None; 12],
        regexp_fast: crate::builtins::regexp_fast::RegExpFast = Default::default(),
        last_regexp_match: Option<crate::vm::state::LastRegExpMatch> = None,
        error_protos: FxHashMap<String, Handle> = FxHashMap::default(),
        native_base: u32 = 0,
        regexp_proto_replace_ver: u32 = 0,
        regexp_proto_has_custom_replace: bool = false,
        virtual_alloc_clean_cache: std::cell::Cell<(u32, bool)> =
            std::cell::Cell::new((0, false)),
        for_in_object_proto_clean: std::cell::Cell<(u32, bool)> =
            std::cell::Cell::new((0, false)),
    }
    [
        object_proto, function_proto, array_proto, string_proto, number_proto, bool_proto,
        promise_proto, map_proto, set_proto, symbol_proto, typed_array_proto, regexp_proto,
        error_proto, generator_proto, generator_fn_proto, async_fn_proto, async_generator_proto,
        async_generator_fn_proto, weak_map_proto, weak_set_proto, weak_ref_proto,
        finalization_registry_proto, bigint_proto, data_view_proto, array_buffer_proto,
        shared_array_buffer_proto, iterator_proto, date_proto, throw_type_error,
    ]
}

impl RealmState {
    pub(crate) fn visit_roots(&self, mut f: impl FnMut(JsValue)) {
        self.globals.values().copied().for_each(&mut f);
        f(self.global_this);
        self.regexp_fast.roots().for_each(&mut f);
        let input = self.last_regexp_match.as_ref().map(|m| m.input);
        self.proto_roots()
            .chain(self.error_protos.values().copied())
            .chain(input)
            .map(JsValue::from_handle)
            .for_each(f);
    }
}

impl Vm {
    /// Returns `true` once a second realm exists.
    #[inline]
    pub(crate) fn multi_realm(&self) -> bool {
        !self.realms.is_empty()
    }

    /// Creates another global environment with its own built-ins on the same heap.
    ///
    /// Objects can move freely between the environments. Each function keeps running
    /// in the one that created it. Use [`Self::in_realm`] to run scripts there.
    /// The environment lives as long as this [`Vm`], and creating it turns the JIT off.
    pub fn create_realm(&mut self) -> EcmaResult<RealmId> {
        const BOOTSTRAP_HEADROOM: usize = 4 * 1024 * 1024;
        #[cfg(feature = "jit")]
        let jit_was_enabled = self.jit_compiler.is_some();
        self.set_jit_enabled(false);
        if self.realms.is_empty() {
            self.realms.push(None);
        }
        let id = self.realms.len() as u32;
        self.realms.push(Some(Box::new(RealmState::new())));
        let user_cap = self.heap.max_heap_bytes();
        let live_before = self.heap.live_bytes();
        self.heap
            .set_max_heap_bytes(user_cap.saturating_add(BOOTSTRAP_HEADROOM));
        let prev = self.cur_realm;
        self.switch_realm(id);
        let installed = self.install_realm();
        self.switch_realm(prev);
        if let Err(err) = installed {
            self.realms.pop();
            if id == 1 {
                self.realms.clear();
                #[cfg(feature = "jit")]
                self.set_jit_enabled(jit_was_enabled);
            }
            self.heap.set_max_heap_bytes(user_cap);
            return Err(err);
        }
        // The built-ins do not count against the embedder's heap limit.
        let used = self.heap.live_bytes().saturating_sub(live_before);
        self.heap.set_max_heap_bytes(user_cap.saturating_add(used));
        Ok(RealmId(id))
    }

    fn install_realm(&mut self) -> EcmaResult<()> {
        // Without recycled ids, built-ins get the same offsets in every realm.
        let free = std::mem::take(&mut self.free_natives);
        self.native_base = self.natives.len() as u32;
        let installed = crate::builtins::install_builtins(self);
        self.free_natives.extend(free);
        installed?;
        let global = JsValue::from_handle(self.heap.alloc_object(self.object_proto)?);
        self.global_this = global;
        self.globals.insert("globalThis".into(), global);
        if let Some(p) = self.object_proto {
            // Keeps `instance_protos` non-empty, which turns off the fast paths that
            // assume the running realm's prototypes.
            self.instance_protos.insert(p, None);
        }
        Ok(())
    }

    /// Runs `f` in the environment `id`, then returns to the current one.
    ///
    /// An engine error raised by `f` becomes an error object of that environment.
    pub fn in_realm<R>(
        &mut self,
        id: RealmId,
        f: impl FnOnce(&mut Self) -> EcmaResult<R>,
    ) -> EcmaResult<R> {
        self.enter_realm(id.0, f)
    }

    pub(crate) fn enter_realm<R>(
        &mut self,
        id: u32,
        f: impl FnOnce(&mut Self) -> EcmaResult<R>,
    ) -> EcmaResult<R> {
        let prev = self.cur_realm;
        if id == prev {
            return f(self);
        }
        if self
            .realms
            .get(id as usize)
            .is_none_or(|slot| slot.is_none())
        {
            return Err(EcmaError::TypeError("Unknown realm".into()));
        }
        self.switch_realm(id);
        let mut res = f(self);
        if let Err(
            err @ (EcmaError::SyntaxError(_)
            | EcmaError::ReferenceError(_)
            | EcmaError::TypeError(_)
            | EcmaError::RangeError(_)),
        ) = &res
            && self.pending_exception.is_none()
        {
            let err = err.clone();
            res = Err(match self.error_to_js_value(&err) {
                Ok(v) => self.throw_value(v),
                Err(e) => e,
            });
        }
        self.switch_realm(prev);
        res
    }

    fn switch_realm(&mut self, id: u32) {
        self.stamp_realm();
        if let Some(mut st) = self.realms.get_mut(id as usize).and_then(Option::take) {
            st.swap(self);
            self.realms[self.cur_realm as usize] = Some(st);
            self.cur_realm = id;
            self.heap.realm_tag = id;
            // A compiled frame of the first realm may still be on the stack.
            #[cfg(feature = "jit")]
            if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                ctx.builtin_fn_bits = self.builtin_fn_bits;
            }
        }
    }

    /// Assigns functions and natives created since the last switch to the running realm.
    fn stamp_realm(&mut self) {
        self.proto_realm.resize(self.protos.len(), self.cur_realm);
        for id in self.native_realm.len()..self.natives.len() {
            self.native_realm.push(self.cur_realm);
            let id = id as u32;
            if let Some(p) = self.function_proto
                && !self.native_null_protos.contains(&id)
                && self.heap.native_fn(p).is_none_or(|n| n.0 != id)
            {
                self.native_protos.entry(id).or_insert(p);
                self.mark_native_proto_dirty(id);
            }
        }
    }

    /// Assigns recycled function slot `id` to the running realm.
    pub(crate) fn claim_proto(&mut self, id: u32) {
        if let Some(realm) = self.proto_realm.get_mut(id as usize) {
            *realm = self.cur_realm;
        }
    }

    /// Assigns recycled native slot `id` to the running realm.
    pub(crate) fn claim_native(&mut self, id: u32) {
        if let Some(realm) = self.native_realm.get_mut(id as usize) {
            *realm = self.cur_realm;
            if let Some(p) = self.function_proto {
                self.native_protos.insert(id, p);
                self.mark_native_proto_dirty(id);
            }
        }
    }

    /// Returns `true` if `h` is the global object of any realm.
    #[inline]
    pub(crate) fn is_global_object(&self, h: Handle) -> bool {
        self.global_this.as_handle() == Some(h)
            || (self.multi_realm() && self.saved_realm_of_global(h).is_some())
    }

    /// Returns the global bindings behind global object `h`, or `None` for other objects.
    #[inline]
    pub(crate) fn globals_of(&self, h: Handle) -> Option<&FxHashMap<String, JsValue>> {
        if self.global_this.as_handle() == Some(h) {
            return Some(&self.globals);
        }
        if !self.multi_realm() {
            return None;
        }
        let id = self.saved_realm_of_global(h)?;
        self.realms[id].as_deref().map(|st| &st.globals)
    }

    /// Mutable form of [`Self::globals_of`] with the binding flags. The caller must
    /// advance `global_epoch` after a change.
    pub(crate) fn global_tables_mut(&mut self, h: Handle) -> Option<GlobalTables<'_>> {
        if self.global_this.as_handle() == Some(h) {
            return Some(GlobalTables {
                globals: &mut self.globals,
                non_plain: &mut self.global_non_plain,
                sealed: &mut self.global_this_sealed,
            });
        }
        let id = self.saved_realm_of_global(h)?;
        self.realms[id].as_deref_mut().map(|st| GlobalTables {
            globals: &mut st.globals,
            non_plain: &mut st.global_non_plain,
            sealed: &mut st.global_this_sealed,
        })
    }

    fn saved_realm_of_global(&self, h: Handle) -> Option<usize> {
        self.realms.iter().position(|st| {
            st.as_deref()
                .is_some_and(|st| st.global_this.as_handle() == Some(h))
        })
    }

    /// Returns the realm of frame `idx` when it is not the running one.
    pub(crate) fn foreign_frame(&self, idx: usize) -> Option<u32> {
        self.foreign_proto(self.frames.get(idx)?.proto_id)
    }

    /// Returns the realm of function `proto_id` when it is not the running one.
    pub(crate) fn foreign_proto(&self, proto_id: u32) -> Option<u32> {
        self.proto_realm
            .get(proto_id as usize)
            .copied()
            .filter(|&r| r != self.cur_realm)
    }

    /// Returns `true` if `ctor` is another realm's version of the intrinsic
    /// constructor whose prototype in the running realm is `proto`.
    pub(crate) fn is_foreign_intrinsic_ctor(&self, ctor: JsValue, proto: Option<Handle>) -> bool {
        if !self.multi_realm() {
            return false;
        }
        let (Some(h), Some(proto)) = (ctor.as_handle(), proto) else {
            return false;
        };
        if h.kind() != HeapKind::NativeFn {
            return false;
        }
        let realm = self.realm_of(h);
        realm != self.cur_realm
            && self
                .heap
                .native_fn(h)
                .and_then(|id| self.natives.get(id.0 as usize))
                .and_then(NativeCallable::ctor_prototype)
                == Some(self.intrinsic_in_realm(proto, realm))
    }

    /// Returns the realm a heap value was created in.
    pub(crate) fn realm_of(&self, h: Handle) -> u32 {
        match h.kind() {
            HeapKind::Function => self
                .heap
                .func(h)
                .and_then(|f| self.proto_realm.get(f.proto_id() as usize))
                .copied()
                .unwrap_or(self.cur_realm),
            HeapKind::NativeFn => {
                let Some(id) = self.heap.native_fn(h) else {
                    return self.cur_realm;
                };
                if let Some(NativeCallable::Bound { target, .. }) = self.natives.get(id.0 as usize)
                    && let Some(t) = target.as_handle()
                {
                    return self.realm_of(t);
                }
                self.native_realm
                    .get(id.0 as usize)
                    .copied()
                    .unwrap_or(self.cur_realm)
            }
            HeapKind::Proxy => match self.heap.proxy(h) {
                Some(p) => p
                    .target
                    .as_handle()
                    .map_or(self.cur_realm, |t| self.realm_of(t)),
                None => self.cur_realm,
            },
            _ => self.heap.realm_of.get(&h).copied().unwrap_or(0),
        }
    }

    /// Returns the realm to enter before calling `h`, or `None` for the running one.
    #[inline]
    pub(crate) fn foreign_callee(&self, h: Handle) -> Option<u32> {
        if self.realms.is_empty() || !matches!(h.kind(), HeapKind::Function | HeapKind::NativeFn) {
            return None;
        }
        Some(self.realm_of(h)).filter(|&r| r != self.cur_realm)
    }

    /// Maps intrinsic `proto` of the running realm to its counterpart in realm `id`.
    pub(crate) fn intrinsic_in_realm(&self, proto: Handle, id: u32) -> Handle {
        let Some(Some(st)) = self.realms.get(id as usize) else {
            return proto;
        };
        if let Some(p) = counterpart(self, st, proto) {
            return p;
        }
        // Built-ins are created in the same order in every realm.
        let base = self.native_base as usize;
        self.natives
            .iter()
            .skip(base)
            .position(|n| n.ctor_prototype() == Some(proto))
            .and_then(|i| self.natives.get(st.native_base as usize + i))
            .and_then(NativeCallable::ctor_prototype)
            .unwrap_or(proto)
    }

    /// `GetPrototypeFromConstructor` fallback: the default prototype in `new_target`'s realm.
    pub(crate) fn fallback_proto(&self, new_target: JsValue, proto: Handle) -> Handle {
        match new_target.as_handle() {
            Some(h) if self.multi_realm() => self.intrinsic_in_realm(proto, self.realm_of(h)),
            _ => proto,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_create_realm_leaves_no_trace() -> EcmaResult<()> {
        for existing in [false, true] {
            let mut realm = crate::Realm::new()?;
            let vm = realm.vm_mut();
            if existing {
                vm.create_realm()?;
            }
            let (slots, cap) = (vm.realms.len(), vm.heap.max_heap_bytes());
            for n in [1, 40, 700] {
                vm.heap.set_fail_check_budget_after(Some(n));
                assert!(matches!(vm.create_realm(), Err(EcmaError::OutOfMemory)));
                assert_eq!((vm.realms.len(), vm.cur_realm), (slots, 0));
                assert_eq!(vm.heap.max_heap_bytes(), cap);
                vm.collect_garbage();
            }
            let id = vm.create_realm()?;
            let sum = vm.in_realm(id, |vm| vm.eval_source("[1, 2, 3].reduce((a, b) => a + b)"))?;
            assert_eq!(vm.format_value(sum), "6");
        }
        Ok(())
    }
}
