//! Cohesive opcode execution helpers for [`Vm`].

use super::state::RealmId;
#[cfg(feature = "jit")]
use super::state::{
    CODE_RECLAIM_INITIAL_WAIT_MS, JitCodeTier, JitTableEntry, MAX_JIT_DEOPTS, MAX_JIT_RECOMPILES,
    MAX_OSR_CACHE_ENTRIES, OsrCacheEntry,
};
use crate::atom::PropertyKey;
use crate::builtins::object_math::is_object_like_handle;
use crate::bytecode::{
    DERIVED_BRAND_PREFIX, OpCode, PRIVATE_CLAIM_PREFIX, PRIVATE_REQUIRE_PREFIX,
    PRIVATE_SELECT_PREFIX, display_private_name, format_private_access_error,
};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{
    AsyncGenJob, CellMut, CellRef, FnView, GeneratorState, HeapObject, JsClosure, PrivateEntry,
    PromiseReaction, PromiseState,
};
use crate::value::{Handle, HeapKind, JsValue};
#[cfg(feature = "jit")]
use crate::vm::state::FRAME_DERIVED_CTOR;

use crate::vm::state::{
    AsyncContinuation, FRAME_ASYNC, FRAME_GENERATOR, Frame, FrameExit, Microtask, NativeCallable,
    TryHandler, Vm,
};

enum GeneratorStep {
    Value(JsValue, bool),
    YieldStarStep(JsValue),
    AsyncPromise(Handle),
}

/// Registers and targets of a compiler-emitted `for-of` loop head.
pub(crate) struct ForOfSite {
    /// Register receiving `done`.
    pub(crate) done_reg: u16,
    /// Register receiving `value`.
    pub(crate) val_reg: u16,
    /// Loop exit PC.
    pub(crate) done_pc: u32,
    /// First PC after the `value` read.
    pub(crate) after_pc: u32,
}

/// Register buffers kept for suspended `async` frames.
const REG_POOL_LIMIT: usize = 64;

/// Operand of an `await` after `PromiseResolve`.
enum Awaited {
    /// A pending promise the continuation reacts to.
    Pending(Handle),
    /// A settlement known now: `(value, is_fulfill)`.
    Settled(JsValue, bool),
}

/// Outcome of one iterator step.
pub(crate) enum IterStep {
    /// `(value, done)` produced without a result object.
    Pair(JsValue, bool),
    /// The iterator result value returned by `next`.
    Object(JsValue),
}

/// Bytecode metadata for a compiler-emitted `yield*` delegation loop.
#[derive(Clone, Copy)]
pub(crate) struct YieldStarSite {
    pub(crate) iter_reg: u16,
    pub(crate) step_reg: u16,
    pub(crate) yield_val_reg: u16,
    pub(crate) yield_pc: u32,
    pub(crate) done_pc: u32,
    pub(crate) is_async: bool,
}

/// Returns `true` if a constructor return value should override the newly allocated instance.
#[inline]
fn is_constructor_object_override(val: JsValue) -> bool {
    val.as_handle()
        .is_some_and(|rh| rh.kind().is_ctor_object_override())
}

/// Maximum prototype-chain hops before breaking to prevent cycles.
const MAX_PROTO_DEPTH: usize = 64;

impl Vm {
    /// Executes numeric binary operator `op` and stores result into `dst`.
    #[allow(dead_code)]
    pub(super) fn exec_num_bin<F>(&mut self, frame_idx: usize, dst: u16, a: u16, b: u16, op: F)
    where
        F: FnOnce(f64, f64) -> f64,
    {
        let x = self.to_number(self.read_reg(frame_idx, a));
        let y = self.to_number(self.read_reg(frame_idx, b));
        self.write_reg(frame_idx, dst, Self::number_to_value(op(x, y)));
    }

    /// Executes `OpCode::PushContext`: allocates a context under the frame's current one.
    pub(crate) fn exec_push_context(&mut self, frame_idx: usize, slots: u16) -> EcmaResult<()> {
        let parent = self.frames.get(frame_idx).and_then(|f| f.context());
        let ctx = self.heap.alloc_context(parent, usize::from(slots))?;
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.set_context(Some(ctx));
        }
        Ok(())
    }

    /// Executes `OpCode::PopContext`: restores the parent of the frame's current context.
    pub(crate) fn exec_pop_context(&mut self, frame_idx: usize) {
        let parent = self
            .frames
            .get(frame_idx)
            .and_then(|f| f.context())
            .and_then(|c| self.heap.context_parent(c));
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.set_context(parent);
        }
    }

    /// Executes `OpCode::CopyContext`: swaps in a shallow copy of the frame's current context.
    pub(crate) fn exec_copy_context(&mut self, frame_idx: usize) -> EcmaResult<()> {
        let Some(cur) = self.frames.get(frame_idx).and_then(|f| f.context()) else {
            return Err(EcmaError::TypeError(
                "CopyContext without an active context".into(),
            ));
        };
        let copy = self.heap.copy_context(cur)?;
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.set_context(Some(copy));
        }
        Ok(())
    }

    /// Resolves the context `depth` parent links above the frame's current context.
    fn frame_context_at(&self, frame_idx: usize, depth: u16) -> EcmaResult<crate::value::Handle> {
        let cur = if frame_idx == usize::MAX {
            self.frames.last().filter(|f| f.is_jit()).and_then(|f| {
                f.context().or_else(|| {
                    f.callee
                        .as_handle()
                        .and_then(|h| self.heap.func(h))
                        .and_then(|fn_obj| fn_obj.context())
                })
            })
        } else {
            self.frames.get(frame_idx).and_then(|f| f.context())
        };
        self.heap.context_at(cur, depth).ok_or_else(|| {
            EcmaError::TypeError(format!(
                "Context chain is shorter than depth {depth}: compiler and frame disagree"
            ))
        })
    }

    /// Reads a context slot, returning the raw value (the hole marks an uninitialized binding).
    pub(crate) fn load_ctx_slot(
        &self,
        frame_idx: usize,
        depth: u16,
        slot: u16,
    ) -> EcmaResult<JsValue> {
        let ctx = self.frame_context_at(frame_idx, depth)?;
        self.heap.context_slot(ctx, slot).ok_or_else(|| {
            EcmaError::TypeError(format!(
                "Context slot {slot} is out of range at depth {depth}"
            ))
        })
    }

    /// Writes a context slot through the heap write barrier.
    pub(crate) fn store_ctx_slot(
        &mut self,
        frame_idx: usize,
        depth: u16,
        slot: u16,
        val: JsValue,
    ) -> EcmaResult<()> {
        let ctx = self.frame_context_at(frame_idx, depth)?;
        if self.heap.set_context_slot(ctx, slot, val) {
            Ok(())
        } else {
            Err(EcmaError::TypeError(format!(
                "Context slot {slot} is out of range at depth {depth}"
            )))
        }
    }

    /// Builds the TDZ `ReferenceError` for the binding named by constant `name_idx`.
    pub(crate) fn ctx_tdz_error(&self, proto_id: u32, name_idx: u16) -> EcmaError {
        let name = self
            .read_const_str_arc(proto_id, name_idx)
            .map(|s| s.to_string())
            .unwrap_or_default();
        EcmaError::ReferenceError(format!("Cannot access '{name}' before initialization"))
    }

    fn resolve_class_target(
        &mut self,
        ctor_v: JsValue,
        is_static: bool,
    ) -> EcmaResult<Option<Handle>> {
        let Some(ch) = ctor_v.as_handle() else {
            return Ok(None);
        };
        if is_static {
            let existing = match self.heap.func(ch) {
                Some(f) => f.props(),
                _ => return Ok(None),
            };
            match existing {
                Some(p) => Ok(Some(p)),
                None => {
                    let p = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    if let Some(mut f) = self.heap.func_mut(ch) {
                        f.set_props(Some(p));
                    }
                    Ok(Some(p))
                }
            }
        } else {
            self.ensure_fn_prototype(ch)
        }
    }

    fn attach_accessor_on(
        &mut self,
        target: Handle,
        name: &str,
        fn_v: JsValue,
        is_setter: bool,
        enumerable: bool,
    ) -> EcmaResult<()> {
        let (mut getter, mut setter) = match self
            .heap
            .get_property_descriptor(target, name, &self.shapes)
            .map(|(_, d)| d.kind)
        {
            Some(crate::property::PropertyKind::Accessor { getter, setter }) => (getter, setter),
            _ => (None, None),
        };
        if is_setter {
            setter = Some(fn_v);
        } else {
            getter = Some(fn_v);
        }
        let attrs = crate::property::PropertyAttributes::new(false, enumerable, true);
        let _ = self.heap.define_property(
            target,
            name,
            JsValue::undefined(),
            crate::property::PropertyDescriptor::accessor(getter, setter, attrs),
            &mut self.shapes,
        )?;
        if self.heap.obj(target).is_some_and(|o| o.is_prototype()) {
            self.invalidate_proto(target);
        }
        Ok(())
    }

    /// Marks a function closure as a non-constructor (class method, getter, setter, or object accessor).
    fn mark_non_constructor(&mut self, val: JsValue) {
        if let Some(h) = val.as_handle()
            && let Some(mut f) = self.heap.func_mut(h)
            && !f.is_generator()
        {
            f.set_has_lazy_proto(false);
        }
    }

    /// Returns `true` if `f` was marked non-constructor (no lazy proto, no `prototype` slot,
    /// and no own `"prototype"` property in its property bag).
    pub(crate) fn is_non_ctor_closure(&self, f: FnView<'_>) -> bool {
        if f.has_lazy_proto() || f.prototype().is_some() {
            return false;
        }
        if let Some(bag) = f.props()
            && self
                .heap
                .get_own_property(bag, "prototype", &self.shapes)
                .is_some()
        {
            return false;
        }
        true
    }

    /// Executes `OpCode::AttachMethod` for both instance (`prototype`) and `static` methods.
    pub(super) fn exec_attach_method(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        ctor: u16,
        name_idx: u16,
        func: u16,
        is_static: bool,
    ) -> EcmaResult<()> {
        let ctor_v = self.read_reg(frame_idx, ctor);
        let fn_v = self.read_reg(frame_idx, func);
        self.mark_non_constructor(fn_v);
        let name_arc = self.read_const_str_arc(proto_id, name_idx);
        let name = name_arc.as_deref().unwrap_or("");
        if let Some(t) = self.resolve_class_target(ctor_v, is_static)? {
            let attrs = crate::property::PropertyAttributes::new(true, false, true);
            let _ = self.heap.define_property(
                t,
                name,
                fn_v,
                crate::property::PropertyDescriptor::data(attrs),
                &mut self.shapes,
            )?;
            if self.heap.obj(t).is_some_and(|o| o.is_prototype()) {
                self.invalidate_proto(t);
            }
        }
        Ok(())
    }

    /// Executes `OpCode::AttachMethodKey` for computed class methods.
    pub(super) fn exec_attach_method_key(
        &mut self,
        frame_idx: usize,
        ctor: u16,
        key: u16,
        func: u16,
        is_static: bool,
    ) -> EcmaResult<()> {
        let ctor_v = self.read_reg(frame_idx, ctor);
        let key_v = self.read_reg(frame_idx, key);
        let fn_v = self.read_reg(frame_idx, func);
        self.mark_non_constructor(fn_v);
        let name = self.to_property_key(key_v).into_owned();
        if is_static
            && name == "prototype"
            && matches!(ctor_v.as_handle(), Some(h) if h.kind() == HeapKind::Function)
        {
            return Err(EcmaError::TypeError(
                "Classes may not have a static property named 'prototype'".into(),
            ));
        }
        if let Some(t) = self.resolve_class_target(ctor_v, is_static)? {
            let attrs = crate::property::PropertyAttributes::new(true, false, true);
            let _ = self.heap.define_property(
                t,
                &name,
                fn_v,
                crate::property::PropertyDescriptor::data(attrs),
                &mut self.shapes,
            )?;
            if self.heap.obj(t).is_some_and(|o| o.is_prototype()) {
                self.invalidate_proto(t);
            }
        }
        Ok(())
    }

    /// Executes `OpCode::AttachAccessor`, merging getter/setter onto the same descriptor.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_attach_accessor(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        ctor: u16,
        name_idx: u16,
        func: u16,
        is_static: bool,
        is_setter: bool,
    ) -> EcmaResult<()> {
        let ctor_v = self.read_reg(frame_idx, ctor);
        let fn_v = self.read_reg(frame_idx, func);
        self.mark_non_constructor(fn_v);
        let name_arc = self.read_const_str_arc(proto_id, name_idx);
        let name = name_arc.as_deref().unwrap_or("");
        if let Some(t) = self.resolve_class_target(ctor_v, is_static)? {
            self.attach_accessor_on(t, name, fn_v, is_setter, false)?;
        }
        Ok(())
    }

    /// Executes `OpCode::AttachAccessorKey` for computed class getters/setters.
    pub(super) fn exec_attach_accessor_key(
        &mut self,
        frame_idx: usize,
        ctor: u16,
        key: u16,
        func: u16,
        is_static: bool,
        is_setter: bool,
    ) -> EcmaResult<()> {
        let ctor_v = self.read_reg(frame_idx, ctor);
        let key_v = self.read_reg(frame_idx, key);
        let fn_v = self.read_reg(frame_idx, func);
        self.mark_non_constructor(fn_v);
        let name = self.to_property_key(key_v).into_owned();
        if is_static
            && name == "prototype"
            && matches!(ctor_v.as_handle(), Some(h) if h.kind() == HeapKind::Function)
        {
            return Err(EcmaError::TypeError(
                "Classes may not have a static property named 'prototype'".into(),
            ));
        }
        if let Some(t) = self.resolve_class_target(ctor_v, is_static)? {
            self.attach_accessor_on(t, &name, fn_v, is_setter, false)?;
        }
        Ok(())
    }

    /// Executes `OpCode::DefineObjectAccessor` for object literal getters/setters.
    pub(super) fn exec_define_object_accessor(
        &mut self,
        frame_idx: usize,
        obj: u16,
        key: u16,
        func: u16,
        is_setter: bool,
    ) -> EcmaResult<()> {
        let obj_v = self.read_reg(frame_idx, obj);
        let key_v = self.read_reg(frame_idx, key);
        let fn_v = self.read_reg(frame_idx, func);
        self.mark_non_constructor(fn_v);
        let Some(target) = obj_v.as_handle() else {
            return Ok(());
        };
        let name = self.to_property_key(key_v).into_owned();
        self.attach_accessor_on(target, &name, fn_v, is_setter, true)
    }

    fn private_bag_handle(
        &mut self,
        obj: JsValue,
        create: bool,
    ) -> EcmaResult<Option<crate::value::Handle>> {
        let Some(h) = obj.as_handle() else {
            return Ok(None);
        };
        match h.kind() {
            HeapKind::Object => Ok(Some(h)),
            HeapKind::Function => {
                let props = match self.heap.func(h) {
                    Some(f) => f.props(),
                    _ => None,
                };
                if let Some(p) = props {
                    return Ok(Some(p));
                }
                if create {
                    let p = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    if let Some(mut f) = self.heap.func_mut(h) {
                        f.set_props(Some(p));
                    }
                    Ok(Some(p))
                } else {
                    Ok(None)
                }
            }
            HeapKind::Proxy => {
                if let Some(bag) = self.heap.proxy(h).and_then(|p| p.private_bag) {
                    return Ok(Some(bag));
                }
                if create {
                    let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    if let Some(px) = self.heap.proxy_mut(h) {
                        px.private_bag = Some(bag);
                    }
                    self.heap.write_barrier(h.index() as usize);
                    Ok(Some(bag))
                } else {
                    Ok(None)
                }
            }
            HeapKind::String | HeapKind::BigInt | HeapKind::Symbol | HeapKind::Context => Ok(None),
            _ => {
                if let Some(&bag) = self.private_bags.get(&h) {
                    return Ok(Some(bag));
                }
                if create {
                    let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    self.private_bags.insert(h, bag);
                    self.dirty_private_bags.insert(h);
                    Ok(Some(bag))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Returns the private key for constant `name_idx` of `proto_id`.
    ///
    /// Uses the prototype's pre-resolved constant keys, so no string is hashed.
    pub(crate) fn const_private_key(&mut self, proto_id: u32, name_idx: u16) -> PropertyKey {
        if let Some(k) = self.const_key(proto_id, name_idx).to_private() {
            return k;
        }
        let name = self.read_const_str_arc(proto_id, name_idx);
        self.shapes.atoms.private_key(name.as_deref().unwrap_or(""))
    }

    /// Initializes a private member slot (`#name`) on an object or class constructor.
    ///
    /// `name` carries a `\0get:`, `\0set:` or `\0meth:` prefix for accessors and methods.
    /// [`PRIVATE_CLAIM_PREFIX`], [`PRIVATE_SELECT_PREFIX`] and [`PRIVATE_REQUIRE_PREFIX`]
    /// switch the class evaluation whose members are current instead.
    pub(super) fn exec_init_private(
        &mut self,
        obj: JsValue,
        name: &str,
        val: JsValue,
    ) -> EcmaResult<()> {
        if let Some(slot) = name.strip_prefix(PRIVATE_CLAIM_PREFIX) {
            return self
                .switch_private_evaluation(obj, slot, val, true)
                .map(|_| ());
        }
        if let Some(slot) = name.strip_prefix(PRIVATE_SELECT_PREFIX) {
            return self
                .switch_private_evaluation(obj, slot, val, false)
                .map(|_| ());
        }
        if let Some((slot, spec)) = name
            .strip_prefix(PRIVATE_REQUIRE_PREFIX)
            .and_then(|k| k.rsplit_once('\0'))
        {
            return if self.switch_private_evaluation(obj, slot, val, false)? {
                Ok(())
            } else {
                Err(EcmaError::TypeError(format_private_access_error(
                    spec,
                    obj.is_null(),
                    obj.is_undefined(),
                )))
            };
        }
        let (kind, rest) = if let Some(k) = name.strip_prefix("\0get:") {
            (1u8, k)
        } else if let Some(k) = name.strip_prefix("\0set:") {
            (2u8, k)
        } else if let Some(k) = name.strip_prefix("\0meth:") {
            (3u8, k)
        } else {
            (0u8, name)
        };
        let (slot_name, class_name) = match rest.split_once('\x01') {
            Some((s, cn)) => (s, Some(cn)),
            None => (rest, None),
        };
        let display = display_private_name(slot_name);
        let Some(bag) = self.private_bag_handle(obj, true)? else {
            return Err(EcmaError::TypeError(format!(
                "Cannot initialize private member '{display}' on non-object"
            )));
        };
        let key = self.shapes.atoms.private_key(slot_name);
        if !self.heap.is_extensible(bag) {
            let is_existing_accessor = (kind == 1 || kind == 2)
                && matches!(
                    self.heap.get_private(bag, key, &self.shapes),
                    Some(PrivateEntry::Accessor { .. })
                );
            if !is_existing_accessor {
                return Err(EcmaError::TypeError(format!(
                    "Cannot initialize private member '{display}' on non-extensible object"
                )));
            }
        }
        let res = match kind {
            1 => self
                .heap
                .init_private_getter(bag, key, val, &mut self.shapes),
            2 => self
                .heap
                .init_private_setter(bag, key, val, &mut self.shapes),
            3 => self
                .heap
                .init_private_method(bag, key, val, &mut self.shapes),
            _ => self.heap.init_private(bag, key, val, &mut self.shapes),
        };
        if res.is_err()
            && kind != 0
            && self.heap.get_private(bag, key, &self.shapes).is_some()
            && let Some(cn) = class_name
        {
            return Err(EcmaError::TypeError(format!(
                "Cannot initialize private methods of class {cn} twice on the same object"
            )));
        }
        res
    }

    /// Makes the private members that class evaluation `brand` installed on `obj` current.
    ///
    /// All evaluations of a class use the same private names. Members of an evaluation that
    /// is not current get the suffix `\0{n}`, where `n` numbers these evaluations on `obj`.
    ///
    /// If `obj` has no members of `brand`, `claim` sets the current ones aside and installs
    /// `brand`. Otherwise nothing changes. Returns whether `brand` is current.
    fn switch_private_evaluation(
        &mut self,
        obj: JsValue,
        brand_slot: &str,
        brand: JsValue,
        claim: bool,
    ) -> EcmaResult<bool> {
        let Some(bag) = self.private_bag_handle(obj, claim)? else {
            return if claim {
                Err(EcmaError::TypeError(
                    "Cannot initialize private members on non-object".into(),
                ))
            } else {
                Ok(false)
            };
        };
        let slot_key = self.shapes.atoms.private_key(brand_slot);
        let is_brand = |entry: &PrivateEntry| matches!(entry, PrivateEntry::Field(b) if b.to_bits() == brand.to_bits());
        let current = self.heap.get_private(bag, slot_key, &self.shapes);
        if current.as_ref().is_some_and(is_brand) {
            return Ok(true);
        }
        let mut parked = 0usize;
        let mut found = false;
        if current.is_some() {
            while let Some(entry) = self
                .shapes
                .atoms
                .lookup_private_key(&format!("{brand_slot}\0{parked}"))
                .and_then(|k| self.heap.get_private(bag, k, &self.shapes))
            {
                if is_brand(&entry) {
                    found = true;
                    break;
                }
                parked += 1;
            }
        }
        if !found {
            if !claim {
                return Ok(false);
            }
            if !self.heap.is_extensible(bag) {
                return Err(EcmaError::TypeError(
                    "Cannot initialize private members on non-extensible object".into(),
                ));
            }
        }
        if current.is_some() {
            let class_id = brand_slot
                .strip_prefix(DERIVED_BRAND_PREFIX)
                .unwrap_or(brand_slot);
            let parked_id = format!("{class_id}\0{parked}");
            let mut renames = Vec::new();
            for (key, ..) in self.heap.collect_own_properties(bag, &self.shapes) {
                if !key.is_private() {
                    continue;
                }
                let name = self.shapes.key_name(key);
                let renamed = if name == brand_slot {
                    format!("{name}\0{parked}")
                } else if let Some(rest) = name.strip_prefix(brand_slot) {
                    if rest != parked_id.strip_prefix(class_id).unwrap_or_default() {
                        continue;
                    }
                    brand_slot.to_owned()
                } else {
                    match name.split_once('\0') {
                        Some((base, id)) if id == class_id => format!("{base}\0{parked_id}"),
                        Some((base, id)) if id == parked_id => format!("{base}\0{class_id}"),
                        _ => continue,
                    }
                };
                renames.push((key, self.shapes.atoms.private_key(&renamed)));
            }
            self.heap.rename_private(bag, &renames, &mut self.shapes)?;
        }
        if !found {
            self.heap
                .init_private(bag, slot_key, brand, &mut self.shapes)?;
        }
        Ok(true)
    }

    /// Reads a private member (`#name`) with brand checking.
    ///
    /// Data members (fields and methods) on shape-mode objects hit the inline cache at
    /// `(proto_id, ic_idx)`. Pass `u16::MAX` as `ic_idx` to skip caching.
    pub(crate) fn exec_get_private(
        &mut self,
        obj: JsValue,
        key: PropertyKey,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<JsValue> {
        let bag = self.private_bag_handle(obj, false)?;
        if let Some(bag) = bag
            && let Some((shape, slot, attrs)) = self.heap.private_slot(bag, key, &self.shapes)
            && !attrs.is_accessor()
            && let Some(v) = self.heap.get_object_slot(bag, slot)
        {
            let ext_delta = if let Some(proto) = self.protos.get_mut(proto_id as usize)
                && let Some(ic) = proto.ic_slot_mut(ic_idx as usize)
            {
                let (changed, delta) = ic.record_with_delta(shape, slot);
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
            return Ok(v);
        }
        let entry = bag.and_then(|b| self.heap.get_private(b, key, &self.shapes));
        let Some(entry) = entry else {
            let raw = self.shapes.key_name(key);
            if raw.starts_with("\0brand_") {
                return Ok(JsValue::undefined());
            }
            let display = display_private_name(&raw);
            let msg = if obj.is_null() {
                format!("Cannot read properties of null (reading '{display}')")
            } else if obj.is_undefined() {
                format!("Cannot read properties of undefined (reading '{display}')")
            } else {
                format!(
                    "Cannot read private member {display} from an object whose class did not declare it"
                )
            };
            return Err(EcmaError::TypeError(msg));
        };
        match entry {
            PrivateEntry::Field(v) => Ok(v),
            PrivateEntry::Method(v) => {
                #[cfg(feature = "jit")]
                if self.jit_prop_exit_kind == 3 {
                    self.stats.jit_exit_private_method_or_in += 1;
                    self.jit_prop_exit_kind = 0;
                }
                Ok(v)
            }
            PrivateEntry::Accessor { get: Some(g), .. } => {
                if ic_idx != u16::MAX
                    && let Some(b) = bag
                    && obj.as_handle() == Some(b)
                    && let Some((shape, slot, _attrs)) =
                        self.heap.private_slot(b, key, &self.shapes)
                    && let Some(gh) = g.as_handle()
                    && let Some(getter_proto_id) = match self.heap.cell(gh) {
                        Some(CellRef::Function(f))
                            if f.bound_this().is_none()
                                && f.bound_new_target().is_none_or(|v| v.is_undefined())
                                && !f.is_async()
                                && !f.is_generator() =>
                        {
                            Some(f.proto_id())
                        }
                        _ => None,
                    }
                {
                    let getter_has_context =
                        self.heap.func(gh).is_some_and(|f| f.context().is_some());
                    let ic_entry = crate::ic::ProtoIcEntry {
                        receiver_kind: HeapKind::Object,
                        receiver_shape: shape,
                        expected_proto: None,
                        proto_shape: None,
                        holder_handle: Handle::new(HeapKind::Object, 0),
                        holder_slot: slot,
                        getter: None,
                        getter_proto_id: Some(getter_proto_id),
                        getter_has_context,
                        fast_getter_id: None,
                        cell: None,
                    };
                    let mut ext_delta = 0usize;
                    let recorded = if let Some(proto) = self.protos.get_mut(proto_id as usize)
                        && let Some((ic, ic_delta)) = proto.ic_mut_with_delta(ic_idx as usize)
                    {
                        ext_delta += ic_delta;
                        if ic.record_proto(ic_entry) {
                            proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if ext_delta > 0 {
                        self.add_proto_external_bytes(proto_id as usize, ext_delta);
                    }
                    if recorded {
                        self.mark_proto_ic_young(proto_id);
                    }
                }
                #[cfg(feature = "jit")]
                if self.jit_prop_exit_kind == 3 {
                    self.stats.jit_exit_getter_private += 1;
                    self.jit_prop_exit_kind = 0;
                }
                self.call_value(g, obj, &[])
            }
            PrivateEntry::Accessor { get: None, .. } => Err(EcmaError::TypeError(format!(
                "'{}' was defined without a getter",
                display_private_name(&self.shapes.key_name(key))
            ))),
        }
    }

    /// Reads a private data member through the inline cache only.
    ///
    /// Returns `None` on a cache miss. A hit implies the brand check passed.
    #[inline]
    pub(crate) fn try_get_private_ic(
        &mut self,
        obj: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> Option<JsValue> {
        let bag = self.private_bag_peek(obj)?;
        let shape = match self.heap.obj(bag) {
            Some(o) if !o.is_dict() => o.shape(),
            _ => return None,
        };
        let slot = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic_slot(ic_idx as usize))
            .and_then(|ic| ic.lookup(shape))?;
        let v = self.heap.get_object_slot(bag, slot)?;
        self.stats.ic_hits += 1;
        Some(v)
    }

    /// Writes a private field through the inline cache only.
    ///
    /// Returns `false` on a cache miss. The cache records writable private fields only.
    #[inline]
    pub(crate) fn try_set_private_ic(
        &mut self,
        obj: JsValue,
        val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> bool {
        let Some(bag) = self.private_bag_peek(obj) else {
            return false;
        };
        let shape = match self.heap.obj(bag) {
            Some(o) if !o.is_dict() => o.shape(),
            _ => return false,
        };
        let Some(slot) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic_slot(ic_idx as usize))
            .and_then(|ic| ic.lookup(shape))
        else {
            return false;
        };
        if !self.heap.set_object_slot_in_place(bag, slot, val) {
            return false;
        }
        self.stats.ic_hits += 1;
        true
    }

    /// Returns the private member holder of `obj` without allocating one.
    #[inline]
    pub(super) fn private_bag_peek(&self, obj: JsValue) -> Option<crate::value::Handle> {
        let h = obj.as_handle()?;
        match h.kind() {
            HeapKind::Object => Some(h),
            HeapKind::Function => self.heap.func(h).and_then(|f| f.props()),
            HeapKind::Proxy => self.heap.proxy(h).and_then(|p| p.private_bag),
            HeapKind::String | HeapKind::BigInt | HeapKind::Symbol | HeapKind::Context => None,
            _ => self.private_bags.get(&h).copied(),
        }
    }

    /// Writes a private member (`#name`) with brand checking.
    ///
    /// Writable private fields on shape-mode objects hit the inline cache at
    /// `(proto_id, ic_idx)`. Pass `u16::MAX` as `ic_idx` to skip caching.
    pub(crate) fn exec_set_private(
        &mut self,
        obj: JsValue,
        key: PropertyKey,
        val: JsValue,
        proto_id: u32,
        ic_idx: u16,
    ) -> EcmaResult<()> {
        let bag = self.private_bag_handle(obj, false)?;
        if let Some(bag) = bag
            && let Some((shape, slot, attrs)) = self.heap.private_slot(bag, key, &self.shapes)
            && attrs.is_writable_data()
            && self.heap.set_object_slot_in_place(bag, slot, val)
        {
            let ext_delta = if let Some(proto) = self.protos.get_mut(proto_id as usize)
                && let Some(ic) = proto.ic_slot_mut(ic_idx as usize)
            {
                let (changed, delta) = ic.record_with_delta(shape, slot);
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
            return Ok(());
        }
        let entry = bag.and_then(|b| self.heap.get_private(b, key, &self.shapes));
        let Some(entry) = entry else {
            let key_name = self.shapes.key_name(key);
            let display = display_private_name(&key_name);
            let msg = if obj.is_null() {
                format!("Cannot set properties of null (setting '{display}')")
            } else if obj.is_undefined() {
                format!("Cannot set properties of undefined (setting '{display}')")
            } else {
                format!(
                    "Cannot write private member {display} to an object whose class did not declare it"
                )
            };
            return Err(EcmaError::TypeError(msg));
        };
        match entry {
            PrivateEntry::Field(_) => {
                if let Some(b) = bag {
                    let _ = self.heap.set_private(b, key, val, &self.shapes);
                }
                Ok(())
            }
            PrivateEntry::Method(_) => Err(EcmaError::TypeError(format!(
                "Private method '{}' is not writable",
                display_private_name(&self.shapes.key_name(key))
            ))),
            PrivateEntry::Accessor { set: Some(s), .. } => {
                if ic_idx != u16::MAX
                    && let Some(b) = bag
                    && obj.as_handle() == Some(b)
                    && let Some((shape, slot, _attrs)) =
                        self.heap.private_slot(b, key, &self.shapes)
                    && let Some(setter_proto_id) =
                        match s.as_handle().and_then(|h| self.heap.cell(h)) {
                            Some(CellRef::Function(f))
                                if f.bound_this().is_none()
                                    && f.bound_new_target().is_none_or(|v| v.is_undefined())
                                    && !f.is_async()
                                    && !f.is_generator() =>
                            {
                                Some(f.proto_id())
                            }
                            _ => None,
                        }
                {
                    let ic_entry = crate::ic::ProtoSetterIcEntry {
                        receiver_shape: shape,
                        expected_proto: None,
                        holder_slot: slot,
                        setter: JsValue::undefined(),
                        setter_proto_id: Some(setter_proto_id),
                        cell: None,
                    };
                    let mut ext_delta = 0usize;
                    let recorded = if let Some(proto) = self.protos.get_mut(proto_id as usize)
                        && let Some((ic, ic_delta)) = proto.ic_mut_with_delta(ic_idx as usize)
                    {
                        ext_delta += ic_delta;
                        if ic.record_proto_setter(ic_entry) {
                            proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if ext_delta > 0 {
                        self.add_proto_external_bytes(proto_id as usize, ext_delta);
                    }
                    if recorded {
                        self.mark_proto_ic_young(proto_id);
                    }
                }
                #[cfg(feature = "jit")]
                if self.jit_prop_exit_kind == 4 {
                    self.stats.jit_exit_setter_private += 1;
                    self.jit_prop_exit_kind = 0;
                }
                self.call_value(s, obj, &[val])?;
                Ok(())
            }
            PrivateEntry::Accessor { set: None, .. } => Err(EcmaError::TypeError(format!(
                "'{}' was defined without a setter",
                display_private_name(&self.shapes.key_name(key))
            ))),
        }
    }

    /// Checks whether private member (`#name`) exists on an object or class constructor.
    pub(super) fn exec_has_private(&self, obj: JsValue, key: PropertyKey) -> bool {
        self.private_bag_peek(obj)
            .is_some_and(|bag| self.heap.has_private(bag, key, &self.shapes))
    }

    /// Returns `true` if `val` satisfies ES2024 `IsConstructor`.
    fn is_constructor_value(&self, val: JsValue) -> bool {
        let mut cur = val;
        for _ in 0..MAX_PROTO_DEPTH {
            let Some(h) = cur.as_handle() else {
                return false;
            };
            match self.heap.cell(h) {
                Some(CellRef::Function(f)) => {
                    return !self.is_non_ctor_closure(f)
                        && self
                            .protos
                            .get(f.proto_id() as usize)
                            .is_some_and(|p| !p.is_arrow && !p.is_async && !p.is_generator);
                }
                Some(CellRef::NativeFn(id)) => match self.natives.get(id.0 as usize) {
                    Some(NativeCallable::HostCtor { .. } | NativeCallable::BuiltinCtor { .. }) => {
                        return true;
                    }
                    Some(NativeCallable::Bound { target, .. }) => cur = *target,
                    _ => return false,
                },
                Some(CellRef::Proxy(px)) if !px.revoked => cur = px.target,
                _ => return false,
            }
        }
        false
    }

    /// Executes `OpCode::InheritClass` per ES2024 §15.7.14.
    pub(super) fn exec_inherit_class(
        &mut self,
        frame_idx: usize,
        sub_ctor: u16,
        super_ctor: u16,
    ) -> EcmaResult<()> {
        let sub_v = self.read_reg(frame_idx, sub_ctor);
        let sup_v = self.read_reg(frame_idx, super_ctor);
        let Some(sub_h) = sub_v.as_handle() else {
            return Ok(());
        };
        if sup_v.is_null() {
            let sub_proto = self.ensure_fn_prototype(sub_h)?;
            if let Some(sp) = sub_proto {
                let old_p = self.heap.obj(sp).and_then(|o| o.proto());
                if let Some(mut o) = self.heap.obj_mut(sp) {
                    o.set_proto(None);
                }
                self.on_set_prototype_of(sp, old_p, None);
            }
            if let Some(mut f) = self.heap.func_mut(sub_h) {
                f.set_super_ctor(self.cur_realm.function_proto);
                f.set_proto(self.cur_realm.function_proto);
            }
            return Ok(());
        }
        if !self.is_constructor_value(sup_v) {
            return Err(EcmaError::TypeError(format!(
                "Class extends value {} is not a constructor or null",
                self.format_value(sup_v)
            )));
        }
        let sup_proto_val = if let Some(sup_h) = sup_v.as_handle()
            && let Some(id) = self.heap.native_fn(sup_h)
            && matches!(
                self.natives.get(id.0 as usize),
                Some(NativeCallable::BuiltinCtor { .. })
            )
            && !self.native_props.get(&id.0).is_some_and(|bag| {
                self.heap
                    .get_property_descriptor(*bag, "prototype", &self.shapes)
                    .is_some()
            }) {
            JsValue::undefined()
        } else {
            self.get_property(sup_v, "prototype")?
        };
        let proto_parent = if sup_proto_val.is_null() {
            None
        } else if let Some(h) = sup_proto_val.as_handle()
            && !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        {
            Some(h)
        } else {
            return Err(EcmaError::TypeError(
                "Superclass prototype is not an object or null".into(),
            ));
        };
        let sub_proto = self.ensure_fn_prototype(sub_h)?;
        if let Some(sp) = sub_proto {
            let old_p = self.heap.obj(sp).and_then(|o| o.proto());
            if let Some(supp) = proto_parent {
                self.heap.mark_as_prototype(supp);
            }
            if let Some(mut o) = self.heap.obj_mut(sp) {
                o.set_proto(proto_parent);
            }
            self.on_set_prototype_of(sp, old_p, proto_parent);
        }
        if let Some(sup_h) = sup_v.as_handle()
            && let Some(mut f) = self.heap.func_mut(sub_h)
        {
            f.set_super_ctor(Some(sup_h));
            f.set_proto(Some(sup_h));
        }
        Ok(())
    }

    /// Executes `OpCode::PushWith`, coercing `null`/`undefined` to `TypeError`.
    pub(super) fn exec_push_with(&mut self, frame_idx: usize, obj_reg: u16) -> EcmaResult<()> {
        let val = self.read_reg(frame_idx, obj_reg);
        if val.is_nullish() {
            return Err(EcmaError::TypeError(
                "Cannot convert undefined or null to object".into(),
            ));
        }
        if let Some(f) = self.frames.extras_or_alloc(frame_idx) {
            f.with_stack.push(val);
        }
        Ok(())
    }

    /// ECMA-262 §9.1.1.2.1 `ObjectEnvironment.HasBinding(N)` for `with` environments.
    pub(super) fn with_object_has_binding(&mut self, obj: JsValue, name: &str) -> EcmaResult<bool> {
        let has = if let Some(h) = obj.as_handle()
            && h.kind() == HeapKind::Proxy
        {
            let key = self.heap.alloc_string(name)?;
            crate::builtins::proxy_has(self, h, key)?
        } else {
            self.has_property_str(obj, name)
        };
        if !has {
            return Ok(false);
        }
        if let Some(sym_ctor) = self.cur_realm.globals.get("Symbol").copied()
            && let Ok(unscop_sym) = self.get_property(sym_ctor, "unscopables")
            && unscop_sym
                .as_handle()
                .is_some_and(|sh| self.heap.symbol(sh).is_some())
        {
            let unscop_key = self.to_property_key(unscop_sym).into_owned();
            let unscopables = self.get_property(obj, &unscop_key)?;
            if let Some(uh) = unscopables.as_handle()
                && !matches!(
                    uh.kind(),
                    HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                )
            {
                let blocked_val = self.get_property(unscopables, name)?;
                if self.is_truthy(blocked_val) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Executes `OpCode::HasWithProp`, searching `frame.with_stack` from top to bottom.
    ///
    /// Only the entries `depths` are searched, counted from the innermost. An end of 0 means all.
    pub(super) fn exec_has_with_prop(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        dst: u16,
        name_idx: u16,
        out_obj: u16,
        depths: std::ops::Range<u16>,
    ) -> EcmaResult<()> {
        let stack = self
            .frames
            .extras(frame_idx)
            .map(|f| f.with_stack.clone())
            .unwrap_or_default();
        if stack.is_empty() {
            self.write_reg(frame_idx, dst, JsValue::from_bool(false));
            return Ok(());
        }
        let name_arc = self.read_const_str_arc(proto_id, name_idx);
        let name = name_arc.as_deref().unwrap_or("");
        let limit = if depths.end == 0 {
            stack.len()
        } else {
            usize::from(depths.end)
        };
        let skip = usize::from(depths.start);
        for obj in stack.into_iter().rev().take(limit).skip(skip) {
            if self.with_object_has_binding(obj, name)? {
                self.write_reg(frame_idx, out_obj, obj);
                self.write_reg(frame_idx, dst, JsValue::from_bool(true));
                return Ok(());
            }
        }
        self.write_reg(frame_idx, dst, JsValue::from_bool(false));
        Ok(())
    }

    /// Walks the prototype chain of `start` looking for a `Proxy` before any own property `key`.
    pub(crate) fn find_proto_proxy_for_has(&self, start: Handle, key: &str) -> Option<Handle> {
        let mut cur = match start.kind() {
            HeapKind::Proxy => return Some(start),
            HeapKind::Object => {
                if self
                    .heap
                    .get_own_property(start, key, &self.shapes)
                    .is_some()
                {
                    return None;
                }
                if let Some(gt_realm) = self.realm_of_global_this(start)
                    && let Some(state) = self.realm_state(gt_realm)
                    && (state.globals.contains_key(key) || {
                        let bit = Self::lazy_builtin_bit(key);
                        bit != 0 && (state.lazy_builtins & bit) == 0
                    })
                {
                    return None;
                }
                match self.heap.obj(start) {
                    Some(o) => o.proto(),
                    _ => None,
                }
            }
            HeapKind::Array => {
                if key == "length" {
                    return None;
                }
                if let Ok(idx) = key.parse::<usize>()
                    && let Some(arr) = self.heap.array(start)
                    && idx < arr.len()
                    && !arr[idx].is_empty()
                {
                    return None;
                }
                if self.array_props_len > 0
                    && let Some(super::state::ArrayPropBag::Obj(bag)) = self.array_props.get(&start)
                    && self
                        .heap
                        .get_own_property(*bag, key, &self.shapes)
                        .is_some()
                {
                    return None;
                }
                self.effective_builtin_proto(start, self.cur_realm.array_proto)
            }
            HeapKind::TypedArray => {
                if super::ops::canonical_numeric_index_string(key).is_some() {
                    return None;
                }
                if self.array_props_len > 0
                    && let Some(super::state::ArrayPropBag::Obj(bag)) = self.array_props.get(&start)
                    && self
                        .heap
                        .get_own_property(*bag, key, &self.shapes)
                        .is_some()
                {
                    return None;
                }
                match self.heap.typed_array(start) {
                    Some(ta) => self.effective_builtin_proto(
                        start,
                        self.cur_realm
                            .typed_array_protos
                            .get(ta.kind as usize)
                            .copied()
                            .flatten()
                            .or(self.cur_realm.typed_array_proto),
                    ),
                    _ => self.effective_builtin_proto(start, self.cur_realm.typed_array_proto),
                }
            }
            HeapKind::Function => {
                let func = self.heap.func(start);
                if key == "name"
                    || (key == "prototype"
                        && func.is_some_and(|f| f.prototype().is_some() || f.has_lazy_proto()))
                {
                    return None;
                }
                if let Some(f) = func
                    && let Some(props) = f.props()
                    && self
                        .heap
                        .get_own_property(props, key, &self.shapes)
                        .is_some()
                {
                    return None;
                }
                self.callable_proto(start)
            }
            _ => return None,
        };
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > MAX_PROTO_DEPTH {
                break;
            }
            guard += 1;
            match self.heap.cell(h) {
                Some(CellRef::Proxy(_)) => return Some(h),
                Some(CellRef::Object(o)) => {
                    if self.heap.get_own_property(h, key, &self.shapes).is_some() {
                        return None;
                    }
                    cur = o.proto();
                }
                Some(CellRef::Array(arr)) => {
                    if key == "length" {
                        return None;
                    }
                    if let Ok(idx) = key.parse::<usize>()
                        && idx < arr.len()
                        && !arr[idx].is_empty()
                    {
                        return None;
                    }
                    if self.array_props_len > 0
                        && let Some(super::state::ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                        && self
                            .heap
                            .get_own_property(*bag, key, &self.shapes)
                            .is_some()
                    {
                        return None;
                    }
                    cur = self.effective_builtin_proto(h, self.cur_realm.array_proto);
                }
                Some(CellRef::TypedArray(ta)) => {
                    if super::ops::canonical_numeric_index_string(key).is_some() {
                        return None;
                    }
                    if self.array_props_len > 0
                        && let Some(super::state::ArrayPropBag::Obj(bag)) = self.array_props.get(&h)
                        && self
                            .heap
                            .get_own_property(*bag, key, &self.shapes)
                            .is_some()
                    {
                        return None;
                    }
                    cur = self.effective_builtin_proto(
                        h,
                        self.cur_realm
                            .typed_array_protos
                            .get(ta.kind as usize)
                            .copied()
                            .flatten()
                            .or(self.cur_realm.typed_array_proto),
                    );
                }
                Some(CellRef::Function(f)) => {
                    if (key == "prototype" && (f.prototype().is_some() || f.has_lazy_proto()))
                        || key == "name"
                    {
                        return None;
                    }
                    if let Some(props) = f.props()
                        && self
                            .heap
                            .get_own_property(props, key, &self.shapes)
                            .is_some()
                    {
                        return None;
                    }
                    cur = self.callable_proto(h);
                }
                _ => break,
            }
        }
        None
    }

    /// Returns `true` if `key` exists as an own or inherited property on `obj`.
    pub(crate) fn has_property_str(&self, obj: JsValue, key: &str) -> bool {
        let Some(handle) = obj.as_handle() else {
            return false;
        };
        // Own properties of built-in instances live in a side bag.
        if self.array_props_len > 0
            && let Some(super::state::ArrayPropBag::Obj(bag)) = self.array_props.get(&handle)
            && self
                .heap
                .get_own_property(*bag, key, &self.shapes)
                .is_some()
        {
            return true;
        }
        let proto = match handle.kind() {
            HeapKind::Object => {
                if self
                    .heap
                    .get_own_property(handle, key, &self.shapes)
                    .is_some()
                {
                    return true;
                }
                if let Some(gt_realm) = self.realm_of_global_this(handle)
                    && let Some(state) = self.realm_state(gt_realm)
                    && (state.globals.contains_key(key) || {
                        let bit = Self::lazy_builtin_bit(key);
                        bit != 0 && (state.lazy_builtins & bit) == 0
                    })
                {
                    return true;
                }
                match self.heap.obj(handle) {
                    Some(o) => o.proto(),
                    _ => None,
                }
            }
            HeapKind::Array => {
                if key == "length" {
                    return true;
                }
                if let Ok(idx) = key.parse::<usize>()
                    && let Some(arr) = self.heap.array(handle)
                    && idx < arr.len()
                    && !arr[idx].is_empty()
                {
                    return true;
                }
                if self.array_props_len > 0
                    && let Some(entry) = self.array_props.get(&handle)
                {
                    let super::state::ArrayPropBag::Obj(bag) = entry;
                    if self
                        .heap
                        .get_own_property(*bag, key, &self.shapes)
                        .is_some()
                    {
                        return true;
                    }
                }
                if matches!(key, "index" | "input" | "groups")
                    && self.get_regexp_match(handle).is_some()
                {
                    return true;
                }
                self.effective_builtin_proto(handle, self.cur_realm.array_proto)
            }
            HeapKind::Function => {
                let func = self.heap.func(handle);
                if key == "name"
                    || (key == "prototype"
                        && func.is_some_and(|f| f.prototype().is_some() || f.has_lazy_proto()))
                {
                    return true;
                }
                if let Some(f) = func
                    && let Some(props) = f.props()
                    && self
                        .heap
                        .get_own_property(props, key, &self.shapes)
                        .is_some()
                {
                    return true;
                }
                self.callable_proto(handle)
            }
            HeapKind::String => self.cur_realm.string_proto,
            HeapKind::Promise => self.cur_realm.promise_proto,
            HeapKind::Map => self.cur_realm.map_proto,
            HeapKind::Set => self.cur_realm.set_proto,
            HeapKind::Symbol => {
                if key == "description" {
                    return true;
                }
                self.cur_realm.symbol_proto
            }
            HeapKind::ArrayBuffer => {
                if key == "byteLength" || key == "maxByteLength" || key == "resizable" {
                    return true;
                }
                self.cur_realm
                    .array_buffer_proto
                    .or(self.cur_realm.object_proto)
            }
            HeapKind::SharedArrayBuffer => {
                if key == "byteLength" {
                    return true;
                }
                self.cur_realm
                    .shared_array_buffer_proto
                    .or(self.cur_realm.object_proto)
            }
            HeapKind::DataView => {
                if matches!(key, "buffer" | "byteOffset" | "byteLength") {
                    return true;
                }
                self.cur_realm
                    .data_view_proto
                    .or(self.cur_realm.object_proto)
            }
            HeapKind::Proxy => return false,
            HeapKind::WeakMap => {
                self.effective_builtin_proto(handle, self.cur_realm.weak_map_proto)
            }
            HeapKind::WeakSet => {
                self.effective_builtin_proto(handle, self.cur_realm.weak_set_proto)
            }
            HeapKind::WeakRef => {
                self.effective_builtin_proto(handle, self.cur_realm.weak_ref_proto)
            }
            HeapKind::FinalizationRegistry => {
                self.effective_builtin_proto(handle, self.cur_realm.finalization_registry_proto)
            }
            HeapKind::BigInt => self.cur_realm.bigint_proto,
            HeapKind::Iterator => self.cur_realm.iterator_proto,
            HeapKind::Context => return false,
            HeapKind::TypedArray => {
                if let Some(n) = super::ops::canonical_numeric_index_string(key) {
                    return super::ops::typed_array_valid_index(&self.heap, handle, n).is_some();
                }
                if self.array_props_len > 0
                    && let Some(super::state::ArrayPropBag::Obj(bag)) =
                        self.array_props.get(&handle)
                    && self
                        .heap
                        .get_own_property(*bag, key, &self.shapes)
                        .is_some()
                {
                    return true;
                }
                match self.heap.typed_array(handle) {
                    Some(ta) => self.effective_builtin_proto(
                        handle,
                        self.cur_realm
                            .typed_array_protos
                            .get(ta.kind as usize)
                            .copied()
                            .flatten()
                            .or(self.cur_realm.typed_array_proto),
                    ),
                    _ => self.effective_builtin_proto(handle, self.cur_realm.typed_array_proto),
                }
            }
            HeapKind::RegExp => {
                if matches!(
                    key,
                    "source"
                        | "flags"
                        | "ignoreCase"
                        | "multiline"
                        | "dotAll"
                        | "global"
                        | "lastIndex"
                ) {
                    return true;
                }
                self.cur_realm.regexp_proto
            }
            HeapKind::Generator => {
                let is_async = match self.heap.generator(handle) {
                    Some(g) => g.is_async,
                    _ => false,
                };
                if is_async {
                    self.cur_realm.async_generator_proto
                } else {
                    self.cur_realm.generator_proto
                }
            }
            HeapKind::NativeFn => {
                if let Some(id) = self.heap.native_fn(handle) {
                    let nid = id.0;
                    if key == "prototype"
                        && matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::HostCtor { .. }
                                    | NativeCallable::BuiltinCtor { .. }
                            )
                        )
                    {
                        return true;
                    }
                    if let Some(bag) = self.native_props.get(&nid).copied()
                        && self.heap.get_own_property(bag, key, &self.shapes).is_some()
                    {
                        return true;
                    }
                }
                self.callable_proto(handle)
            }
        };
        let mut cur = proto;
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > MAX_PROTO_DEPTH {
                break;
            }
            guard += 1;
            match self.heap.cell(h) {
                Some(CellRef::Object(o)) => {
                    if self.heap.get_own_property(h, key, &self.shapes).is_some() {
                        return true;
                    }
                    cur = o.proto();
                }
                Some(CellRef::Function(f)) => {
                    if (key == "prototype" && (f.prototype().is_some() || f.has_lazy_proto()))
                        || key == "name"
                    {
                        return true;
                    }
                    if let Some(props) = f.props()
                        && self
                            .heap
                            .get_own_property(props, key, &self.shapes)
                            .is_some()
                    {
                        return true;
                    }
                    cur = self.callable_proto(h);
                }
                Some(CellRef::NativeFn(id)) => {
                    let nid = id.0;
                    if let Some(bag) = self.native_props.get(&nid).copied()
                        && self.heap.get_own_property(bag, key, &self.shapes).is_some()
                    {
                        return true;
                    }
                    cur = self.callable_proto(h);
                }
                _ => break,
            }
        }
        false
    }

    /// Ensures the well-known `Symbol.hasInstance` property key is cached on `self`.
    fn ensure_has_instance_key(&mut self) -> Option<crate::PropertyKey> {
        if let Some(key) = self.symbol_has_instance_key {
            return Some(key);
        }
        let sym_id = self
            .symbol_descriptions
            .iter()
            .filter_map(|(&id, desc)| (desc.as_deref() == Some("Symbol.hasInstance")).then_some(id))
            .min()?;
        let key_str = format!("{}{sym_id}", super::SYMBOL_KEY_PREFIX);
        let key = crate::PropertyKey::Symbol(self.shapes.atoms.intern(&key_str));
        self.symbol_has_instance_key = Some(key);
        self.symbol_has_instance_str = Some(key_str);
        Some(key)
    }

    /// Returns `true` if `ctor` and its `[[Prototype]]` chain of functions do not
    /// define an own `[Symbol.hasInstance]`, so the non-writable, non-configurable
    /// `Function.prototype[Symbol.hasInstance]` applies.
    pub(super) fn inherits_default_has_instance(
        &self,
        ctor: Handle,
        has_inst_key: crate::PropertyKey,
    ) -> bool {
        let mut cur = ctor;
        for _ in 0..MAX_PROTO_DEPTH {
            let Some(f) = self.heap.func(cur) else {
                return self.cur_realm.function_proto == Some(cur);
            };
            if let Some(bag) = f.props() {
                let has_own = match self.heap.obj(bag) {
                    Some(obj) if !obj.is_dict() => {
                        self.shapes.lookup_key(obj.shape(), has_inst_key).is_some()
                    }
                    _ => self
                        .heap
                        .get_property_descriptor_key(bag, has_inst_key, &self.shapes)
                        .is_some(),
                };
                if has_own {
                    return false;
                }
            }
            if f.has_null_proto() {
                return false;
            }
            match f.proto() {
                Some(parent) => cur = parent,
                None => return true,
            }
        }
        false
    }

    /// Allocation-free `instanceof` for a plain object and an ordinary function or class.
    ///
    /// Returns `None` when the generic path must decide.
    fn try_instanceof_plain(&self, inst: JsValue, ctor: JsValue) -> Option<bool> {
        let has_inst_key = self.symbol_has_instance_key?;
        let ih = inst.as_handle().filter(|h| h.kind() == HeapKind::Object)?;
        let ch = ctor
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Function)?;
        let target = {
            let f = self.heap.func(ch)?;
            if let Some(bag) = f.props() {
                let proto_val = match self.heap.obj(bag) {
                    Some(obj) if !obj.is_dict() => {
                        let shape = obj.shape();
                        match self.shapes.lookup_key(shape, self.prototype_key) {
                            Some(slot) => {
                                if self.shapes.slot_attrs(shape, slot).is_accessor() {
                                    return None;
                                }
                                Some(obj.slot(slot).unwrap_or_else(JsValue::undefined))
                            }
                            None => None,
                        }
                    }
                    _ => match self.heap.get_property_descriptor_key(
                        bag,
                        self.prototype_key,
                        &self.shapes,
                    ) {
                        Some((val, desc)) => {
                            if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                                return None;
                            }
                            Some(val)
                        }
                        None => None,
                    },
                };
                match proto_val {
                    Some(val) => val.as_handle().filter(|h| {
                        !matches!(
                            h.kind(),
                            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                        )
                    })?,
                    None => f.prototype()?,
                }
            } else {
                f.prototype()?
            }
        };
        if !self.inherits_default_has_instance(ch, has_inst_key) {
            return None;
        }
        let mut cur = self.heap.obj(ih)?.proto();
        for _ in 0..MAX_PROTO_DEPTH {
            let Some(p) = cur else {
                return Some(false);
            };
            if p == target {
                return Some(true);
            }
            cur = self.heap.obj(p)?.proto();
        }
        None
    }

    /// Executes `OpCode::Instanceof` and records an inline cache entry at `(proto_id, pc)`
    /// when both operands satisfy the ordinary non-dict object + default `Symbol.hasInstance` rules.
    pub(crate) fn exec_instanceof_ic(
        &mut self,
        proto_id: u32,
        pc: u32,
        inst: JsValue,
        ctor: JsValue,
    ) -> EcmaResult<bool> {
        let _ = self.ensure_has_instance_key();
        let plain_res = self.try_instanceof_plain(inst, ctor);
        let result = match plain_res {
            Some(found) => {
                #[cfg(feature = "ic-check")]
                self.ic_check_verify_instanceof(
                    inst,
                    ctor,
                    found,
                    proto_id,
                    pc,
                    "interp_instanceof_plain",
                );
                found
            }
            None => self.exec_instanceof(inst, ctor)?,
        };
        if let Some(ih) = inst.as_handle().filter(|h| h.kind() == HeapKind::Object)
            && let Some(obj) = self.heap.obj(ih)
            && !obj.is_dict()
            && let Some(has_inst_key) = self.symbol_has_instance_key
            && let Some(ch) = ctor.as_handle()
        {
            let receiver_shape = obj.shape();
            let receiver_proto = obj.proto();
            let cacheable = match ch.kind() {
                HeapKind::Function => plain_res.is_some(),
                HeapKind::NativeFn => {
                    if let Some(id) = self.heap.native_fn(ch) {
                        let nid = id.0;
                        let is_ctor = matches!(
                            self.natives.get(nid as usize),
                            Some(
                                NativeCallable::HostCtor { .. }
                                    | NativeCallable::BuiltinCtor { .. }
                            )
                        );
                        let has_own_override = self.native_props.get(&nid).is_some_and(|&bag| {
                            self.heap
                                .get_property_descriptor_key(bag, has_inst_key, &self.shapes)
                                .is_some()
                                || self
                                    .heap
                                    .get_property_descriptor_key(
                                        bag,
                                        self.prototype_key,
                                        &self.shapes,
                                    )
                                    .is_some()
                        });
                        let default_proto = !self.native_null_protos.contains(&nid)
                            && match self.native_protos.get(&nid).copied() {
                                None => true,
                                Some(p) => self.cur_realm.function_proto == Some(p),
                            };
                        is_ctor && !has_own_override && default_proto
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if cacheable {
                let proto_cell = self.validity_cell_guard_for(receiver_proto);
                let ctor_cell = self.validity_cell_guard_for(ctor.as_handle());
                let entry = crate::ic::InstanceofIcEntry {
                    receiver_shape,
                    receiver_proto,
                    ctor_bits: ctor.to_bits(),
                    result,
                    proto_cell,
                    ctor_cell,
                };
                let (changed, added) = self
                    .protos
                    .get_mut(proto_id as usize)
                    .map_or((false, 0), |p| p.record_instanceof_ic(pc, entry));
                if added > 0 {
                    self.add_proto_external_bytes(proto_id as usize, added);
                }
                if changed {
                    self.mark_proto_ic_young(proto_id);
                }
            }
        }
        Ok(result)
    }
    /// Executes `OpCode::Instanceof` with `Symbol.hasInstance` dispatch (ES2024 §13.10.2)
    /// and a prototype-walk cycle guard.
    pub(crate) fn exec_instanceof(&mut self, inst: JsValue, ctor: JsValue) -> EcmaResult<bool> {
        if let Some(found) = self.try_instanceof_plain(inst, ctor) {
            return Ok(found);
        }
        let Some(mut ch) = ctor.as_handle().filter(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) else {
            return Err(EcmaError::TypeError(
                "Right-hand side of 'instanceof' is not an object".into(),
            ));
        };
        let has_inst_key = self.ensure_has_instance_key();
        // Plain JS functions/classes with no own props and default proto cannot override
        // the non-writable, non-configurable `Function.prototype[Symbol.hasInstance]`.
        let skip_has_instance = self
            .heap
            .func(ch)
            .is_some_and(|f| f.props().is_none() && f.proto().is_none() && !f.has_null_proto());
        if !skip_has_instance
            && let Some(has_inst_key) = has_inst_key
            && !self.inherits_default_has_instance(ch, has_inst_key)
            && let Some(has_inst_str) = self.symbol_has_instance_str.clone()
        {
            let method = self.get_property(ctor, &has_inst_str)?;
            if !method.is_nullish() {
                if !Self::is_callable_value(method) {
                    return Err(EcmaError::TypeError(
                        "Symbol.hasInstance is not callable".into(),
                    ));
                }
                let result = self.call_value(method, ctor, &[inst])?;
                return Ok(self.is_truthy(result));
            }
        }
        let is_fn_proto = self.cur_realm.function_proto == Some(ch);
        if !is_fn_proto && !Self::is_callable_value(ctor) {
            return Err(EcmaError::TypeError(
                "Right-hand side of 'instanceof' is not callable".into(),
            ));
        }
        // Unwrap Bound functions per ES2024 OrdinaryHasInstance.
        for _ in 0..64 {
            let next = match self.heap.native_fn(ch) {
                Some(id) => match self.natives.get(id.0 as usize) {
                    Some(NativeCallable::Bound { target, .. }) => target.as_handle(),
                    _ => None,
                },
                _ => None,
            };
            if let Some(t) = next {
                ch = t;
            } else {
                break;
            }
        }
        let Some(ih) = inst.as_handle().filter(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) else {
            return Ok(false);
        };
        let ctor_val = JsValue::from_handle(ch);
        let proto_val = match self.heap.cell(ch) {
            Some(CellRef::Function(f)) if f.props().is_none() => {
                if let Some(ph) = f.prototype() {
                    JsValue::from_handle(ph)
                } else {
                    match self.ensure_fn_prototype(ch)? {
                        Some(ph) => JsValue::from_handle(ph),
                        None => JsValue::undefined(),
                    }
                }
            }
            Some(CellRef::NativeFn(id)) => match self.natives.get(id.0 as usize) {
                Some(
                    NativeCallable::HostCtor { prototype, .. }
                    | NativeCallable::BuiltinCtor { prototype, .. },
                ) => JsValue::from_handle(*prototype),
                _ => self.get_property(ctor_val, "prototype")?,
            },
            _ => self.get_property(ctor_val, "prototype")?,
        };
        let Some(target_proto) = proto_val.as_handle().filter(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) else {
            return Err(EcmaError::TypeError(
                "Function has non-object prototype in instanceof check".into(),
            ));
        };
        if let Some(o) = self.heap.obj(ih)
            && o.proto() == Some(target_proto)
        {
            return Ok(true);
        }
        let mut cur = if ih.kind() == HeapKind::Proxy {
            crate::builtins::proxy_get_prototype_of(self, ih)?.as_handle()
        } else {
            crate::builtins::get_proto_handle(self, ih)
        };
        let mut guard = 0usize;
        while let Some(p) = cur {
            if guard > MAX_PROTO_DEPTH {
                break;
            }
            guard += 1;
            if p == target_proto {
                return Ok(true);
            }
            cur = if p.kind() == HeapKind::Proxy {
                crate::builtins::proxy_get_prototype_of(self, p)?.as_handle()
            } else {
                crate::builtins::get_proto_handle(self, p)
            };
        }
        Ok(false)
    }

    /// Lazily materializes and caches a non-arrow function's `.prototype` object.
    pub(crate) fn ensure_fn_prototype(&mut self, fn_handle: Handle) -> EcmaResult<Option<Handle>> {
        let (is_async, is_generator, is_class_ctor) = match self.heap.func(fn_handle) {
            Some(f) => {
                if f.prototype().is_some() {
                    return Ok(f.prototype());
                }
                if !f.has_lazy_proto() {
                    return Ok(None);
                }
                let is_class_ctor = self
                    .protos
                    .get(f.proto_id() as usize)
                    .is_some_and(|p| p.is_class_ctor);
                (f.is_async(), f.is_generator(), is_class_ctor)
            }
            _ => return Ok(None),
        };
        if is_async && !is_generator {
            if let Some(mut f) = self.heap.func_mut(fn_handle) {
                f.set_has_lazy_proto(false);
            }
            return Ok(None);
        }
        let realm = self
            .realm_state(self.heap.fn_realm(fn_handle))
            .unwrap_or(&self.cur_realm);
        let parent_proto = if is_generator && is_async {
            realm.async_generator_proto.or(realm.object_proto)
        } else if is_generator {
            realm.generator_proto.or(realm.object_proto)
        } else {
            realm.object_proto
        };
        let po = self.heap.alloc_object(parent_proto)?;
        if !is_generator {
            let desc = crate::property::PropertyDescriptor {
                kind: crate::property::PropertyKind::Data,
                attrs: crate::property::PropertyAttributes {
                    writable: true,
                    enumerable: false,
                    configurable: true,
                },
            };
            let _ = self.heap.define_property(
                po,
                "constructor",
                JsValue::from_handle(fn_handle),
                desc,
                &mut self.shapes,
            );
        }
        let existing_props = if let Some(mut f) = self.heap.func_mut(fn_handle) {
            f.set_prototype(Some(po));
            f.set_has_lazy_proto(false);
            f.props()
        } else {
            None
        };
        if is_class_ctor {
            let bag = match existing_props {
                Some(p) => p,
                None => {
                    let p = self.heap.alloc_object(self.cur_realm.object_proto)?;
                    if let Some(mut f) = self.heap.func_mut(fn_handle) {
                        f.set_props(Some(p));
                    }
                    p
                }
            };
            if self
                .heap
                .get_own_property(bag, "prototype", &self.shapes)
                .is_none()
            {
                let desc = crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(false, false, false),
                );
                let _ = self.heap.define_property(
                    bag,
                    "prototype",
                    JsValue::from_handle(po),
                    desc,
                    &mut self.shapes,
                );
            }
        }
        self.heap.write_barrier(fn_handle.index() as usize);
        Ok(Some(po))
    }

    /// Executes `OpCode::MakeClosure`.
    pub(super) fn exec_make_closure(
        &mut self,
        frame_idx: usize,
        dst: u16,
        child_id: u32,
    ) -> EcmaResult<()> {
        let closure = self.make_closure(frame_idx, child_id)?;
        self.write_reg(frame_idx, dst, closure);
        Ok(())
    }

    /// Allocates the closure for prototype `child_id` in the scope of frame `frame_idx`.
    ///
    /// An arrow binds `this` and `new.target` only when its body can observe them, so
    /// other arrows keep `FN_FLAG_DIRECT` and take the native call path.
    pub(crate) fn make_closure(&mut self, frame_idx: usize, child_id: u32) -> EcmaResult<JsValue> {
        let (is_async, is_generator, is_arrow, is_non_ctor, binds_lexical) =
            match self.protos.get(child_id as usize) {
                Some(p) => (
                    p.is_async,
                    p.is_generator,
                    p.is_arrow,
                    (p.call_flags & crate::bytecode::CALL_FLAG_NON_CONSTRUCTOR) != 0,
                    p.is_arrow && p.observes_lexical_this,
                ),
                None => return Err(EcmaError::TypeError("Missing child prototype".into())),
            };
        let context = self.frames.get(frame_idx).and_then(|f| f.context());
        let bound_this = if binds_lexical {
            self.frames.get(frame_idx).map(|f| f.this_val)
        } else {
            None
        };
        let bound_new_target = if binds_lexical && self.frames.get(frame_idx).is_some() {
            Some(self.frames.new_target(frame_idx))
        } else {
            None
        };
        let captured_with_stack = self
            .frames
            .extras(frame_idx)
            .filter(|f| !f.with_stack.is_empty())
            .map(|f| Box::new(f.with_stack.clone()));
        let active_fn = if binds_lexical {
            self.active_function_of_frame(frame_idx)
                .filter(|&h| self.heap.func(h).is_some_and(|f| f.super_ctor().is_some()))
        } else {
            None
        };
        // See `fn_default_proto`.
        let proto = if self.current_realm == RealmId::ROOT {
            None
        } else {
            self.cur_realm.fn_proto_for(is_async, is_generator)
        };
        let handle = self.heap.alloc(HeapObject::Function(JsClosure {
            proto_id: child_id,
            context,
            is_async,
            is_generator,
            has_lazy_proto: !is_arrow
                && !(is_async && !is_generator)
                && (!is_non_ctor || is_generator),
            prototype: None,
            props: None,
            super_ctor: None,
            proto,
            bound_this,
            bound_new_target,
            captured_with_stack,
        }))?;
        if let Some(af) = active_fn
            && let Some(mut f) = self.heap.func_mut(handle)
        {
            f.set_active_fn(Some(af));
        }
        let eval_id = self.frame_eval_id(frame_idx);
        if eval_id != 0 {
            self.heap.set_fn_eval_id(handle, eval_id);
        }
        if self.current_realm != RealmId::ROOT {
            self.heap.set_fn_realm(handle, self.current_realm);
        }
        Ok(JsValue::from_handle(handle))
    }

    /// Returns the active constructor/function handle for `frame_idx`.
    /// For arrow functions inside derived constructors, returns the captured
    /// enclosing derived constructor handle.
    pub(crate) fn active_function_of_frame(&self, frame_idx: usize) -> Option<Handle> {
        let callee_h = self.frames.get(frame_idx)?.callee.as_handle()?;
        if let Some(func) = self.heap.func(callee_h)
            && let Some(active) = func.active_fn()
        {
            return Some(active);
        }
        Some(callee_h)
    }

    /// Resolves the `super()` target constructor as `ActiveFunction.[[GetPrototypeOf]]()`.
    pub(super) fn resolve_super_ctor(&mut self, frame_idx: usize) -> EcmaResult<JsValue> {
        let Some(active_fn) = self.active_function_of_frame(frame_idx) else {
            return Err(EcmaError::TypeError(
                "Super constructor is not callable".into(),
            ));
        };
        let super_ctor = match self.prototype_of_handle(active_fn)? {
            Some(proto_h) => JsValue::from_handle(proto_h),
            None => JsValue::null(),
        };
        if !self.is_constructor_value(super_ctor) {
            let ctor_name = self
                .frames
                .get(frame_idx)
                .and_then(|f| self.protos.get(f.proto_id as usize))
                .and_then(|p| p.name.as_deref())
                .unwrap_or("");
            let super_s = if super_ctor
                .as_handle()
                .is_some_and(|h| self.cur_realm.function_proto == Some(h))
            {
                "null".to_owned()
            } else {
                self.format_value(super_ctor)
            };
            return Err(EcmaError::TypeError(format!(
                "Super constructor {super_s} of {ctor_name} is not a constructor"
            )));
        }
        Ok(super_ctor)
    }

    /// Executes `OpCode::New`.
    pub(crate) fn exec_new(&mut self, ctor: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
        self.exec_new_with_target(ctor, args, None)
    }

    /// Executes `OpCode::New` at `(caller_proto_id, pc)` and updates its [`crate::ic::ConstructIc`].
    pub(crate) fn exec_new_at_site(
        &mut self,
        caller_proto_id: u32,
        pc: u32,
        ctor: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let result = self.exec_new_with_target(ctor, args, None)?;
        let callee_bits = ctor.to_bits();
        if let Some((target_proto_id, cached_proto_bits)) = self
            .protos
            .get(caller_proto_id as usize)
            .and_then(|caller| caller.construct_ic(pc))
            .and_then(|ic| {
                let pb = ic.settled_prototype_bits(callee_bits)?;
                Some((ic.proto_id, pb))
            })
        {
            let current_proto_bits = ctor
                .as_handle()
                .filter(|h| h.kind() == HeapKind::Function)
                .and_then(|ch| self.heap.func(ch))
                .and_then(|f| f.prototype())
                .filter(|h| h.kind() == HeapKind::Object)
                .map(|h| JsValue::from_handle(h).to_bits());
            if current_proto_bits == Some(cached_proto_bits) {
                #[cfg(feature = "ic-check")]
                self.ic_check_verify_construct(
                    callee_bits,
                    target_proto_id,
                    cached_proto_bits,
                    caller_proto_id,
                    pc,
                    "interp_construct_ic",
                );
                #[cfg(not(feature = "ic-check"))]
                let _ = target_proto_id;
                return Ok(result);
            }
        }
        let candidate = ctor
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Function)
            .and_then(|ch| {
                let func = self.heap.func(ch)?;
                let proto_id = func.proto_id();
                let is_derived = func.super_ctor().is_some();
                let is_non_ctor = func.is_async()
                    || func.is_generator()
                    || self.is_non_ctor_closure(func)
                    || self
                        .protos
                        .get(proto_id as usize)
                        .is_some_and(|p| p.is_arrow || p.is_async || p.is_generator);
                if is_non_ctor {
                    None
                } else {
                    Some((ch, proto_id, is_derived))
                }
            });
        let Some((ch, target_proto_id, is_derived)) = candidate else {
            if let Some(caller) = self.protos.get_mut(caller_proto_id as usize) {
                caller.clear_construct_ic(pc);
            }
            return Ok(result);
        };
        let proto_handle = self
            .heap
            .func(ch)
            .and_then(|f| f.prototype())
            .filter(|h| h.kind() == HeapKind::Object);
        let Some(ph) = proto_handle else {
            if let Some(caller) = self.protos.get_mut(caller_proto_id as usize) {
                caller.clear_construct_ic(pc);
            }
            return Ok(result);
        };
        let prototype_bits = JsValue::from_handle(ph).to_bits();
        let result_slots = result
            .as_handle()
            .filter(|rh| rh.kind() == HeapKind::Object)
            .and_then(|rh| {
                let obj = self.heap.obj(rh)?;
                if obj.proto() == Some(ph) {
                    Some(self.shapes.get(obj.shape())?.slot_count())
                } else {
                    None
                }
            });
        let Some(ctor_cell) = self.validity_cell_guard_for(ctor.as_handle()) else {
            return Ok(result);
        };
        let mut added = 0usize;
        let mut changed = false;
        if let Some(caller) = self.protos.get_mut(caller_proto_id as usize) {
            let (c, ext) = caller.record_construct_ic(
                pc,
                (callee_bits, prototype_bits),
                target_proto_id,
                crate::ShapeId::ROOT,
                ctor_cell,
                is_derived,
            );
            changed = c;
            added = ext;
            if let Some(slots) = result_slots {
                caller.observe_construct_slot_count(pc, callee_bits, slots);
            }
        }
        if added > 0 {
            self.add_proto_external_bytes(caller_proto_id as usize, added);
        }
        if changed {
            self.mark_proto_ic_young(caller_proto_id);
        }
        Ok(result)
    }

    /// Executes `OpCode::SuperCall` at `(caller_proto_id, pc)` and updates its [`crate::ic::ConstructIc`].
    pub(crate) fn exec_super_call_at_site(
        &mut self,
        caller_proto_id: u32,
        pc: u32,
        parent_ctor: JsValue,
        new_target: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let is_native_builtin = parent_ctor
            .as_handle()
            .and_then(|h| match self.heap.native_fn(h) {
                Some(id) => Some(matches!(
                    self.natives.get(id.0 as usize),
                    Some(NativeCallable::Builtin(..))
                )),
                _ => None,
            })
            .unwrap_or(false);
        let result = self.exec_new_with_target(parent_ctor, args, Some(new_target))?;
        if is_native_builtin
            && !new_target.is_undefined()
            && let Some(new_h) = result.as_handle()
            && new_h.kind() == HeapKind::Object
            && let Some(op) = self
                .get_property(new_target, "prototype")
                .ok()
                .and_then(|v| v.as_handle())
                .filter(|h| h.kind() == HeapKind::Object)
            && let Some(mut no) = self.heap.obj_mut(new_h)
            && no.proto() != Some(op)
        {
            no.set_proto(Some(op));
            self.mark_proto_chain_as_prototype(op);
        }
        let callee_bits = parent_ctor.to_bits();
        if let Some((target_proto_id, cached_proto_bits)) = self
            .protos
            .get(caller_proto_id as usize)
            .and_then(|caller| caller.construct_ic(pc))
            .and_then(|ic| {
                let pb = ic.settled_prototype_bits(callee_bits)?;
                Some((ic.proto_id, pb))
            })
        {
            let current_nt_proto_bits = new_target
                .as_handle()
                .filter(|h| h.kind() == HeapKind::Function)
                .and_then(|h| self.heap.func(h))
                .and_then(|f| f.prototype())
                .filter(|h| h.kind() == HeapKind::Object)
                .map(|h| JsValue::from_handle(h).to_bits());
            if current_nt_proto_bits == Some(cached_proto_bits) {
                #[cfg(feature = "ic-check")]
                self.ic_check_verify_construct(
                    callee_bits,
                    target_proto_id,
                    0,
                    caller_proto_id,
                    pc,
                    "interp_super_construct_ic",
                );
                #[cfg(not(feature = "ic-check"))]
                let _ = target_proto_id;
                return Ok(result);
            }
        }
        let candidate = parent_ctor
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Function)
            .and_then(|ph_ctor| {
                let func = self.heap.func(ph_ctor)?;
                let proto_id = func.proto_id();
                let is_derived = func.super_ctor().is_some();
                let is_non_ctor = func.is_async()
                    || func.is_generator()
                    || self.is_non_ctor_closure(func)
                    || self
                        .protos
                        .get(proto_id as usize)
                        .is_some_and(|p| p.is_arrow || p.is_async || p.is_generator);
                if is_derived || is_non_ctor {
                    return None;
                }
                let nt_h = new_target
                    .as_handle()
                    .filter(|h| h.kind() == HeapKind::Function)?;
                let nt_proto = self
                    .heap
                    .func(nt_h)
                    .and_then(|nf| nf.prototype())
                    .filter(|h| h.kind() == HeapKind::Object)?;
                Some((proto_id, nt_proto))
            });
        let Some((parent_proto_id, nt_proto)) = candidate else {
            if let Some(caller) = self.protos.get_mut(caller_proto_id as usize) {
                caller.clear_construct_ic(pc);
            }
            return Ok(result);
        };
        let prototype_bits = JsValue::from_handle(nt_proto).to_bits();
        let result_slots = result
            .as_handle()
            .filter(|rh| rh.kind() == HeapKind::Object)
            .and_then(|rh| {
                let obj = self.heap.obj(rh)?;
                if obj.proto() == Some(nt_proto) {
                    Some(self.shapes.get(obj.shape())?.slot_count())
                } else {
                    None
                }
            });
        let mut added = 0usize;
        let mut changed = false;
        let Some(ctor_cell) = self.validity_cell_guard_for(parent_ctor.as_handle()) else {
            return Ok(result);
        };
        if let Some(caller) = self.protos.get_mut(caller_proto_id as usize) {
            let (c, ext) = caller.record_construct_ic(
                pc,
                (callee_bits, prototype_bits),
                parent_proto_id,
                crate::ShapeId::ROOT,
                ctor_cell,
                false,
            );
            changed = c;
            added = ext;
            if let Some(slots) = result_slots {
                caller.observe_construct_slot_count(pc, callee_bits, slots);
            }
        }
        if added > 0 {
            self.add_proto_external_bytes(caller_proto_id as usize, added);
        }
        if changed {
            self.mark_proto_ic_young(caller_proto_id);
        }
        Ok(result)
    }

    /// Executes constructor invocation with an optional explicit `new.target`.
    pub(crate) fn exec_new_with_target(
        &mut self,
        ctor: JsValue,
        args: &[JsValue],
        new_target: Option<JsValue>,
    ) -> EcmaResult<JsValue> {
        let Some(ch) = ctor.as_handle() else {
            return Err(EcmaError::TypeError(self.format_not_a_constructor(ctor)));
        };
        if ch.kind() == HeapKind::Proxy {
            return crate::builtins::proxy_construct(self, ch, args, new_target.unwrap_or(ctor));
        }
        if ch.kind() == HeapKind::NativeFn {
            if let Some(id) = self.heap.native_fn(ch)
                && let Some(NativeCallable::Bound {
                    target, bound_args, ..
                }) = self.natives.get(id.0 as usize)
            {
                let target = *target;
                let mut combined_args = Vec::with_capacity(bound_args.len() + args.len());
                combined_args.extend_from_slice(bound_args);
                combined_args.extend_from_slice(args);
                let effective_nt = if new_target == Some(ctor) || new_target.is_none() {
                    Some(target)
                } else {
                    new_target
                };
                let root_mark = self.save_roots();
                self.push_root(target);
                if let Some(nt) = effective_nt {
                    self.push_root(nt);
                }
                for &v in &combined_args {
                    self.push_root(v);
                }
                let res = self.exec_new_with_target(target, &combined_args, effective_nt);
                self.restore_roots(root_mark);
                return res;
            }
            let ctor_proto = match self.heap.native_fn(ch) {
                Some(id) => match self.natives.get(id.0 as usize) {
                    Some(
                        NativeCallable::HostCtor { prototype, .. }
                        | NativeCallable::BuiltinCtor { prototype, .. },
                    ) => Some(*prototype),
                    _ => None,
                },
                _ => None,
            };
            let Some(proto) = ctor_proto else {
                return Err(EcmaError::TypeError(self.format_not_a_constructor(ctor)));
            };
            // ES2024 CreateDynamicFunction, RegExp, and TypedArray read/validate
            // arguments before calling GetPrototypeFromConstructor(newTarget, ...).
            let ctor_realm = self.get_function_realm(ctor)?;
            let defer_proto_lookup = new_target.is_some_and(|nt| !nt.is_nullish())
                && self.realm_state(ctor_realm).is_some_and(|realm| {
                    realm.globals.get("Function") == Some(&ctor)
                        || realm.globals.get("RegExp") == Some(&ctor)
                        || realm.typed_array_protos.contains(&Some(proto))
                        || realm.array_buffer_proto == Some(proto)
                        || realm.data_view_proto == Some(proto)
                });
            let mut final_proto = if defer_proto_lookup {
                proto
            } else if let Some(nt) = new_target
                && !nt.is_nullish()
            {
                match self.get_property(nt, "prototype")?.as_handle() {
                    Some(h) if is_object_like_handle(h) => h,
                    _ => self.fallback_proto(proto, ctor_realm, nt)?,
                }
            } else {
                proto
            };
            self.mark_proto_chain_as_prototype(final_proto);
            let instance = self.heap.alloc_object(Some(final_proto))?;
            let inst_val = JsValue::from_handle(instance);
            let root_mark = self.save_roots();
            self.push_root(inst_val);
            for &v in args {
                self.push_root(v);
            }
            let effective_nt = new_target.unwrap_or(ctor);
            let prev_new_target = self.active_new_target.replace(effective_nt);
            let result = self.call_value_with_new_target(ctor, inst_val, args, effective_nt);
            self.active_new_target = prev_new_target;
            self.restore_roots(root_mark);
            let result = result?;
            if defer_proto_lookup
                && let Some(nt) = new_target
                && !nt.is_nullish()
            {
                let root_mark = self.save_roots();
                self.push_root(result);
                let looked_up =
                    self.get_property(nt, "prototype")
                        .and_then(|p| match p.as_handle() {
                            Some(h) if is_object_like_handle(h) => Ok(h),
                            _ => self.fallback_proto(proto, ctor_realm, nt),
                        });
                self.restore_roots(root_mark);
                final_proto = looked_up?;
                self.mark_proto_chain_as_prototype(final_proto);
            }
            if is_constructor_object_override(result) {
                if final_proto != proto
                    && let Some(oh) = result.as_handle()
                {
                    let mut record_instance_proto = false;
                    let bumped = match self.heap.cell_mut(oh) {
                        Some(CellMut::Object(mut o)) if o.proto() == Some(proto) => {
                            o.set_proto(Some(final_proto));
                            true
                        }
                        Some(CellMut::Function(mut f))
                            if f.proto() == Some(proto) || f.proto().is_none() =>
                        {
                            f.set_proto(Some(final_proto));
                            true
                        }
                        Some(
                            CellMut::Array(_)
                            | CellMut::ArrayBuffer(_)
                            | CellMut::SharedArrayBuffer(_)
                            | CellMut::TypedArray(_)
                            | CellMut::DataView(_)
                            | CellMut::Map(_)
                            | CellMut::Set(_)
                            | CellMut::Promise(_)
                            | CellMut::RegExp(_)
                            | CellMut::WeakMap(_)
                            | CellMut::WeakSet(_)
                            | CellMut::WeakRef(_)
                            | CellMut::FinalizationRegistry(_),
                        ) => {
                            record_instance_proto = true;
                            true
                        }
                        _ => false,
                    };
                    if record_instance_proto {
                        self.set_instance_proto(oh, Some(final_proto));
                    }
                    let _ = bumped;
                }
                return Ok(result);
            }
            return Ok(inst_val);
        }
        let (proto_id, is_derived_ctor, is_non_ctor) = match self.heap.func(ch) {
            Some(func) => (
                func.proto_id(),
                func.super_ctor().is_some(),
                func.is_async() || func.is_generator() || self.is_non_ctor_closure(func),
            ),
            _ => {
                return Err(EcmaError::TypeError(self.format_not_a_constructor(ctor)));
            }
        };
        if is_non_ctor
            || self.protos.get(proto_id as usize).is_some_and(|p| {
                p.is_arrow
                    || p.is_async
                    || p.is_generator
                    || (p.call_flags & crate::bytecode::CALL_FLAG_NON_CONSTRUCTOR) != 0
            })
        {
            return Err(EcmaError::TypeError(self.format_not_a_constructor(ctor)));
        }
        let ctor_proto = self.ensure_fn_prototype(ch)?;
        let explicit_nt = new_target.filter(|nt| !nt.is_nullish());
        let own_proto = match explicit_nt {
            Some(nt) => self
                .get_property(nt, "prototype")?
                .as_handle()
                .filter(|&h| is_object_like_handle(h)),
            None => ctor_proto,
        };
        let proto = match (own_proto, self.cur_realm.object_proto) {
            (None, Some(p)) => {
                Some(self.fallback_proto(p, self.current_realm, explicit_nt.unwrap_or(ctor))?)
            }
            (p, _) => p,
        };
        if let Some(p) = proto {
            self.mark_proto_chain_as_prototype(p);
        }
        let nt = new_target.unwrap_or(ctor);
        let overflow_cap = self
            .protos
            .get(proto_id as usize)
            .map_or(0, Self::proto_ctor_overflow_cap);
        let instance = if overflow_cap > 0 {
            self.heap
                .alloc_object_with_overflow_cap(proto, overflow_cap)?
        } else {
            self.heap.alloc_object(proto)?
        };
        let inst_val = JsValue::from_handle(instance);
        let root_mark = self.save_roots();
        self.push_root(inst_val);
        self.push_root(nt);
        let result = self.call_value_with_new_target(ctor, inst_val, args, nt);
        self.restore_roots(root_mark);
        let result = result?;
        if is_constructor_object_override(result) {
            Ok(result)
        } else if is_derived_ctor && !result.is_undefined() {
            Err(EcmaError::TypeError(
                "Derived constructors may only return object or undefined".into(),
            ))
        } else {
            Ok(inst_val)
        }
    }

    /// ECMAScript `Await` steps before the suspension: `PromiseResolve(%Promise%, val)`,
    /// without allocating a promise where the result would settle at once.
    fn await_operand(&mut self, val: JsValue) -> EcmaResult<Awaited> {
        if !Self::is_js_object(val) {
            return Ok(Awaited::Settled(val, true));
        }
        let Some(h) = val.as_handle() else {
            return Ok(Awaited::Settled(val, true));
        };
        if h.kind() == HeapKind::Promise {
            // Reading `constructor` is observable unless the promise is plain.
            let same_ctor = crate::builtins::is_plain_native_promise(self, h) || {
                let ctor = self.get_property(val, "constructor")?;
                self.cur_realm
                    .globals
                    .get("Promise")
                    .is_some_and(|p| p.to_bits() == ctor.to_bits())
            };
            if same_ctor {
                return Ok(match self.heap.promise(h).map(|p| p.state.clone()) {
                    Some(PromiseState::Pending) => Awaited::Pending(h),
                    Some(PromiseState::Fulfilled(v)) => Awaited::Settled(v, true),
                    Some(PromiseState::Rejected(r)) => {
                        self.unhandled_rejections.retain(|(p, _)| *p != h);
                        Awaited::Settled(r, false)
                    }
                    None => Awaited::Settled(val, true),
                });
            }
        } else {
            let then_val = match self.get_property(val, "then") {
                Ok(v) => v,
                Err(err) => {
                    let reason = match self.pending_exception.take() {
                        Some(exc) => exc,
                        None => self.error_to_js_value(&err)?,
                    };
                    return Ok(Awaited::Settled(reason, false));
                }
            };
            if !Self::is_callable_value(then_val) {
                return Ok(Awaited::Settled(val, true));
            }
            let root_mark = self.save_roots();
            self.push_root(then_val);
            let wrapped = self.heap.alloc_promise();
            self.restore_roots(root_mark);
            let wrapped = wrapped?;
            self.microtasks.push_back(Microtask::ResolveThenable {
                promise: wrapped,
                thenable: val,
                then_fn: then_val,
            });
            return Ok(Awaited::Pending(wrapped));
        }
        // A promise with a foreign `constructor` is adopted by a new promise.
        let wrapped = self.heap.alloc_promise()?;
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(wrapped));
        self.fulfill_promise(wrapped, val);
        self.restore_roots(root_mark);
        Ok(Awaited::Pending(wrapped))
    }

    /// Executes `OpCode::Await`. The `async` frame always suspends, and its continuation
    /// runs as a queued job.
    #[inline(never)]
    pub(super) fn exec_await_op(
        &mut self,
        frame_idx: usize,
        dst: u16,
        src: u16,
    ) -> EcmaResult<Option<FrameExit>> {
        let val = self.read_reg(frame_idx, src);
        let root_mark = self.save_roots();
        self.push_root(val);
        let awaited = self.await_operand(val);
        self.restore_roots(root_mark);
        let awaited = awaited?;
        let Some(result_promise) = self.frames.extras(frame_idx).and_then(|f| f.async_promise)
        else {
            // A frame with no outer promise cannot suspend: read a known settlement in place.
            return match awaited {
                Awaited::Settled(v, true) => {
                    self.write_reg(frame_idx, dst, v);
                    Ok(None)
                }
                Awaited::Settled(r, false) => {
                    self.pending_exception = Some(r);
                    Err(EcmaError::Thrown(
                        crate::builtins::format_error_object(self, r)
                            .unwrap_or_else(|| self.format_value(r)),
                    ))
                }
                Awaited::Pending(_) => {
                    self.write_reg(frame_idx, dst, JsValue::undefined());
                    Ok(None)
                }
            };
        };
        let Some(mut frame) = self.frames.get(frame_idx).copied() else {
            return Ok(None);
        };
        frame.extras = crate::vm::frame::NO_EXTRAS;
        // The frame is popped as soon as this returns: move its extras, and copy its
        // registers into a recycled buffer.
        let mut saved_regs = self.reg_pool.pop().unwrap_or_default();
        saved_regs.extend_from_slice(self.frame_regs(frame_idx));
        let mut saved_extras = self.frames.extras_mut(frame_idx).map(std::mem::take);
        if let Some(caller_realm) = saved_extras.as_mut().and_then(|e| e.caller_realm.take())
            && let Some(live_extras) = self.frames.extras_mut(frame_idx)
        {
            live_extras.caller_realm = Some(caller_realm);
        }
        let saved_frame = crate::vm::state::SavedFrame {
            frame,
            extras: saved_extras,
        };
        let cont_id = self.next_async_id;
        self.next_async_id = self.next_async_id.wrapping_add(1);
        let generator = saved_frame.extras.as_ref().and_then(|e| e.generator);
        self.async_continuations.insert(
            cont_id,
            AsyncContinuation {
                frame: saved_frame,
                regs: saved_regs,
                dst,
                result_promise,
                generator,
                realm: self.current_realm,
            },
        );
        match awaited {
            Awaited::Pending(promise) => {
                if let Some(p) = self.heap.promise_mut(promise) {
                    p.reactions.push(PromiseReaction::Await {
                        continuation_id: cont_id,
                    });
                }
            }
            Awaited::Settled(value, is_fulfill) => {
                self.microtasks.push_back(Microtask::ResumeAsync {
                    continuation_id: cont_id,
                    value,
                    is_fulfill,
                });
            }
        }
        Ok(Some(FrameExit::SuspendedAsync(result_promise)))
    }

    /// Registers `job` to run when `Await(val)` settles. `target` is the object the job
    /// continues, `result` the promise the job's outcome settles.
    pub(crate) fn react_awaited(
        &mut self,
        val: JsValue,
        target: Handle,
        job: AsyncGenJob,
        result: Handle,
    ) -> EcmaResult<()> {
        let root_mark = self.save_roots();
        self.push_root(val);
        self.push_root(JsValue::from_handle(target));
        self.push_root(JsValue::from_handle(result));
        let awaited = self.await_operand(val);
        self.restore_roots(root_mark);
        match awaited? {
            Awaited::Pending(promise) => self.promise_react(
                promise,
                PromiseReaction::AsyncGen {
                    result: Some(result),
                    generator: target,
                    job,
                },
            ),
            Awaited::Settled(value, is_fulfill) => {
                self.microtasks.push_back(Microtask::AsyncGen {
                    result: Some(result),
                    generator: target,
                    job,
                    value,
                    is_fulfill,
                });
            }
        }
        Ok(())
    }

    /// `Await(val)` inside an async generator request. Returns the promise of the next step.
    pub(crate) fn async_gen_await(
        &mut self,
        val: JsValue,
        gen_h: Handle,
        job: AsyncGenJob,
    ) -> EcmaResult<JsValue> {
        let root_mark = self.save_roots();
        self.push_root(val);
        self.push_root(JsValue::from_handle(gen_h));
        let res = self.heap.alloc_promise().and_then(|result| {
            self.push_root(JsValue::from_handle(result));
            self.react_awaited(val, gen_h, job, result)?;
            Ok(JsValue::from_handle(result))
        });
        self.restore_roots(root_mark);
        res
    }

    pub(crate) fn complete_generator(&mut self, gen_h: Handle) {
        self.heap.update_generator(gen_h, |g| {
            g.state = GeneratorState::Completed;
            g.regs.clear();
            g.context = None;
            g.try_stack.clear();
            g.with_stack.clear();
            g.pending_throws.clear();
        });
    }

    /// Pushes the frame of a suspended generator and moves its saved state onto it.
    ///
    /// Copies only the saved live register prefix directly into `reg_stack` (filling only
    /// the remaining tail with `undefined`) and skips allocating `FrameExtras` when there
    /// are no `try`/`finally` handlers and no outer `async` promise.
    fn push_generator_frame(
        &mut self,
        gen_h: Handle,
        mut frame: Frame,
        async_promise: Option<Handle>,
    ) -> EcmaResult<usize> {
        let base = self.reg_top;
        let Some(new_top) = base.checked_add(frame.reg_count) else {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        };
        if new_top > crate::vm::state::MAX_REG_STACK || !self.grow_reg_stack(new_top) {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        }
        self.reg_top = new_top;
        frame.reg_base = base;
        let frame_idx = match self.push_raw_frame(frame) {
            Ok(idx) => idx,
            Err(err) => {
                self.reg_top = base;
                return Err(err);
            }
        };
        let reg_stack = &mut self.reg_stack;
        let frames = &mut self.frames;
        let needs_async_extras = async_promise.is_some();
        let filled = self.heap.generator_mut(gen_h).map(|g| {
            let live_len = g.regs.len().min(frame.reg_count);
            if let Some(src) = g.regs.get(..live_len)
                && let Some(dst) = reg_stack.get_mut(base..base.saturating_add(live_len))
            {
                dst.copy_from_slice(src);
            }
            if live_len < frame.reg_count
                && let Some(tail) = reg_stack.get_mut(base.saturating_add(live_len)..new_top)
            {
                tail.fill(JsValue::undefined());
            }
            let has_extras = needs_async_extras
                || !g.try_stack.is_empty()
                || !g.with_stack.is_empty()
                || !g.pending_throws.is_empty();
            if has_extras && let Some(e) = frames.extras_or_alloc(frame_idx) {
                e.try_stack
                    .extend(g.try_stack.drain(..).map(TryHandler::from_saved));
                std::mem::swap(&mut e.with_stack, &mut g.with_stack);
                std::mem::swap(&mut e.pending_throws, &mut g.pending_throws);
                e.async_promise = async_promise;
                e.generator = Some(gen_h);
            }
        });
        if filled.is_none()
            && let Some(slice) = self.reg_stack.get_mut(base..new_top)
        {
            slice.fill(JsValue::undefined());
        }
        Ok(frame_idx)
    }

    /// Moves the state of the yielding frame `frame_idx` back into its generator,
    /// reusing the existing `g.regs` buffer and storing only up to the highest non-`undefined`
    /// live register.
    pub(super) fn suspend_generator_frame(
        &mut self,
        gen_h: Handle,
        frame_idx: usize,
        yield_dst: u16,
    ) {
        let Some(frame) = self.frames.get(frame_idx).copied() else {
            return;
        };
        let start = frame.reg_base;
        let end = start.saturating_add(frame.reg_count);
        let reg_stack = &self.reg_stack;
        let frames = &mut self.frames;
        self.heap.update_generator(gen_h, |g| {
            g.regs.clear();
            if let Some(window) = reg_stack.get(start..end) {
                let live_len = window
                    .iter()
                    .rposition(|v| !v.is_undefined())
                    .map_or(0, |i| i + 1);
                if let Some(live) = window.get(..live_len) {
                    g.regs.extend_from_slice(live);
                }
            }
            g.try_stack.clear();
            g.with_stack.clear();
            g.pending_throws.clear();
            if let Some(e) = frames.extras_mut(frame_idx) {
                g.try_stack
                    .extend(e.try_stack.drain(..).map(TryHandler::into_saved));
                std::mem::swap(&mut g.with_stack, &mut e.with_stack);
                std::mem::swap(&mut g.pending_throws, &mut e.pending_throws);
            }
            g.ip = frame.ip;
            g.context = frame.context();
            g.yield_dst = yield_dst;
            g.state = GeneratorState::SuspendedYield;
        });
    }

    /// Runs a resumed generator or async frame via the Baseline JIT when compiled and eligible,
    /// falling back to the bytecode interpreter on bailout or exception.
    fn run_generator_frame(&mut self, frame_idx: usize, proto_id: u32) -> EcmaResult<FrameExit> {
        #[cfg(feature = "jit")]
        {
            if self.baseline_threshold > 0 && self.baseline_threshold < u32::MAX {
                let (can_count, hit_no_room, eviction_count) = self
                    .jit_table
                    .get(proto_id as usize)
                    .and_then(Option::as_ref)
                    .map_or((true, false, 0), |e| {
                        let no_room = e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch);
                        let can = e.compiled.is_none()
                            && !e.disabled
                            && !e.baseline_unsupported
                            && !self.is_eviction_blocked(e.evicted_in_cleanup_epoch)
                            && !no_room;
                        (can, no_room, e.eviction_count)
                    });
                if hit_no_room {
                    self.poll_code_reclaim_timer();
                } else if can_count
                    && self
                        .protos
                        .get(proto_id as usize)
                        .is_some_and(|p| (p.call_flags & crate::bytecode::CALL_FLAG_HAS_LOOP) != 0)
                {
                    let code_len = self
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.code.len());
                    let eff_threshold = self.effective_baseline_threshold(code_len, eviction_count);
                    let crossed = self.protos.get_mut(proto_id as usize).is_some_and(|p| {
                        p.hotness = p.hotness.saturating_add(1);
                        p.hotness >= eff_threshold
                    });
                    if crossed {
                        self.maybe_compile_baseline_jit(proto_id);
                    }
                }
            }
            let has_baseline = self
                .jit_table
                .get(proto_id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|entry| {
                    !entry.disabled
                        && entry.tier == JitCodeTier::Baseline
                        && entry.compiled.is_some()
                });
            if has_baseline
                && let Some(frame) = self.frames.get(frame_idx).copied()
                && self.ensure_jit_ctx_initialized().is_some()
            {
                let context_bits = frame
                    .context()
                    .map_or(0, |h| JsValue::from_handle(h).to_bits());
                self.ensure_jit_reg_headroom();
                self.heap.enable_fast_meta();
                let mut has_saved = false;
                let prev_reentry = self.set_jit_reentry_caller("generator");
                let ctx_ptr = self.begin_jit_entry(
                    &mut has_saved,
                    frame_idx,
                    proto_id,
                    frame.reg_base,
                    frame.reg_count,
                    frame.this_val.to_bits(),
                    context_bits,
                    frame.ip as u32,
                    u64::MAX,
                );
                self.restore_jit_reentry_caller(prev_reentry);
                let compiled_ptr = self
                    .jit_table
                    .get(proto_id as usize)
                    .and_then(Option::as_ref)
                    .filter(|entry| !entry.disabled)
                    .and_then(|entry| entry.compiled.as_ref())
                    .map(std::sync::Arc::as_ptr);
                if let Some(compiled_ptr) = compiled_ptr {
                    let prev_frame_jit = self
                        .frames
                        .get(frame_idx)
                        .is_some_and(|f| (f.flags & crate::vm::FRAME_JIT) != 0);
                    if let Some(f) = self.frames.get_mut(frame_idx) {
                        f.flags |= crate::vm::FRAME_JIT;
                    }
                    let stack_anchor = 0u64;
                    let entry_sp = (&raw const stack_anchor) as usize;
                    let prev_stack_top = self.jit_stack_top;
                    if prev_stack_top == 0 {
                        self.jit_stack_top = entry_sp;
                    }
                    let pushed_jit_seg =
                        self.jit_stack_segments.last().is_none_or(|&(_, p)| p != 0);
                    if pushed_jit_seg {
                        self.jit_stack_segments.push((entry_sp, 0));
                    }
                    let (outcome, effective_pc, _check_pc, _inlined_protos) =
                        crate::jit::runtime::exec_compiled_raw(compiled_ptr, ctx_ptr);
                    if pushed_jit_seg {
                        self.jit_stack_segments.pop();
                    }
                    self.jit_stack_top = prev_stack_top;
                    if !prev_frame_jit && let Some(f) = self.frames.get_mut(frame_idx) {
                        f.flags &= !crate::vm::FRAME_JIT;
                    }
                    let (
                        _ctx_fuel,
                        _ctx_ic_hits,
                        _ctx_deopt_site_id,
                        _ctx_baseline_osr_budget,
                        mut ctx_pending_error,
                    ) = self.end_jit_entry(has_saved);
                    return match outcome {
                        crate::jit::JitOutcome::Value(bits) => {
                            Ok(FrameExit::Return(JsValue::from_bits(bits)))
                        }
                        crate::jit::JitOutcome::FuelExhausted { .. } => {
                            if self.is_stop_requested() {
                                Err(EcmaError::Timeout)
                            } else {
                                Err(EcmaError::FuelExhausted)
                            }
                        }
                        crate::jit::JitOutcome::Error { .. } => {
                            let err = ctx_pending_error.take().unwrap_or_else(|| {
                                EcmaError::TypeError("JIT runtime error".into())
                            });
                            if let Some(f) = self.frames.get_mut(frame_idx) {
                                f.ip = effective_pc as usize;
                            }
                            if let crate::vm::state::PendingErrorFrames::Captured(Some(
                                ref mut frames,
                            )) = self.pending_error_frames
                            {
                                frames.patch_frame_pc(
                                    frame_idx as u32,
                                    effective_pc.saturating_sub(1),
                                );
                            }
                            self.record_error_frames_if_needed(&err);
                            if self.handle_exception(frame_idx, &err)? {
                                self.run_frame_loop(frame_idx)
                            } else {
                                Err(err)
                            }
                        }
                        crate::jit::JitOutcome::Bailout { .. } => {
                            if let Some(f) = self.frames.get_mut(frame_idx) {
                                f.ip = effective_pc as usize;
                            }
                            let is_suspend = self
                                .protos
                                .get(proto_id as usize)
                                .and_then(|p| p.code.get(effective_pc as usize))
                                .is_some_and(|op| {
                                    matches!(
                                        op,
                                        crate::bytecode::OpCode::Yield { .. }
                                            | crate::bytecode::OpCode::Await { .. }
                                    )
                                });
                            if !is_suspend {
                                self.stats.jit_slow_gen_resume += 1;
                            }
                            self.run_frame_loop(frame_idx)
                        }
                    };
                }
                let _ = self.end_jit_entry(has_saved);
            }
        }
        let _ = proto_id;
        self.stats.jit_slow_gen_resume += 1;
        self.run_frame_loop(frame_idx)
    }

    /// Resumes a suspended `async` function frame after its awaited promise settles.
    #[inline(never)]
    pub(super) fn resume_async_continuation(
        &mut self,
        continuation_id: u64,
        value: JsValue,
        is_fulfill: bool,
    ) -> EcmaResult<()> {
        let Some(cont) = self.async_continuations.remove(&continuation_id) else {
            return Ok(());
        };
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(cont.result_promise));
        self.push_root(value);
        if let Some(gh) = cont.generator {
            self.push_root(JsValue::from_handle(gh));
        }
        let prev_realm = if cont.realm != self.current_realm {
            Some(self.switch_realm(cont.realm))
        } else {
            None
        };
        let body_res = (|| -> EcmaResult<()> {
            let gen_handle = cont.generator;
            let mut regs = cont.regs;
            let frame_idx = self.push_saved_frame_with_regs(cont.frame, &regs)?;
            if self.reg_pool.len() < REG_POOL_LIMIT {
                regs.clear();
                self.reg_pool.push(regs);
            }
            if is_fulfill {
                if self.is_async_yield_star_await(frame_idx) && !Self::is_js_object(value) {
                    let err = EcmaError::TypeError("Iterator result is not an object".into());
                    let err_val = self.error_to_js_value(&err)?;
                    self.pending_exception = Some(err_val);
                    let handled = match self.handle_exception(frame_idx, &err) {
                        Ok(h) => h,
                        Err(e) => {
                            self.pop_frame();
                            return Err(e);
                        }
                    };
                    if !handled {
                        self.pop_frame();
                        if let Some(gh) = gen_handle {
                            self.complete_generator(gh);
                        }
                        self.reject_promise(cont.result_promise, err_val);
                        return Ok(());
                    }
                } else {
                    self.write_reg(frame_idx, cont.dst, value);
                }
            } else {
                crate::builtins::append_awaited_frame(self, value, frame_idx);
                self.pending_exception = Some(value);
                let err = EcmaError::Thrown(
                    crate::builtins::format_error_object(self, value)
                        .unwrap_or_else(|| self.format_value(value)),
                );
                let handled = match self.handle_exception(frame_idx, &err) {
                    Ok(h) => h,
                    Err(e) => {
                        self.pop_frame();
                        return Err(e);
                    }
                };
                if !handled {
                    self.pop_frame();
                    if let Some(gh) = gen_handle {
                        self.complete_generator(gh);
                    }
                    self.reject_promise(cont.result_promise, value);
                    return Ok(());
                }
            }

            let proto_id = self.frames.get(frame_idx).map_or(0, |f| f.proto_id);
            let res = if is_fulfill {
                self.run_generator_frame(frame_idx, proto_id)
            } else {
                self.run_frame_loop(frame_idx)
            };
            if let (Ok(FrameExit::SuspendedYield { dst, .. }), Some(gh)) = (&res, gen_handle) {
                self.suspend_generator_frame(gh, frame_idx, *dst);
            }
            let _ = self.pop_frame();
            match res {
                Ok(FrameExit::Return(val)) => {
                    if let Some(gh) = gen_handle {
                        self.complete_generator(gh);
                        let step = crate::builtins::make_iter_result(self, val, true)?;
                        self.fulfill_promise_plain(cont.result_promise, step);
                    } else {
                        self.fulfill_promise(cont.result_promise, val);
                    }
                }
                Ok(FrameExit::SuspendedAsync(_)) => {
                    if let Some(gh) = gen_handle
                        && let Some(g) = self.heap.generator_mut(gh)
                    {
                        g.state = GeneratorState::SuspendedYield;
                    }
                }
                Ok(FrameExit::SuspendedYield { value: yval, .. }) => {
                    if gen_handle.is_some() {
                        let step = crate::builtins::make_iter_result(self, yval, false)?;
                        self.fulfill_promise_plain(cont.result_promise, step);
                    } else {
                        self.fulfill_promise(cont.result_promise, yval);
                    }
                }
                Err(err) => {
                    if let Some(gh) = gen_handle {
                        self.complete_generator(gh);
                    }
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
                    // `.return()` that awaited inside `finally` completes the generator.
                    if gen_handle.is_some()
                        && matches!(&err, EcmaError::Thrown(s) if s == Self::GEN_RETURN_SENTINEL)
                    {
                        let step = crate::builtins::make_iter_result(self, reason, true)?;
                        self.fulfill_promise_plain(cont.result_promise, step);
                    } else {
                        self.reject_promise(cont.result_promise, reason);
                    }
                }
            }
            Ok(())
        })();
        if let Some(prev) = prev_realm {
            self.switch_realm(prev);
        }
        self.restore_roots(root_mark);
        body_res
    }

    /// Returns `true` if `val` is an ECMAScript Object (any non-primitive heap object).
    #[inline]
    pub(crate) fn is_js_object(val: JsValue) -> bool {
        val.as_handle().is_some_and(|h| {
            !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        })
    }

    fn is_async_yield_star_await(&self, frame_idx: usize) -> bool {
        let frame = &self.frames[frame_idx];
        frame.ip >= 2
            && self
                .protos
                .get(frame.proto_id as usize)
                .and_then(|p| Self::match_yield_star_at_loop_start(&p.code, frame.ip - 2))
                .is_some_and(|s| s.is_async)
    }

    fn is_yield_star_get_iterator(&self, frame_idx: usize) -> bool {
        let frame = &self.frames[frame_idx];
        let Some(p) = self.protos.get(frame.proto_id as usize) else {
            return false;
        };
        let ip = frame.ip;
        matches!(
            p.code.get(ip),
            Some(crate::bytecode::OpCode::LoadUndef { .. })
        ) && Self::match_yield_star_at_loop_start(&p.code, ip + 1).is_some()
    }

    fn wrap_yield_star_iter(&mut self, iter: JsValue) -> EcmaResult<JsValue> {
        if !Self::is_js_object(iter) {
            return Err(EcmaError::TypeError("Iterator is not an object".into()));
        }
        let root_mark = self.save_roots();
        self.push_root(iter);
        let res = (|| -> EcmaResult<JsValue> {
            let next_fn = self.get_prop_ic(iter, "next", u32::MAX, 0)?;
            self.push_root(next_fn);
            let wrapper = self.heap.alloc_object(None)?;
            let _ =
                self.heap
                    .set_property(wrapper, "__ecmar_iter_inner", iter, &mut self.shapes)?;
            let _ =
                self.heap
                    .set_property(wrapper, "__ecmar_iter_next", next_fn, &mut self.shapes)?;
            Ok(JsValue::from_handle(wrapper))
        })();
        self.restore_roots(root_mark);
        res
    }

    /// Detects a `yield*` loop emitted by the compiler starting at `ls`.
    pub(crate) fn match_yield_star_at_loop_start(
        code: &[crate::bytecode::OpCode],
        ls: usize,
    ) -> Option<YieldStarSite> {
        use crate::bytecode::OpCode;
        let OpCode::IteratorNext {
            dst: step_reg,
            iter: iter_reg,
            val: sent_reg,
        } = *code.get(ls)?
        else {
            return None;
        };
        let (is_async, off) = match code.get(ls + 1) {
            Some(OpCode::Await { dst, src }) if *dst == step_reg && *src == step_reg => (true, 1),
            _ => (false, 0),
        };
        let Some(OpCode::GetPropIc {
            dst: done_reg,
            obj: d_obj,
            ..
        }) = code.get(ls + off + 1)
        else {
            return None;
        };
        if *d_obj != step_reg {
            return None;
        }
        let Some(OpCode::JumpIfTrue {
            cond: j_cond,
            target: done_pc,
        }) = code.get(ls + off + 2)
        else {
            return None;
        };
        if *j_cond != *done_reg {
            return None;
        }
        let Some(OpCode::GetPropIc {
            dst: yield_val_reg,
            obj: v_obj,
            ..
        }) = code.get(ls + off + 3)
        else {
            return None;
        };
        if *v_obj != step_reg {
            return None;
        }
        let Some(OpCode::Yield {
            dst: y_dst,
            src: y_src,
        }) = code.get(ls + off + 4)
        else {
            return None;
        };
        if *y_dst != sent_reg || *y_src != *yield_val_reg {
            return None;
        }
        let Some(OpCode::LoopBack { target }) = code.get(ls + off + 5) else {
            return None;
        };
        if *target as usize != ls {
            return None;
        }
        Some(YieldStarSite {
            iter_reg,
            step_reg,
            yield_val_reg: *yield_val_reg,
            yield_pc: (ls + off + 4) as u32,
            done_pc: *done_pc,
            is_async,
        })
    }

    /// If `gen_h` is suspended at a `yield*` delegation point, returns its bytecode site
    /// and the delegated iterator object.
    pub(crate) fn detect_yield_star_suspended(
        &self,
        gen_h: Handle,
    ) -> Option<(YieldStarSite, JsValue)> {
        let g = match self.heap.generator(gen_h) {
            Some(g) => g,
            _ => return None,
        };
        if g.state != GeneratorState::SuspendedYield {
            return None;
        }
        let code = &self.protos.get(g.proto_id as usize)?.code;
        let Some(crate::bytecode::OpCode::LoopBack { target }) = code.get(g.ip) else {
            return None;
        };
        let site = Self::match_yield_star_at_loop_start(code, *target as usize)?;
        if (site.yield_pc as usize) + 1 != g.ip {
            return None;
        }
        let raw_iter = g
            .regs
            .get(site.iter_reg as usize)
            .copied()
            .unwrap_or_else(JsValue::undefined);
        let iter_val = raw_iter
            .as_handle()
            .and_then(|ih| {
                self.heap
                    .get_own_property(ih, "__ecmar_iter_inner", &self.shapes)
            })
            .unwrap_or(raw_iter);
        Some((site, iter_val))
    }

    /// Returns `true` when `gen_h` is a synchronous generator with no own properties and
    /// `Generator.prototype.next` is still a non-accessor builtin data property.
    pub(crate) fn is_sync_generator_intrinsic_next(&self, gen_h: Handle) -> bool {
        self.sync_generator_intrinsic_next_handle(gen_h).is_some()
    }

    /// Returns the intrinsic `Generator.prototype.next` handle when `gen_h` is a synchronous
    /// generator with no own properties and `Generator.prototype.next` is still a non-accessor
    /// builtin data property.
    pub(crate) fn sync_generator_intrinsic_next_handle(&self, gen_h: Handle) -> Option<Handle> {
        if self.array_props_len > 0 && self.array_props.contains_key(&gen_h) {
            return None;
        }
        let is_sync = self.heap.generator(gen_h).is_some_and(|g| !g.is_async);
        if !is_sync {
            return None;
        }
        let gen_proto = self.cur_realm.generator_proto?;
        let o = self.heap.obj(gen_proto)?;
        if o.is_dict() {
            return None;
        }
        let slot = self.shapes.lookup_key(o.shape(), self.wk.next)?;
        if self.shapes.slot_attrs(o.shape(), slot).is_accessor() {
            return None;
        }
        let next_val = self.heap.get_object_slot(gen_proto, slot)?;
        let nh = next_val.as_handle()?;
        let is_intrinsic = matches!(
            self.heap.native_fn(nh),
            Some(id)
                if matches!(
                    self.natives.get(id.0 as usize),
                    Some(crate::vm::NativeCallable::Builtin(f, _))
                        if std::ptr::fn_addr_eq(
                            *f,
                            crate::builtins::gen_next as crate::vm::BuiltinFn,
                        )
                )
        );
        is_intrinsic.then_some(nh)
    }

    fn resume_generator_step(
        &mut self,
        gen_h: Handle,
        input: JsValue,
        throw_val: Option<JsValue>,
    ) -> EcmaResult<GeneratorStep> {
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(gen_h));
        self.push_root(input);
        if let Some(err_v) = throw_val {
            self.push_root(err_v);
        }
        let mut prev_realm: Option<RealmId> = None;
        let body_res = (|| -> EcmaResult<GeneratorStep> {
            let (
                proto_id,
                ip,
                saved_reg_len,
                context,
                this_val,
                yield_dst,
                is_async,
                was_start,
                gen_realm,
            ) = match self.heap.generator_mut(gen_h) {
                Some(g) => match g.state {
                    GeneratorState::Completed => {
                        let is_async = g.is_async;
                        if let Some(err_v) = throw_val {
                            if is_async {
                                let p = self.heap.alloc_promise()?;
                                self.reject_promise(p, err_v);
                                return Ok(GeneratorStep::AsyncPromise(p));
                            }
                            self.pending_exception = Some(err_v);
                            return Err(EcmaError::Thrown(self.format_value(err_v)));
                        }
                        if is_async {
                            let res = crate::builtins::make_iter_result(
                                self,
                                JsValue::undefined(),
                                true,
                            )?;
                            let p = self.heap.alloc_promise()?;
                            self.fulfill_promise_plain(p, res);
                            return Ok(GeneratorStep::AsyncPromise(p));
                        }
                        return Ok(GeneratorStep::Value(JsValue::undefined(), true));
                    }
                    GeneratorState::Executing => {
                        return Err(EcmaError::TypeError(
                            "Generator is already executing".into(),
                        ));
                    }
                    st => {
                        let was_start = st == GeneratorState::SuspendedStart;
                        g.state = GeneratorState::Executing;
                        (
                            g.proto_id,
                            g.ip,
                            g.regs.len(),
                            g.context,
                            g.this_val,
                            g.yield_dst,
                            g.is_async,
                            was_start,
                            g.realm,
                        )
                    }
                },
                _ => return Err(EcmaError::TypeError("Expected Generator receiver".into())),
            };
            if gen_realm != self.current_realm {
                prev_realm = Some(self.switch_realm(gen_realm));
            }

            let reg_count = self
                .protos
                .get(proto_id as usize)
                .map_or(saved_reg_len, |p| usize::from(p.reg_count))
                .max(saved_reg_len);
            let mut frame = Frame::new(proto_id, 0, reg_count, this_val);
            frame.ip = ip;
            frame.set_context(context);
            frame.callee = self
                .heap
                .generator_mut(gen_h)
                .map_or_else(JsValue::undefined, |g| g.callee);
            frame.flags = FRAME_GENERATOR;
            let async_promise = if is_async {
                frame.flags |= FRAME_ASYNC;
                let p = match self.heap.alloc_promise() {
                    Ok(p) => p,
                    Err(e) => {
                        self.complete_generator(gen_h);
                        return Err(e);
                    }
                };
                Some(p)
            } else {
                None
            };
            let frame_idx = match self.push_generator_frame(gen_h, frame, async_promise) {
                Ok(idx) => idx,
                Err(e) => {
                    self.complete_generator(gen_h);
                    return Err(e);
                }
            };
            if let Some(err_v) = throw_val {
                self.pending_exception = Some(err_v);
                let err = EcmaError::Thrown(
                    crate::builtins::format_error_object(self, err_v)
                        .unwrap_or_else(|| self.format_value(err_v)),
                );
                let handled = match self.handle_exception(frame_idx, &err) {
                    Ok(h) => h,
                    Err(e) => {
                        self.pop_frame();
                        self.complete_generator(gen_h);
                        return Err(e);
                    }
                };
                if !handled {
                    self.pop_frame();
                    self.complete_generator(gen_h);
                    if let Some(p) = async_promise {
                        self.reject_promise(p, err_v);
                        return Ok(GeneratorStep::AsyncPromise(p));
                    }
                    return Err(err);
                }
            } else if !was_start {
                self.write_reg(frame_idx, yield_dst, input);
            }

            let res = if throw_val.is_none() {
                self.run_generator_frame(frame_idx, proto_id)
            } else {
                self.run_frame_loop(frame_idx)
            };
            if let Ok(FrameExit::SuspendedYield { dst, .. }) = res {
                self.suspend_generator_frame(gen_h, frame_idx, dst);
            }
            let _ = self.pop_frame();
            match res {
                Ok(FrameExit::SuspendedYield { value, .. }) => {
                    if async_promise.is_none()
                        && self
                            .detect_yield_star_suspended(gen_h)
                            .is_some_and(|(site, _)| !site.is_async)
                    {
                        return Ok(GeneratorStep::YieldStarStep(value));
                    }
                    if let Some(p) = async_promise {
                        let step = crate::builtins::make_iter_result(self, value, false)?;
                        self.fulfill_promise_plain(p, step);
                        Ok(GeneratorStep::AsyncPromise(p))
                    } else {
                        Ok(GeneratorStep::Value(value, false))
                    }
                }
                Ok(FrameExit::Return(val)) => {
                    self.complete_generator(gen_h);
                    if let Some(p) = async_promise {
                        let step = crate::builtins::make_iter_result(self, val, true)?;
                        self.fulfill_promise_plain(p, step);
                        Ok(GeneratorStep::AsyncPromise(p))
                    } else {
                        Ok(GeneratorStep::Value(val, true))
                    }
                }
                Ok(FrameExit::SuspendedAsync(p)) => {
                    if let Some(g) = self.heap.generator_mut(gen_h) {
                        g.state = GeneratorState::SuspendedYield;
                    }
                    Ok(GeneratorStep::AsyncPromise(p))
                }
                Err(err) => {
                    self.complete_generator(gen_h);
                    if matches!(&err, EcmaError::Thrown(s) if s == Self::GEN_RETURN_SENTINEL) {
                        let val = self
                            .pending_exception
                            .take()
                            .unwrap_or_else(JsValue::undefined);
                        if let Some(p) = async_promise {
                            let step = crate::builtins::make_iter_result(self, val, true)?;
                            self.fulfill_promise_plain(p, step);
                            return Ok(GeneratorStep::AsyncPromise(p));
                        }
                        return Ok(GeneratorStep::Value(val, true));
                    }
                    if matches!(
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
                        Ok(GeneratorStep::AsyncPromise(p))
                    } else {
                        Err(err)
                    }
                }
            }
        })();
        if let Some(prev) = prev_realm {
            if let Err(err) = &body_res {
                self.materialize_pending_error_in_current_realm(err);
            }
            self.switch_realm(prev);
        }
        self.restore_roots(root_mark);
        body_res
    }

    /// Resumes a synchronous generator and returns `(value, done)` directly without allocating
    /// an intermediate `{ value, done }` iterator result object when not inside `yield*`.
    #[inline(never)]
    pub(crate) fn resume_generator_raw(
        &mut self,
        gen_h: Handle,
        sent: JsValue,
        throw_val: Option<JsValue>,
    ) -> EcmaResult<(JsValue, bool)> {
        let gen_val = JsValue::from_handle(gen_h);
        let pushed_nf = if throw_val.is_none()
            && !self
                .native_frames
                .last()
                .is_some_and(|nf| nf.frame_depth == self.frames.len() && nf.this_val == gen_val)
            && let Some(next_handle) = self.sync_generator_intrinsic_next_handle(gen_h)
        {
            self.native_frames.push(crate::vm::NativeFrameEntry {
                frame_depth: self.frames.len(),
                callee_handle: next_handle,
                this_val: gen_val,
                is_ctor: false,
            });
            true
        } else {
            false
        };
        let step_res = self.resume_generator_step(gen_h, sent, throw_val);
        if pushed_nf {
            if let Err(err) = &step_res {
                self.record_error_frames_if_needed(err);
            }
            self.native_frames.pop();
        }
        match step_res? {
            GeneratorStep::Value(value, done) => Ok((value, done)),
            GeneratorStep::YieldStarStep(step) => {
                let root_mark = self.save_roots();
                self.push_root(step);
                let res = (|| -> EcmaResult<(JsValue, bool)> {
                    let done_val = self.get_property(step, "done")?;
                    let done = self.is_truthy(done_val) && !self.is_html_dda_value(done_val);
                    let value = if done {
                        JsValue::undefined()
                    } else {
                        self.get_property(step, "value")?
                    };
                    Ok((value, done))
                })();
                self.restore_roots(root_mark);
                res
            }
            GeneratorStep::AsyncPromise(_) => Err(EcmaError::TypeError(
                "Expected synchronous Generator receiver".into(),
            )),
        }
    }

    /// Resumes a sync or async generator via `.next(val)` or `.throw(err)`.
    #[inline(never)]
    pub(crate) fn resume_generator(
        &mut self,
        gen_h: Handle,
        input: JsValue,
        throw_val: Option<JsValue>,
    ) -> EcmaResult<JsValue> {
        match self.resume_generator_step(gen_h, input, throw_val)? {
            GeneratorStep::Value(value, done) => {
                crate::builtins::make_iter_result(self, value, done)
            }
            GeneratorStep::YieldStarStep(step) => Ok(step),
            GeneratorStep::AsyncPromise(p) => Ok(JsValue::from_handle(p)),
        }
    }

    /// `CreateAsyncFromSyncIterator`: captures `sync.next` unless the engine steps `sync`
    /// itself.
    pub(crate) fn make_async_from_sync(&mut self, sync: JsValue) -> EcmaResult<JsValue> {
        let Some(h) = sync.as_handle().filter(|_| Self::is_js_object(sync)) else {
            return Err(EcmaError::TypeError("Iterator is not an object".into()));
        };
        // Unwrap `IteratorSource::Record` so `AsyncFromSync` holds the real sync iterator
        // (for `.return`/`.throw` lookup with the right `this`) and its already-fetched `next`.
        let (sync, precached_next) = if h.kind() == HeapKind::Iterator
            && let Some((iter, next)) = self.heap.iterator(h).and_then(|it| match it.source {
                crate::heap::IteratorSource::Record { iter, next } => Some((iter, next)),
                _ => None,
            }) {
            (iter, Some(next))
        } else {
            (sync, None)
        };
        let Some(h) = sync.as_handle().filter(|_| Self::is_js_object(sync)) else {
            return Err(EcmaError::TypeError("Iterator is not an object".into()));
        };
        let root_mark = self.save_roots();
        self.push_root(sync);
        if let Some(n) = precached_next {
            self.push_root(n);
        }
        let engine_stepped = (h.kind() == HeapKind::Iterator
            && crate::builtins::is_builtin_source_iterator(self, h)
            && !self.array_props.contains_key(&h))
            || (h.kind() == HeapKind::Generator && self.is_sync_generator_intrinsic_next(h));
        let next = if let Some(n) = precached_next {
            Ok(n)
        } else if engine_stepped {
            Ok(JsValue::undefined())
        } else {
            match self.own_data_fast(h, self.wk.next) {
                Some(f) => Ok(f),
                None => self.get_prop_ic(sync, "next", u32::MAX, 0),
            }
        };
        let wrapper = next.and_then(|next| {
            self.push_root(next);
            let source = crate::heap::IteratorSource::AsyncFromSync { sync, next };
            self.heap
                .alloc(HeapObject::Iterator(crate::heap::JsIterator { source }))
        });
        self.restore_roots(root_mark);
        Ok(JsValue::from_handle(wrapper?))
    }

    /// `next` of an async-from-sync iterator. Returns the promise of the iterator result.
    pub(crate) fn async_from_sync_next(
        &mut self,
        sync: JsValue,
        next: JsValue,
        input: JsValue,
    ) -> EcmaResult<JsValue> {
        self.async_from_sync_next_opt(sync, next, Some(input))
    }

    fn async_from_sync_next_opt(
        &mut self,
        sync: JsValue,
        next: JsValue,
        input: Option<JsValue>,
    ) -> EcmaResult<JsValue> {
        let root_mark = self.save_roots();
        self.push_root(sync);
        self.push_root(next);
        if let Some(v) = input {
            self.push_root(v);
        }
        let res = (|| -> EcmaResult<JsValue> {
            let capability = self.heap.alloc_promise()?;
            self.push_root(JsValue::from_handle(capability));
            let step = if next.is_undefined() {
                self.iterator_step(sync, input, true)
            } else if Self::is_callable_value(next) {
                match input {
                    Some(v) => self.call_value(next, sync, &[v]),
                    None => self.call_value(next, sync, &[]),
                }
                .map(IterStep::Object)
            } else {
                Err(EcmaError::TypeError(
                    "Iterator next is not a function".into(),
                ))
            };
            let parts = step.and_then(|step| self.sync_step_parts(step));
            self.async_from_sync_continue(capability, sync, parts, true)?;
            Ok(JsValue::from_handle(capability))
        })();
        self.restore_roots(root_mark);
        res
    }

    /// `IteratorComplete` and `IteratorValue` of a sync step.
    pub(crate) fn sync_step_parts(&mut self, step: IterStep) -> EcmaResult<(JsValue, bool)> {
        let result = match step {
            IterStep::Pair(value, done) => return Ok((value, done)),
            IterStep::Object(result) => result,
        };
        if !Self::is_js_object(result) {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        let root_mark = self.save_roots();
        self.push_root(result);
        let parts = (|| -> EcmaResult<(JsValue, bool)> {
            let done_val = self.get_property(result, "done")?;
            let done = self.is_truthy(done_val) && !self.is_html_dda_value(done_val);
            let value = self.get_property(result, "value")?;
            Ok((value, done))
        })();
        self.restore_roots(root_mark);
        parts
    }

    /// `AsyncFromSyncIteratorContinuation`: awaits the value of a sync step and resolves
    /// `capability` with the iterator result. With `close`, a rejected value of an
    /// unfinished iterator closes the sync iterator.
    pub(crate) fn async_from_sync_continue(
        &mut self,
        capability: Handle,
        sync: JsValue,
        parts: EcmaResult<(JsValue, bool)>,
        close: bool,
    ) -> EcmaResult<()> {
        let outcome = match parts {
            Ok((value, done)) => {
                let Some(sync_h) = sync.as_handle() else {
                    return Err(EcmaError::TypeError("Iterator is not an object".into()));
                };
                let job = AsyncGenJob::FromSync { done, close };
                let res = self.react_awaited(value, sync_h, job, capability);
                if res.is_err() && !done && close {
                    self.close_sync_iterator(sync);
                }
                res
            }
            Err(err) => Err(err),
        };
        if let Err(err) = outcome {
            let reason = match self.pending_exception.take() {
                Some(exc) => exc,
                None => self.error_to_js_value(&err)?,
            };
            self.reject_promise(capability, reason);
        }
        Ok(())
    }

    /// `IteratorClose` with a throw completion: errors from `return` are discarded.
    pub(crate) fn close_sync_iterator(&mut self, sync: JsValue) {
        let saved = self.pending_exception.take();
        let root_mark = self.save_roots();
        self.push_root(sync);
        if let Some(exc) = saved {
            self.push_root(exc);
        }
        if let Ok(ret) = self.get_property(sync, "return")
            && Self::is_callable_value(ret)
        {
            self.push_root(ret);
            let _ = self.call_value(ret, sync, &[]);
        }
        self.restore_roots(root_mark);
        self.pending_exception = saved;
    }

    /// Looks up and invokes `[Symbol.asyncIterator]` (when `is_async`) or `[Symbol.iterator]`
    /// on `val`, walking its prototype chain.
    pub(crate) fn lookup_symbol_iterator(
        &mut self,
        val: JsValue,
        is_async: bool,
    ) -> EcmaResult<Option<JsValue>> {
        let props: &[&str] = if is_async {
            &["asyncIterator"]
        } else {
            &["iterator"]
        };
        for prop in props {
            let key: std::sync::Arc<str> = if *prop == "iterator" {
                let Some(key) = self.symbol_iterator_name() else {
                    continue;
                };
                key
            } else {
                let Some(sym_ctor) = self.cur_realm.globals.get("Symbol").copied() else {
                    continue;
                };
                let sym = self.get_prop_ic(sym_ctor, prop, u32::MAX, 0)?;
                if sym.is_undefined() {
                    continue;
                }
                std::sync::Arc::from(self.to_property_key(sym).as_ref())
            };
            let root_mark = self.save_roots();
            self.push_root(val);
            let method = match self.get_prop_ic(val, &key, u32::MAX, 0) {
                Ok(m) => m,
                Err(e) => {
                    self.restore_roots(root_mark);
                    return Err(e);
                }
            };
            if method.is_nullish() {
                self.restore_roots(root_mark);
                continue;
            }
            let is_callable = method.as_handle().is_some_and(|h| {
                matches!(
                    h.kind(),
                    HeapKind::Function | HeapKind::NativeFn | HeapKind::Proxy
                )
            });
            if !is_callable {
                self.restore_roots(root_mark);
                return Err(EcmaError::TypeError(format!(
                    "Symbol.{prop} is not a function"
                )));
            }
            self.push_root(method);
            let iter = self.call_value(method, val, &[]);
            self.restore_roots(root_mark);
            return Ok(Some(iter?));
        }
        Ok(None)
    }

    /// Executes `OpCode::GetIterator` for `for..of`, `for await..of`, and `yield*`.
    #[inline(never)]
    pub(super) fn exec_get_iterator(
        &mut self,
        frame_idx: usize,
        dst: u16,
        src: u16,
        is_async: bool,
    ) -> EcmaResult<()> {
        let val = self.read_reg(frame_idx, src);
        let is_ys = self.is_yield_star_get_iterator(frame_idx);
        let iter = self.iterator_for(val, is_async, is_ys)?;
        self.write_reg(frame_idx, dst, iter);
        Ok(())
    }

    /// `GetIterator(val)`. `is_ys` wraps a user iterator for `yield*` delegation.
    pub(super) fn iterator_for(
        &mut self,
        val: JsValue,
        is_async: bool,
        is_ys: bool,
    ) -> EcmaResult<JsValue> {
        self.ensure_iteration_guard();
        let Some(h) = val.as_handle() else {
            return Err(EcmaError::TypeError(format!(
                "{} is not iterable",
                self.format_value(val)
            )));
        };
        if is_async {
            // `GetIterator(val, async)`: `@@asyncIterator`, else the sync iterator
            // behind `CreateAsyncFromSyncIterator`.
            let iter_opt =
                self.with_temp_roots(&[val], |vm| vm.lookup_symbol_iterator(val, true))?;
            if let Some(iter) = iter_opt {
                return if is_ys {
                    self.wrap_yield_star_iter(iter)
                } else {
                    Ok(iter)
                };
            }
            let sync = self.iterator_for(val, false, false)?;
            return self.make_async_from_sync(sync);
        }
        match h.kind() {
            HeapKind::Generator => Ok(val),
            HeapKind::Iterator => {
                if matches!(
                    self.heap.iterator(h),
                    Some(it) if matches!(it.source, crate::heap::IteratorSource::Record { .. })
                ) {
                    return Ok(val);
                }
                if crate::builtins::is_builtin_source_iterator(self, h) {
                    if let Some(next_fn) = crate::builtins::builtin_next_override(self, h)? {
                        return self.wrap_iterator_record_with_next(val, next_fn);
                    }
                    return Ok(val);
                }
                if is_ys {
                    self.wrap_yield_star_iter(val)
                } else {
                    self.wrap_iterator_record(val)
                }
            }
            HeapKind::Map | HeapKind::Set if crate::builtins::has_default_iteration(self, h) => {
                let source = if h.kind() == HeapKind::Map {
                    crate::heap::IteratorSource::Map { map: h, index: 0 }
                } else {
                    crate::heap::IteratorSource::Set { set: h, index: 0 }
                };
                let it = self
                    .heap
                    .alloc(HeapObject::Iterator(crate::heap::JsIterator { source }))?;
                Ok(JsValue::from_handle(it))
            }
            HeapKind::Object | HeapKind::Proxy => {
                if let Some(iter) = self.lookup_symbol_iterator(val, is_async)? {
                    let iter = if is_ys {
                        self.wrap_yield_star_iter(iter)?
                    } else {
                        self.wrap_iterator_record(iter)?
                    };
                    return Ok(iter);
                }
                if h.kind() == HeapKind::Object
                    && self
                        .heap
                        .get_own_property(h, "next", &self.shapes)
                        .is_some()
                {
                    let iter = if is_ys {
                        self.wrap_yield_star_iter(val)?
                    } else {
                        self.wrap_iterator_record(val)?
                    };
                    return Ok(iter);
                }
                Err(EcmaError::TypeError("Object is not iterable".into()))
            }
            HeapKind::Array => {
                if self.can_fast_iterate_array(h) {
                    // Fast path chosen ONCE at loop entry.
                    let iter = crate::builtins::make_builtin_iterator(self, h)?;
                    self.record_fast_array_iter(iter, h);
                    return Ok(JsValue::from_handle(iter));
                }
                let Some(key) = self.symbol_iterator_name() else {
                    return Err(EcmaError::TypeError("Object is not iterable".into()));
                };
                // Walk the array's REAL prototype chain (never hardcoded `self.array_proto`).
                let iter = self.with_temp_roots(&[val], |vm| {
                    let method = vm.get_prop_ic(val, &key, u32::MAX, 0)?;
                    if method.is_nullish() {
                        return Err(EcmaError::TypeError("Object is not iterable".into()));
                    }
                    if !Self::is_callable_value(method) {
                        return Err(EcmaError::TypeError(
                            "Symbol.iterator is not a function".into(),
                        ));
                    }
                    vm.push_root(method);
                    vm.call_value(method, val, &[])
                })?;
                if is_ys {
                    self.wrap_yield_star_iter(iter)
                } else {
                    self.wrap_iterator_record(iter)
                }
            }
            HeapKind::String if self.cur_realm.iteration_intact & Self::ITER_INTACT_STRING != 0 => {
                let iter = crate::builtins::make_builtin_iterator(self, h)?;
                Ok(JsValue::from_handle(iter))
            }
            HeapKind::TypedArray => {
                let iter = crate::builtins::make_builtin_iterator(self, h)?;
                Ok(JsValue::from_handle(iter))
            }
            _ => {
                if let Some(iter) = self.lookup_symbol_iterator(val, is_async)? {
                    let iter = if is_ys {
                        self.wrap_yield_star_iter(iter)?
                    } else {
                        self.wrap_iterator_record(iter)?
                    };
                    return Ok(iter);
                }
                Err(EcmaError::TypeError("Value is not iterable".into()))
            }
        }
    }

    /// Reads `iter.next` once at `GetIterator` time and wraps `(iter, next)` in an
    /// `IteratorSource::Record` so later mutations to `iter.next` do not affect this loop.
    fn wrap_iterator_record(&mut self, iter: JsValue) -> EcmaResult<JsValue> {
        if let Some(ih) = iter.as_handle().filter(|h| h.kind() == HeapKind::Iterator) {
            if matches!(
                self.heap.iterator(ih),
                Some(it) if matches!(it.source, crate::heap::IteratorSource::Record { .. })
            ) {
                return Ok(iter);
            }
            if crate::builtins::is_builtin_source_iterator(self, ih) {
                if let Some(next_fn) = crate::builtins::builtin_next_override(self, ih)? {
                    return self.wrap_iterator_record_with_next(iter, next_fn);
                }
                return Ok(iter);
            }
        }
        if let Some(gh) = iter.as_handle().filter(|h| h.kind() == HeapKind::Generator)
            && self.is_sync_generator_intrinsic_next(gh)
        {
            return Ok(iter);
        }
        if !Self::is_js_object(iter) {
            return Err(EcmaError::TypeError("Iterator is not an object".into()));
        }
        let root_mark = self.save_roots();
        self.push_root(iter);
        let next_res = self.get_prop_ic(iter, "next", u32::MAX, 0);
        self.restore_roots(root_mark);
        let next_fn = next_res?;
        self.wrap_iterator_record_with_next(iter, next_fn)
    }

    fn wrap_iterator_record_with_next(
        &mut self,
        iter: JsValue,
        next: JsValue,
    ) -> EcmaResult<JsValue> {
        let root_mark = self.save_roots();
        self.push_root(iter);
        self.push_root(next);
        let rec = self
            .heap
            .alloc(HeapObject::Iterator(crate::heap::JsIterator {
                source: crate::heap::IteratorSource::Record { iter, next },
            }));
        self.restore_roots(root_mark);
        Ok(JsValue::from_handle(rec?))
    }

    /// Single `GetIterator` fast-path predicate for arrays.
    ///
    /// Returns `true` iff:
    /// 1. `ITER_INTACT_ARRAY` is set,
    /// 2. the array's real prototype is `self.array_proto`, and
    /// 3. the array has no own property bag (no own `Symbol.iterator` or accessors).
    #[inline]
    pub(crate) fn can_fast_iterate_array(&self, arr: Handle) -> bool {
        if (self.cur_realm.iteration_intact & Self::ITER_INTACT_ARRAY) == 0 {
            return false;
        }
        if self.array_props_len > 0 && self.array_props.contains_key(&arr) {
            return false;
        }
        self.effective_builtin_proto(arr, self.cur_realm.array_proto) == self.cur_realm.array_proto
    }

    /// Returns the `for-of` head that starts at `ls` with `IteratorNext`.
    pub(crate) fn match_for_of_at_loop_start(
        code: &[crate::bytecode::OpCode],
        constants: &[crate::bytecode::Constant],
        ls: usize,
    ) -> Option<ForOfSite> {
        use crate::bytecode::{Constant, OpCode};
        let OpCode::IteratorNext { dst: step_reg, .. } = *code.get(ls)? else {
            return None;
        };
        let Some(OpCode::GetPropIc {
            dst: done_reg,
            obj: d_obj,
            name_idx: done_name_idx,
            ..
        }) = code.get(ls + 1)
        else {
            return None;
        };
        if *d_obj != step_reg
            || !matches!(
                constants.get(*done_name_idx as usize),
                Some(Constant::String(s)) if s.as_ref() == "done"
            )
        {
            return None;
        }
        let Some(OpCode::JumpIfTrue {
            cond: j_cond,
            target: done_pc,
        }) = code.get(ls + 2)
        else {
            return None;
        };
        if *j_cond != *done_reg {
            return None;
        }
        let Some(OpCode::GetPropIc {
            dst: val_reg,
            obj: v_obj,
            name_idx: val_name_idx,
            ..
        }) = code.get(ls + 3)
        else {
            return None;
        };
        if *v_obj != step_reg
            || !matches!(
                constants.get(*val_name_idx as usize),
                Some(Constant::String(s)) if s.as_ref() == "value"
            )
        {
            return None;
        }
        Some(ForOfSite {
            done_reg: *done_reg,
            val_reg: *val_reg,
            done_pc: *done_pc,
            after_pc: (ls + 4) as u32,
        })
    }

    /// Executes `OpCode::IteratorNext` returning `{ value, done }` (or a `Promise` for async generators).
    #[inline(never)]
    pub(super) fn exec_iterator_next(
        &mut self,
        frame_idx: usize,
        dst: u16,
        iter: u16,
        val: u16,
    ) -> EcmaResult<()> {
        let iter_v = self.read_reg(frame_idx, iter);
        let input = self.read_reg(frame_idx, val);
        let ys_raw = {
            let frame = &self.frames[frame_idx];
            if frame.ip > 0 {
                self.protos
                    .get(frame.proto_id as usize)
                    .filter(|p| p.is_generator)
                    .and_then(|p| Self::match_yield_star_at_loop_start(&p.code, frame.ip - 1))
            } else {
                None
            }
        };
        let iter_input = ys_raw.is_some().then_some(input);
        let ys_site = ys_raw.filter(|s| !s.is_async);
        let for_of_site = {
            let frame = &self.frames[frame_idx];
            if ys_site.is_none() && frame.ip > 0 {
                self.protos.get(frame.proto_id as usize).and_then(|p| {
                    Self::match_for_of_at_loop_start(&p.code, &p.constants, frame.ip - 1)
                })
            } else {
                None
            }
        };
        match self.iterator_step(iter_v, iter_input, for_of_site.is_some())? {
            IterStep::Object(step) => self.finish_iterator_next(frame_idx, dst, step, ys_site),
            IterStep::Pair(value, done) => {
                if let Some(site) = for_of_site {
                    self.write_reg(frame_idx, site.done_reg, JsValue::from_bool(done));
                    if done {
                        self.frames[frame_idx].ip = site.done_pc as usize;
                    } else {
                        self.write_reg(frame_idx, site.val_reg, value);
                        self.frames[frame_idx].ip = site.after_pc as usize;
                    }
                    return Ok(());
                }
                let step = crate::builtins::make_iter_result(self, value, done)?;
                self.finish_iterator_next(frame_idx, dst, step, ys_site)
            }
        }
    }

    /// Runs one `next` step of `iter_v`.
    ///
    /// With `unboxed`, a generator or built-in source iterator returns
    /// [`IterStep::Pair`] and allocates no result object.
    pub(crate) fn iterator_step(
        &mut self,
        iter_v: JsValue,
        input: Option<JsValue>,
        unboxed: bool,
    ) -> EcmaResult<IterStep> {
        let Some(ih) = iter_v.as_handle() else {
            return Err(EcmaError::TypeError("Invalid iterator".into()));
        };
        if ih.kind() == HeapKind::Generator {
            let intrinsic_next = self.sync_generator_intrinsic_next_handle(ih);
            let send = input.unwrap_or_else(JsValue::undefined);
            if let Some(next_handle) = intrinsic_next {
                if unboxed {
                    self.native_frames.push(crate::vm::NativeFrameEntry {
                        frame_depth: self.frames.len(),
                        callee_handle: next_handle,
                        this_val: iter_v,
                        is_ctor: false,
                    });
                    let res = self.resume_generator_raw(ih, send, None);
                    if let Err(err) = &res {
                        self.record_error_frames_if_needed(err);
                    }
                    self.native_frames.pop();
                    let (value, done) = res?;
                    return Ok(IterStep::Pair(value, done));
                }
                self.native_frames.push(crate::vm::NativeFrameEntry {
                    frame_depth: self.frames.len(),
                    callee_handle: next_handle,
                    this_val: iter_v,
                    is_ctor: false,
                });
                let res = self.resume_generator(ih, send, None);
                if let Err(err) = &res {
                    self.record_error_frames_if_needed(err);
                }
                self.native_frames.pop();
                return res.map(IterStep::Object);
            }
            // An async generator goes through its `next` method, which queues requests.
            let root_mark = self.save_roots();
            self.push_root(iter_v);
            if let Some(v) = input {
                self.push_root(v);
            }
            let next_fn = match self.get_prop_ic(iter_v, "next", u32::MAX, 0) {
                Ok(f) => f,
                Err(e) => {
                    self.restore_roots(root_mark);
                    return Err(e);
                }
            };
            if !Self::is_callable_value(next_fn) {
                self.restore_roots(root_mark);
                return Err(EcmaError::TypeError(
                    "Iterator next is not a function".into(),
                ));
            }
            self.push_root(next_fn);
            let res = match input {
                Some(v) => self.call_value(next_fn, iter_v, &[v]),
                None => self.call_value(next_fn, iter_v, &[]),
            };
            self.restore_roots(root_mark);
            return res.map(IterStep::Object);
        }
        if ih.kind() == HeapKind::Iterator {
            self.sync_fast_array_iter(ih);
            if let Some((iter, next_fn)) = self.heap.iterator(ih).and_then(|it| match it.source {
                crate::heap::IteratorSource::Record { iter, next } => Some((iter, next)),
                _ => None,
            }) {
                if !Self::is_callable_value(next_fn) {
                    return Err(EcmaError::TypeError(
                        "Iterator next is not a function".into(),
                    ));
                }
                return match input {
                    Some(v) => self.call_value(next_fn, iter, &[v]),
                    None => self.call_value(next_fn, iter, &[]),
                }
                .map(IterStep::Object);
            }
            if let Some((sync, next)) = crate::builtins::async_from_sync_parts(self, ih) {
                return self
                    .async_from_sync_next_opt(sync, next, input)
                    .map(IterStep::Object);
            }
            if crate::builtins::is_builtin_source_iterator(self, ih) {
                let is_array_iter = matches!(
                    self.heap.iterator(ih),
                    Some(it) if matches!(it.source, crate::heap::IteratorSource::Array { .. })
                );
                if !is_array_iter
                    && let Some(next_fn) = crate::builtins::builtin_next_override(self, ih)?
                {
                    return match input {
                        Some(v) => self.call_value(next_fn, iter_v, &[v]),
                        None => self.call_value(next_fn, iter_v, &[]),
                    }
                    .map(IterStep::Object);
                }
                let (value, done) = crate::builtins::builtin_iter_step(self, ih)?;
                if unboxed {
                    return Ok(IterStep::Pair(value, done));
                }
                return crate::builtins::make_iter_result(self, value, done).map(IterStep::Object);
            }
            let proto = crate::builtins::iterator_instance_proto(self, ih);
            let root_mark = self.save_roots();
            self.push_root(iter_v);
            if let Some(v) = input {
                self.push_root(v);
            }
            let next_fn = match self.get_proto_property(proto, iter_v, "next") {
                Ok(f) => f,
                Err(e) => {
                    self.restore_roots(root_mark);
                    return Err(e);
                }
            };
            self.push_root(next_fn);
            let res = match input {
                Some(v) => self.call_value(next_fn, iter_v, &[v]),
                None => self.call_value(next_fn, iter_v, &[]),
            };
            self.restore_roots(root_mark);
            return res.map(IterStep::Object);
        }
        if let Some(inner) = self
            .heap
            .get_own_property_key(ih, self.wk.iter_inner, &self.shapes)
        {
            let next_fn = self
                .heap
                .get_own_property(ih, "__ecmar_iter_next", &self.shapes)
                .unwrap_or_else(JsValue::undefined);
            if !Self::is_callable_value(next_fn) {
                return Err(EcmaError::TypeError(
                    "Iterator next is not a function".into(),
                ));
            }
            return match input {
                Some(v) => self.call_value(next_fn, inner, &[v]),
                None => self.call_value(next_fn, inner, &[]),
            }
            .map(IterStep::Object);
        }
        let root_mark = self.save_roots();
        self.push_root(iter_v);
        if let Some(v) = input {
            self.push_root(v);
        }
        let next_fn = match self.own_data_fast(ih, self.wk.next) {
            Some(f) => f,
            None => match self.get_prop_ic(iter_v, "next", u32::MAX, 0) {
                Ok(f) => f,
                Err(e) => {
                    self.restore_roots(root_mark);
                    return Err(e);
                }
            },
        };
        if next_fn.is_undefined() {
            self.restore_roots(root_mark);
            return Err(EcmaError::TypeError(
                "Iterator missing next() method".into(),
            ));
        }
        self.push_root(next_fn);
        let res = match input {
            Some(v) => self.call_value(next_fn, iter_v, &[v]),
            None => self.call_value(next_fn, iter_v, &[]),
        };
        self.restore_roots(root_mark);
        res.map(IterStep::Object)
    }

    fn finish_iterator_next(
        &mut self,
        frame_idx: usize,
        dst: u16,
        step: JsValue,
        ys_site: Option<YieldStarSite>,
    ) -> EcmaResult<()> {
        if !Self::is_js_object(step) {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        if let Some(site) = ys_site {
            let fast_done =
                self.iter_result_shape
                    .zip(step.as_handle())
                    .and_then(|(expected, sh)| match self.heap.obj(sh) {
                        Some(o) if !o.is_dict() && o.shape() == expected => {
                            self.heap.get_object_slot(sh, 1)
                        }
                        _ => None,
                    });
            let done_val = if let Some(v) = fast_done {
                v
            } else {
                let root_mark = self.save_roots();
                self.push_root(step);
                let done_res = self.get_property(step, "done");
                self.restore_roots(root_mark);
                done_res?
            };
            let done = self.is_truthy(done_val) && !self.is_html_dda_value(done_val);
            self.write_reg(frame_idx, dst, step);
            if done {
                self.frames[frame_idx].ip = site.done_pc as usize;
            } else {
                self.write_reg(frame_idx, site.yield_val_reg, step);
                self.frames[frame_idx].ip = site.yield_pc as usize;
            }
            return Ok(());
        }
        self.write_reg(frame_idx, dst, step);
        Ok(())
    }

    /// Executes `OpCode::ImportMeta`, producing `{ url }`.
    #[inline(never)]
    pub(super) fn exec_import_meta(&mut self, frame_idx: usize, dst: u16) -> EcmaResult<()> {
        let obj = self.heap.alloc_object(self.cur_realm.object_proto)?;
        let url_str = self.current_module_url_for_frame(frame_idx);
        let url_val = self.heap.alloc_string(url_str)?;
        let _ = self
            .heap
            .set_property(obj, "url", url_val, &mut self.shapes)?;
        self.write_reg(frame_idx, dst, JsValue::from_handle(obj));
        Ok(())
    }

    /// Executes `OpCode::DefineObjectProto` for Annex B `{ __proto__: proto }` syntax.
    #[inline(never)]
    pub(super) fn exec_define_object_proto(&mut self, frame_idx: usize, obj: u16, proto: u16) {
        let obj_v = self.read_reg(frame_idx, obj);
        let proto_v = self.read_reg(frame_idx, proto);
        let Some(oh) = obj_v.as_handle() else {
            return;
        };
        let target = if proto_v.is_null() {
            None
        } else if let Some(ph) = proto_v.as_handle().filter(|&h| is_object_like_handle(h)) {
            Some(ph)
        } else {
            return;
        };
        let old_proto = self.heap.obj(oh).and_then(|o| o.proto());
        self.on_set_prototype_of(oh, old_proto, target);
        if let Some(mut o) = self.heap.obj_mut(oh) {
            o.set_proto(target);
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(super) fn poll_bg_compilations(&mut self) {
        if self
            .bg_has_completed
            .load(std::sync::atomic::Ordering::Acquire)
        {
            self.drain_bg_compilations();
        }
    }

    #[cfg(feature = "jit")]
    fn proto_live_ics_base(proto: &crate::bytecode::FunctionProto) -> usize {
        if proto.live_proto_ics.is_empty() {
            0
        } else {
            proto.live_proto_ics.as_ptr() as usize
        }
    }

    #[cfg(feature = "jit")]
    fn set_bg_pending(&mut self, kind: &crate::jit::bg::BgJobKind, pending: bool) {
        match kind {
            crate::jit::bg::BgJobKind::WholeFn { proto_id } => {
                if let Some(Some(entry)) = self.jit_table.get_mut(*proto_id as usize) {
                    entry.bg_pending = pending;
                    if !pending {
                        entry.bg_cancel = None;
                    }
                }
            }
            crate::jit::bg::BgJobKind::Osr {
                proto_id,
                entry_pc,
                boxed_key,
            } => {
                let entry = match boxed_key {
                    Some(boxed) => {
                        self.osr_boxed_cache
                            .get_mut(&(*proto_id, *entry_pc, boxed.clone()))
                    }
                    None => self.osr_unboxed_cache.get_mut(&(*proto_id, *entry_pc)),
                };
                if let Some(entry) = entry {
                    entry.bg_pending = pending;
                    if !pending {
                        entry.bg_cancel = None;
                    }
                }
            }
        }
    }

    #[cfg(feature = "jit")]
    fn set_bg_cancel_token(
        &mut self,
        kind: &crate::jit::bg::BgJobKind,
        token: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        match kind {
            crate::jit::bg::BgJobKind::WholeFn { proto_id } => {
                if let Some(Some(entry)) = self.jit_table.get_mut(*proto_id as usize) {
                    Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                    entry.bg_cancel = Some(token);
                }
            }
            crate::jit::bg::BgJobKind::Osr {
                proto_id,
                entry_pc,
                boxed_key,
            } => {
                let entry = match boxed_key {
                    Some(boxed) => {
                        self.osr_boxed_cache
                            .get_mut(&(*proto_id, *entry_pc, boxed.clone()))
                    }
                    None => self.osr_unboxed_cache.get_mut(&(*proto_id, *entry_pc)),
                };
                if let Some(entry) = entry {
                    Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                    entry.bg_cancel = Some(token);
                }
            }
        }
    }

    #[cfg(feature = "jit")]
    fn cancel_bg_job_for_kind(&mut self, kind: &crate::jit::bg::BgJobKind) {
        match kind {
            crate::jit::bg::BgJobKind::WholeFn { proto_id } => {
                if let Some(Some(entry)) = self.jit_table.get_mut(*proto_id as usize) {
                    Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                }
            }
            crate::jit::bg::BgJobKind::Osr {
                proto_id,
                entry_pc,
                boxed_key,
            } => {
                let entry = match boxed_key {
                    Some(boxed) => {
                        self.osr_boxed_cache
                            .get_mut(&(*proto_id, *entry_pc, boxed.clone()))
                    }
                    None => self.osr_unboxed_cache.get_mut(&(*proto_id, *entry_pc)),
                };
                if let Some(entry) = entry {
                    Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                }
            }
        }
    }

    #[cfg(feature = "jit")]
    const INITIAL_BASELINE_BYTES_PER_OP: usize = 160;
    #[cfg(feature = "jit")]
    const INITIAL_CRANELIFT_BYTES_PER_OP: usize = 120;
    #[cfg(feature = "jit")]
    const MIN_CODE_ESTIMATE_BYTES: usize = 256;

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn estimate_baseline_code_bytes(&self, op_count: usize) -> usize {
        let (ops, bytes) = self.baseline_code_size_acc;
        let avg = bytes
            .checked_div(ops)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(Self::INITIAL_BASELINE_BYTES_PER_OP);
        let raw = op_count.max(1).saturating_mul(avg);
        (raw.saturating_mul(5) / 4).max(Self::MIN_CODE_ESTIMATE_BYTES)
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn estimate_cranelift_code_bytes(&self, op_count: usize) -> usize {
        let (ops, bytes) = self.cranelift_code_size_acc;
        let avg = bytes
            .checked_div(ops)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(Self::INITIAL_CRANELIFT_BYTES_PER_OP);
        let raw = op_count.max(1).saturating_mul(avg);
        (raw.saturating_mul(5) / 4).max(Self::MIN_CODE_ESTIMATE_BYTES)
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_baseline_code_size(&mut self, op_count: usize, code_bytes: usize) {
        self.baseline_code_size_acc.0 = self
            .baseline_code_size_acc
            .0
            .saturating_add(op_count.max(1) as u64);
        self.baseline_code_size_acc.1 = self
            .baseline_code_size_acc
            .1
            .saturating_add(code_bytes as u64);
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_cranelift_code_size(&mut self, op_count: usize, code_bytes: usize) {
        self.cranelift_code_size_acc.0 = self
            .cranelift_code_size_acc
            .0
            .saturating_add(op_count.max(1) as u64);
        self.cranelift_code_size_acc.1 = self
            .cranelift_code_size_acc
            .1
            .saturating_add(code_bytes as u64);
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_baseline_compile_cost(&mut self, code_bytes: usize, compile_ns: u64) {
        self.baseline_compile_cost_acc.0 = self
            .baseline_compile_cost_acc
            .0
            .saturating_add(code_bytes as u64);
        self.baseline_compile_cost_acc.1 =
            self.baseline_compile_cost_acc.1.saturating_add(compile_ns);
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_cranelift_compile_cost(&mut self, code_bytes: usize, compile_ns: u64) {
        self.cranelift_compile_cost_acc.0 = self
            .cranelift_compile_cost_acc
            .0
            .saturating_add(code_bytes as u64);
        self.cranelift_compile_cost_acc.1 =
            self.cranelift_compile_cost_acc.1.saturating_add(compile_ns);
    }

    /// Computes the effective Baseline compile threshold for a function with `code_len` ops
    /// and `eviction_count` previous evictions.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn effective_baseline_threshold(&self, code_len: usize, eviction_count: u8) -> u32 {
        if self.baseline_threshold == 0 || self.baseline_threshold == u32::MAX {
            return self.baseline_threshold;
        }
        let base = if self.sync_jit
            || self.baseline_threshold < crate::vm::state::DEFAULT_BASELINE_THRESHOLD
        {
            self.baseline_threshold
        } else {
            (code_len as u32).saturating_mul(10).clamp(40, 360)
        };
        let shift = eviction_count.min(4);
        base.saturating_mul(1u32 << shift)
    }

    /// Computes the effective Tier-2 (Cranelift) compile threshold for a function with
    /// `code_len` ops, loop presence `has_loop`, and `eviction_count` previous evictions.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn effective_jit_threshold(
        &self,
        code_len: usize,
        has_loop: bool,
        eviction_count: u8,
    ) -> u32 {
        let raw_base = if has_loop {
            self.jit_threshold
        } else {
            let base = Self::compute_loop_free_work_call_threshold(
                self.jit_loop_free_threshold,
                self.sync_jit,
                code_len,
            );
            if base != u32::MAX && !self.sync_jit && self.hot_threshold >= 8 {
                let roi_calls = ((code_len as u32).saturating_mul(12)).max(600);
                base.max(roi_calls)
            } else {
                base
            }
        };
        if raw_base == u32::MAX {
            return u32::MAX;
        }
        let shift = eviction_count.min(4);
        raw_base.saturating_mul(1u32 << shift)
    }

    /// Cold handler invoked when `FunctionProto::compile_countdown` is `0` (uninitialized)
    /// or `1` (threshold reached).
    ///
    /// Computes the next compilation milestone (Tier-1 optimize, Baseline, or Tier-2),
    /// fires any milestone whose threshold has been reached, and resets `compile_countdown`
    /// to the exact delta until the next milestone (or `u32::MAX` when no further
    /// compilation is eligible).
    #[cfg(feature = "jit")]
    #[cold]
    #[inline(never)]
    pub(crate) fn on_compile_countdown_zero(&mut self, proto_id: u32) {
        let (
            can_compile,
            can_baseline,
            baseline_unsupported,
            hit_no_room,
            is_evicted,
            eviction_count,
        ) = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .map_or((true, true, false, false, false, 0), |e| {
                let no_room = e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch);
                let evicted = self.is_eviction_blocked(e.evicted_in_cleanup_epoch);
                let unblocked = !e.disabled && !evicted && !no_room;
                let can_bl = e.compiled.is_none() && unblocked && !e.baseline_unsupported;
                let can_t2 = (e.compiled.is_none() || e.tier == JitCodeTier::Baseline)
                    && !e.optimized
                    && unblocked;
                (
                    can_t2,
                    can_bl,
                    e.baseline_unsupported,
                    no_room,
                    evicted,
                    e.eviction_count,
                )
            });
        if hit_no_room {
            self.poll_code_reclaim_timer();
            if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                proto.compile_countdown = 1;
            }
            return;
        }
        let Some((cd, prev_hotness, code_len, has_loop, is_tier1, tier2_worthwhile)) =
            self.protos.get(proto_id as usize).map(|p| {
                let worth = self.sync_jit
                    || self.baseline_threshold == u32::MAX
                    || Self::proto_benefits_from_tier2(p);
                (
                    p.compile_countdown,
                    p.hotness,
                    p.code.len(),
                    (p.call_flags & crate::bytecode::CALL_FLAG_HAS_LOOP) != 0,
                    (p.call_flags & crate::bytecode::CALL_FLAG_TIER1) != 0,
                    worth,
                )
            })
        else {
            return;
        };

        let eff_tier1 = self.hot_threshold;
        let eff_baseline = self.effective_baseline_threshold(code_len, eviction_count);
        let eff_jit = self.effective_jit_threshold(code_len, has_loop, eviction_count);

        let tier1_active = !is_tier1 && eff_tier1 < u32::MAX;
        let allow_jit_compile = tier2_worthwhile
            || baseline_unsupported
            || self.sync_jit
            || self.baseline_threshold == u32::MAX;
        let baseline_active = can_baseline && eff_baseline > 0 && eff_baseline < u32::MAX;
        let jit_active = can_compile && allow_jit_compile && eff_jit < u32::MAX;

        let next_milestone = |min_gt_or_eq: u32,
                              t1_on: bool,
                              bl_on: bool,
                              j2_on: bool,
                              strict: bool|
         -> Option<u32> {
            let mut best: Option<u32> = None;
            let mut consider = |on: bool, val: u32| {
                if on
                    && (if strict {
                        val > min_gt_or_eq
                    } else {
                        val >= min_gt_or_eq
                    })
                {
                    best = Some(best.map_or(val, |b| b.min(val)));
                }
            };
            consider(t1_on, eff_tier1);
            consider(bl_on, eff_baseline);
            consider(j2_on, eff_jit);
            best
        };

        let current_hotness = if cd == 0 {
            let h = prev_hotness.saturating_add(1);
            if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                proto.hotness = h;
            }
            if let Some(target) =
                next_milestone(0, tier1_active, baseline_active, jit_active, false)
            {
                if target > h {
                    if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                        proto.compile_countdown = target - h;
                    }
                    return;
                }
            } else {
                if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                    proto.compile_countdown = if is_evicted { 1 } else { u32::MAX };
                }
                return;
            }
            h
        } else {
            let target = next_milestone(
                prev_hotness,
                tier1_active,
                baseline_active,
                jit_active,
                true,
            )
            .unwrap_or(prev_hotness);
            let h = prev_hotness.max(target);
            if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                proto.hotness = h;
            }
            h
        };

        // Fire Tier-1 optimization if its threshold has been reached.
        let mut did_tier1 = false;
        if tier1_active && current_hotness >= eff_tier1 {
            let captured_locals = self.collect_captured_local_regs(proto_id);
            if let Some(proto) = self.protos.get_mut(proto_id as usize) {
                if crate::tier1::optimize_proto(proto, &captured_locals) {
                    self.stats.tier1_compilations += 1;
                }
                let (has_loop, benefits, tight) =
                    crate::bytecode::FunctionProto::compute_tier2_flags(&proto.code);
                proto.has_loop = has_loop;
                if has_loop {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_LOOP;
                }
                if benefits {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_BENEFITS_TIER2;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_BENEFITS_TIER2;
                }
                if tight {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_TIGHT_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_TIGHT_LOOP;
                }
                did_tier1 = true;
            }
        }

        if baseline_active && current_hotness >= eff_baseline && eff_baseline < eff_jit {
            self.maybe_compile_baseline_jit(proto_id);
        }
        if jit_active && current_hotness >= eff_jit {
            self.maybe_compile_native_jit(proto_id);
        }
        if baseline_active && current_hotness >= eff_baseline && eff_baseline >= eff_jit {
            self.maybe_compile_baseline_jit(proto_id);
        }
        let now_bl_unsupported = !baseline_unsupported
            && self
                .jit_table
                .get(proto_id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.baseline_unsupported);
        if can_compile && now_bl_unsupported && eff_jit < u32::MAX && current_hotness >= eff_jit {
            self.maybe_compile_native_jit(proto_id);
        }

        // Re-check eligibility after any compilation attempt and schedule the next milestone.
        let (
            post_can_compile,
            post_can_baseline,
            post_bl_unsupported,
            post_blocked,
            post_bg_deferred,
        ) = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .map_or((true, true, false, false, true), |e| {
                let no_room = e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch);
                let evicted = self.is_eviction_blocked(e.evicted_in_cleanup_epoch);
                let unblocked = !e.disabled && !evicted && !no_room;
                let can_bl = e.compiled.is_none() && unblocked && !e.baseline_unsupported;
                let can_t2 = (e.compiled.is_none() || e.tier == JitCodeTier::Baseline)
                    && !e.optimized
                    && unblocked;
                let deferred = e.compiled.is_none() && !e.bg_pending && unblocked;
                (
                    can_t2,
                    can_bl,
                    e.baseline_unsupported,
                    no_room || evicted,
                    deferred,
                )
            });
        let next_cd = if post_blocked {
            1
        } else {
            let post_allow_t2 = allow_jit_compile || post_bl_unsupported;
            let t1_rem = tier1_active && !did_tier1;
            let bl_rem = post_can_baseline && eff_baseline > 0 && eff_baseline < u32::MAX;
            let j2_rem = post_can_compile && post_allow_t2 && eff_jit < u32::MAX;
            if let Some(t) = next_milestone(current_hotness, t1_rem, bl_rem, j2_rem, true) {
                t.saturating_sub(current_hotness).max(1)
            } else if post_bg_deferred
                && ((j2_rem && current_hotness >= eff_jit)
                    || (bl_rem && current_hotness >= eff_baseline))
            {
                // Background compile queue was full (MAX_BG_IN_FLIGHT_PER_REALM); retry shortly.
                16
            } else {
                u32::MAX
            }
        };
        if let Some(proto) = self.protos.get_mut(proto_id as usize) {
            proto.compile_countdown = next_cd;
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_code_has_room(&self, estimate: usize) -> bool {
        !self.code_cache_full && self.code_arena.has_room(estimate)
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn poll_code_reclaim_timer(&mut self) {
        if !self.code_cache_full {
            return;
        }
        let ticks = self.code_full_poll_ticks.wrapping_add(1);
        self.code_full_poll_ticks = ticks;
        if (ticks & crate::vm::state::CODE_RECLAIM_CHECK_MASK) == 0 {
            let now_ms = self.jit_clock_now_ms();
            if now_ms.saturating_sub(self.last_code_reclaim_ms) >= self.code_reclaim_wait_ms {
                self.code_reclaim_due = true;
            }
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn is_proto_no_room(&self, proto_id: u32) -> bool {
        self.jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch))
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn check_jit_code_room(&mut self, estimate: usize) -> bool {
        if self.jit_code_has_room(estimate) {
            return true;
        }
        self.mark_code_cache_full();
        self.stats.jit_compiles_skipped_no_room =
            self.stats.jit_compiles_skipped_no_room.saturating_add(1);
        self.poll_code_reclaim_timer();
        false
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn mark_proto_no_room(&mut self, proto_id: u32) {
        let idx = proto_id as usize;
        if self.jit_table.len() <= idx {
            self.jit_table.resize_with(idx + 1, || None);
        }
        let epoch = self.code_cleanup_epoch;
        let entry = self.jit_table[idx].get_or_insert_with(|| JitTableEntry {
            compiled: None,
            tier: JitCodeTier::CraneliftFast,
            deopt_count: 0,
            disabled: false,
            compiled_ic_epoch: 0,
            recompile_count: 0,
            optimized: false,
            fast_execs: 0,
            bg_pending: false,
            bg_cancel: None,
            eviction_count: 0,
            used: false,
            last_used_epoch: 0,
            evicted_in_cleanup_epoch: None,
            no_room_cleanup_epoch: None,
            baseline_unsupported: false,
            deopted_pcs: crate::fxhash::FxHashSet::default(),
            index_feedback: crate::fxhash::FxHashMap::default(),
            opt_disabled: false,
            opt_deopt_count: 0,
        });
        let first_refusal_without_code =
            entry.compiled.is_none() && entry.no_room_cleanup_epoch.is_none();
        entry.no_room_cleanup_epoch = Some(epoch);
        if first_refusal_without_code {
            self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn mark_osr_boxed_no_room(&mut self, key: &(u32, u32, Box<[u16]>)) {
        let epoch = self.code_cleanup_epoch;
        if let Some(entry) = self.osr_boxed_cache.get_mut(key) {
            let first_refusal_without_code =
                entry.compiled.is_none() && entry.no_room_cleanup_epoch.is_none();
            entry.no_room_cleanup_epoch = Some(epoch);
            if first_refusal_without_code {
                self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
            }
        } else if self.osr_unboxed_cache.len() + self.osr_boxed_cache.len() < MAX_OSR_CACHE_ENTRIES
        {
            self.osr_boxed_cache.insert(
                key.clone(),
                OsrCacheEntry {
                    compiled: None,
                    deopt_count: 0,
                    disabled: false,
                    compiled_ic_epoch: 0,
                    recompile_count: 0,
                    optimized: false,
                    fast_execs: 0,
                    bg_pending: false,
                    bg_cancel: None,
                    eviction_count: 0,
                    used: false,
                    last_used_epoch: 0,
                    evicted_in_cleanup_epoch: None,
                    no_room_cleanup_epoch: Some(epoch),
                    opt_disabled: false,
                    opt_deopt_count: 0,
                    tier_up_disabled: false,
                },
            );
            self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
        } else {
            self.mark_proto_no_room(key.0);
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn mark_osr_unboxed_no_room(&mut self, key: &(u32, u32)) {
        let epoch = self.code_cleanup_epoch;
        if let Some(entry) = self.osr_unboxed_cache.get_mut(key) {
            let first_refusal_without_code =
                entry.compiled.is_none() && entry.no_room_cleanup_epoch.is_none();
            entry.no_room_cleanup_epoch = Some(epoch);
            if first_refusal_without_code {
                self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
            }
        } else if self.osr_unboxed_cache.len() + self.osr_boxed_cache.len() < MAX_OSR_CACHE_ENTRIES
        {
            self.osr_unboxed_cache.insert(
                *key,
                OsrCacheEntry {
                    compiled: None,
                    deopt_count: 0,
                    disabled: false,
                    compiled_ic_epoch: 0,
                    recompile_count: 0,
                    optimized: false,
                    fast_execs: 0,
                    bg_pending: false,
                    bg_cancel: None,
                    eviction_count: 0,
                    used: false,
                    last_used_epoch: 0,
                    evicted_in_cleanup_epoch: None,
                    no_room_cleanup_epoch: Some(epoch),
                    opt_disabled: false,
                    opt_deopt_count: 0,
                    tier_up_disabled: false,
                },
            );
            self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
        } else {
            self.mark_proto_no_room(key.0);
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn mark_bg_kind_no_room(&mut self, kind: &crate::jit::bg::BgJobKind) {
        match kind {
            crate::jit::bg::BgJobKind::WholeFn { proto_id } => self.mark_proto_no_room(*proto_id),
            crate::jit::bg::BgJobKind::Osr {
                proto_id,
                entry_pc,
                boxed_key,
            } => match boxed_key {
                Some(boxed) => self.mark_osr_boxed_no_room(&(*proto_id, *entry_pc, boxed.clone())),
                None => self.mark_osr_unboxed_no_room(&(*proto_id, *entry_pc)),
            },
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn note_jit_no_room(&mut self) {
        self.mark_code_cache_full();
        self.stats.jit_compiles_failed_no_room =
            self.stats.jit_compiles_failed_no_room.saturating_add(1);
    }

    #[cfg(feature = "jit")]
    fn should_skip_bg_compile(
        &self,
        kind: &crate::jit::bg::BgJobKind,
        optimize: bool,
        ic_epoch: u32,
    ) -> bool {
        match kind {
            crate::jit::bg::BgJobKind::WholeFn { proto_id } => self
                .jit_table
                .get(*proto_id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|entry| {
                    entry.disabled
                        || self.is_eviction_blocked(entry.evicted_in_cleanup_epoch)
                        || entry.no_room_cleanup_epoch == Some(self.code_cleanup_epoch)
                        || (entry.optimized && !optimize)
                        || (entry.optimized && optimize && !entry.used)
                        || (entry.optimized && optimize && ic_epoch <= entry.compiled_ic_epoch)
                }),
            crate::jit::bg::BgJobKind::Osr {
                proto_id,
                entry_pc,
                boxed_key,
            } => {
                if self.is_proto_no_room(*proto_id) {
                    return true;
                }
                let entry = match boxed_key {
                    Some(boxed) => self
                        .osr_boxed_cache
                        .get(&(*proto_id, *entry_pc, boxed.clone())),
                    None => self.osr_unboxed_cache.get(&(*proto_id, *entry_pc)),
                };
                entry.is_some_and(|e| {
                    e.disabled
                        || self.is_eviction_blocked(e.evicted_in_cleanup_epoch)
                        || e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch)
                        || (e.optimized && !optimize)
                        || (e.optimized && optimize && !e.used)
                        || (e.optimized && optimize && ic_epoch <= e.compiled_ic_epoch)
                })
            }
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn enqueue_bg_compile(
        &mut self,
        kind: crate::jit::bg::BgJobKind,
        priority: u8,
        optimize: bool,
        extra_boxed: Vec<u16>,
    ) {
        self.enqueue_bg_compile_inner(kind, priority, optimize, extra_boxed, false);
    }

    #[cfg(feature = "jit")]
    fn collect_direct_callee_protos(
        proto: &crate::bytecode::FunctionProto,
        live_proto_ics: &[crate::ic::LiveProtoIc],
        heap: &crate::heap::Heap,
        depth: u8,
        out: &mut Vec<(u32, u8)>,
    ) {
        let next_depth = depth + 1;
        for call_ic in &proto.call_ics {
            match call_ic.target {
                crate::ic::CallTarget::JsProto { proto_id } => out.push((proto_id, next_depth)),
                crate::ic::CallTarget::PolyJs { targets, len } => {
                    for &proto_id in &targets[..usize::from(len)] {
                        out.push((proto_id, next_depth));
                    }
                }
                crate::ic::CallTarget::BoundFn {
                    target_proto_id, ..
                } => out.push((target_proto_id, next_depth)),
                _ => {}
            }
        }
        for slot in proto.ics_slice() {
            if let Some(full) = slot.as_full() {
                for entry in full.proto_entries()[..full.proto_count()].iter().flatten() {
                    if let Some(g_pid) = entry.getter_proto_id {
                        out.push((g_pid, next_depth));
                    }
                }
                for entry in full.setter_entries()[..full.setter_count()]
                    .iter()
                    .flatten()
                {
                    if let Some(s_pid) = entry.setter_proto_id {
                        out.push((s_pid, next_depth));
                    }
                }
            }
        }
        for op in proto.code.iter() {
            if let crate::bytecode::OpCode::MakeClosure {
                proto_id: cb_pid, ..
            } = *op
            {
                out.push((cb_pid, next_depth));
            }
            if let crate::bytecode::OpCode::GetSuperPropIc { ic_idx, .. } = *op
                && let Some(full) = proto
                    .ics_slice()
                    .get(ic_idx as usize)
                    .and_then(|s| s.as_full())
            {
                for entry in full.proto_entries()[..full.proto_count()].iter().flatten() {
                    if entry.getter.is_none()
                        && entry.is_cell_valid()
                        && let Some(val) =
                            heap.get_object_slot(entry.holder_handle, entry.holder_slot)
                        && let Some(fh) = val.as_handle()
                        && fh.kind() == crate::value::HeapKind::Function
                        && let Some(f) = heap.func(fh)
                    {
                        out.push((f.proto_id(), next_depth));
                    }
                }
            }
        }
        for live in live_proto_ics {
            if live.getter_proto_id != u32::MAX {
                out.push((live.getter_proto_id, next_depth));
            }
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn record_inline_stats(&mut self, s: crate::jit::cranelift::InlineCompileStats) {
        self.stats.jit_calls_inlined = self
            .stats
            .jit_calls_inlined
            .saturating_add(u64::from(s.calls_inlined));
        self.stats.jit_inline_refused_no_feedback = self
            .stats
            .jit_inline_refused_no_feedback
            .saturating_add(u64::from(s.refused_no_feedback));
        self.stats.jit_inline_refused_not_js_proto = self
            .stats
            .jit_inline_refused_not_js_proto
            .saturating_add(u64::from(s.refused_not_js_proto));
        self.stats.jit_inline_refused_no_snapshot = self
            .stats
            .jit_inline_refused_no_snapshot
            .saturating_add(u64::from(s.refused_no_snapshot));
        self.stats.jit_inline_refused_not_pure = self
            .stats
            .jit_inline_refused_not_pure
            .saturating_add(u64::from(s.refused_not_pure));
        self.stats.jit_inline_refused_large_fn_no_opt = self
            .stats
            .jit_inline_refused_large_fn_no_opt
            .saturating_add(u64::from(s.refused_large_fn_no_opt));
        self.stats.jit_inline_refused_budget = self
            .stats
            .jit_inline_refused_budget
            .saturating_add(u64::from(s.refused_budget));
        self.stats.jit_inline_refused_poly_cap = self
            .stats
            .jit_inline_refused_poly_cap
            .saturating_add(u64::from(s.refused_poly_cap));
        self.record_opt_refusal(s.opt_refusal);
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn record_opt_refusal(&mut self, reason: Option<crate::jit::opt::OptRefusalReason>) {
        match reason {
            Some(crate::jit::opt::OptRefusalReason::CodeTooLarge) => {
                self.stats.opt_refused_code_len = self.stats.opt_refused_code_len.saturating_add(1);
            }
            Some(crate::jit::opt::OptRefusalReason::TooManyRegs) => {
                self.stats.opt_refused_reg_count =
                    self.stats.opt_refused_reg_count.saturating_add(1);
            }
            Some(
                crate::jit::opt::OptRefusalReason::LowerFailed
                | crate::jit::opt::OptRefusalReason::VerifyFailed
                | crate::jit::opt::OptRefusalReason::GeneralForm { .. },
            ) => {
                self.stats.opt_refused_other = self.stats.opt_refused_other.saturating_add(1);
            }
            None => {}
        }
    }

    #[cfg(feature = "jit")]
    fn record_proto_opt_refusal(
        &mut self,
        proto_id: u32,
        reason: Option<crate::jit::opt::OptRefusalReason>,
    ) {
        if !self.jit_stats_enabled {
            return;
        }
        let Some(refusal) = reason else {
            return;
        };
        self.opt_refusals.entry(proto_id).or_insert(refusal);
    }

    #[cfg(feature = "jit")]
    fn enqueue_bg_compile_inner(
        &mut self,
        kind: crate::jit::bg::BgJobKind,
        priority: u8,
        optimize: bool,
        extra_boxed: Vec<u16>,
        requeued: bool,
    ) {
        let main_pid = kind.proto_id();
        let proto_gen = self.proto_gen(main_pid);
        let key = (kind.clone(), optimize, proto_gen);
        // Do not enqueue a duplicate job or a lower-tier job when Tier-2 is already pending.
        if self.pending_bg_jobs.contains(&key)
            || (!optimize
                && self
                    .pending_bg_jobs
                    .contains(&(kind.clone(), true, proto_gen)))
        {
            self.set_bg_pending(&kind, true);
            return;
        }
        if self.bg_in_flight >= crate::jit::bg::MAX_BG_IN_FLIGHT_PER_REALM {
            return;
        }
        if self.jit_compiler.is_none() {
            return;
        }
        let Some((main_op_count, ic_epoch)) = self
            .protos
            .get(main_pid as usize)
            .filter(|p| !p.is_dead())
            .map(|p| (p.code.len(), p.ic_epoch))
        else {
            return;
        };
        // Avoid burning compile-thread CPU on a job installed code already beats.
        if self.should_skip_bg_compile(&kind, optimize, ic_epoch) {
            self.cancel_bg_job_for_kind(&kind);
            return;
        }
        let estimate = self.estimate_cranelift_code_bytes(main_op_count);
        let reserved = self.bg_pending_estimated_bytes.saturating_add(estimate);
        if !self.check_jit_code_room(reserved) {
            self.cancel_bg_job_for_kind(&kind);
            self.mark_bg_kind_no_room(&kind);
            return;
        }
        self.ensure_proto_ics_fresh(main_pid);
        self.ensure_proto_const_strs(main_pid);
        let Some(main_proto) = self.protos.get(main_pid as usize) else {
            return;
        };
        const MAX_BG_CALLEE_DEPTH: u8 = 3;
        const MAX_BG_CALLEE_SNAPSHOTS: usize = 16;
        let main_live_proto_ics_base = Self::proto_live_ics_base(main_proto);
        let main_live_proto_ics_len = main_proto.live_proto_ics.len();
        let main = main_proto.snapshot_for_bg_jit();
        let mut worklist: Vec<(u32, u8)> = Vec::new();
        Self::collect_direct_callee_protos(
            &main,
            &main_proto.live_proto_ics,
            &self.heap,
            0,
            &mut worklist,
        );
        let mut callees: crate::fxhash::FxHashMap<
            u32,
            (
                crate::bytecode::FunctionProto,
                u32,
                usize,
                usize,
                Vec<crate::jit::cranelift::GlobalIcSnapshot>,
            ),
        > = crate::fxhash::FxHashMap::default();
        let mut head = 0usize;
        while head < worklist.len() && callees.len() < MAX_BG_CALLEE_SNAPSHOTS {
            let (pid, depth) = worklist[head];
            head += 1;
            if pid == main_pid || callees.contains_key(&pid) {
                continue;
            }
            self.ensure_proto_ics_fresh(pid);
            self.ensure_proto_const_strs(pid);
            let Some(cp) = self.protos.get(pid as usize).filter(|p| !p.is_dead()) else {
                continue;
            };
            let snap = cp.snapshot_for_bg_jit();
            let live_base = Self::proto_live_ics_base(cp);
            let live_len = cp.live_proto_ics.len();
            let global_ics = self
                .proto_global_ic
                .get(pid as usize)
                .map(|row| {
                    row.iter()
                        .map(crate::jit::cranelift::GlobalIcSnapshot::from_slot)
                        .collect()
                })
                .unwrap_or_default();
            if depth < MAX_BG_CALLEE_DEPTH {
                Self::collect_direct_callee_protos(
                    &snap,
                    &cp.live_proto_ics,
                    &self.heap,
                    depth,
                    &mut worklist,
                );
            }
            callees.insert(
                pid,
                (snap, self.proto_gen(pid), live_base, live_len, global_ics),
            );
        }
        let mut handles = Vec::new();
        main.collect_ic_handles(&mut handles);
        for (cp, _, _, _, _) in callees.values() {
            cp.collect_ic_handles(&mut handles);
        }
        let job_id = if handles.is_empty() {
            0
        } else {
            let id = self.next_bg_job_id;
            self.next_bg_job_id = self.next_bg_job_id.wrapping_add(1).max(1);
            id
        };
        let job_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (deopted_pcs, index_feedback) = self
            .jit_table
            .get(main_pid as usize)
            .and_then(Option::as_ref)
            .map(|e| (e.deopted_pcs.clone(), e.index_feedback.clone()))
            .unwrap_or_default();
        let allow_opt = match &kind {
            crate::jit::bg::BgJobKind::WholeFn { proto_id } => self
                .jit_table
                .get(*proto_id as usize)
                .and_then(Option::as_ref)
                .is_none_or(|e| !e.opt_disabled),
            crate::jit::bg::BgJobKind::Osr {
                proto_id,
                entry_pc,
                boxed_key,
            } => match boxed_key {
                Some(boxed) => self
                    .osr_boxed_cache
                    .get(&(*proto_id, *entry_pc, boxed.clone()))
                    .is_none_or(|e| !e.opt_disabled),
                None => self
                    .osr_unboxed_cache
                    .get(&(*proto_id, *entry_pc))
                    .is_none_or(|e| !e.opt_disabled),
            },
        };
        let job = crate::jit::bg::BgCompileJob {
            realm_id: self.realm_id,
            cancel: std::sync::Arc::clone(&self.bg_cancel),
            job_cancel: std::sync::Arc::clone(&job_cancel),
            has_completed: std::sync::Arc::clone(&self.bg_has_completed),
            completed_tx: std::sync::Arc::clone(&self.bg_completed),
            kind,
            priority,
            optimize,
            allow_opt,
            proto_gen,
            main,
            main_live_proto_ics_base,
            main_live_proto_ics_len,
            callees,
            extra_boxed: extra_boxed.into_boxed_slice(),
            deopted_pcs,
            index_feedback,
            scalar_repl_guard: self.scalar_repl_guard(),
            string_proto_guard: self
                .string_proto_cell()
                .map(crate::vm::ValidityCellGuard::capture),
            job_id,
            ic_epoch,
            object_proto_clean: self.is_virtual_alloc_proto_clean(),
            has_fuel_limit: self.fuel < (u64::MAX / 2),
            requeued,
        };
        if crate::jit::bg::enqueue(job) {
            if !handles.is_empty() {
                self.bg_job_roots.insert(job_id, handles);
            }
            self.set_bg_pending(&key.0, true);
            self.set_bg_cancel_token(&key.0, job_cancel);
            if let crate::jit::bg::BgJobKind::WholeFn { proto_id } = key.0 {
                self.update_direct_call_target(proto_id);
            }
            self.pending_bg_jobs.insert(key.clone());
            self.bg_pending_estimates.insert(key, estimate);
            self.bg_pending_estimated_bytes =
                self.bg_pending_estimated_bytes.saturating_add(estimate);
            self.bg_in_flight = self.bg_in_flight.saturating_add(1);
        }
    }

    #[cfg(feature = "jit")]
    fn drain_bg_compilations(&mut self) {
        let results = {
            let mut g = self.bg_completed.lock().unwrap_or_else(|e| e.into_inner());
            self.bg_has_completed
                .store(false, std::sync::atomic::Ordering::Release);
            if g.is_empty() {
                return;
            }
            std::mem::take(&mut *g)
        };
        for res in results {
            if res.job_id != 0 {
                let _pinned = self.bg_job_roots.remove(&res.job_id);
            }
            let key = (res.kind.clone(), res.optimize, res.proto_gen);
            self.pending_bg_jobs.remove(&key);
            if let Some(est) = self.bg_pending_estimates.remove(&key) {
                self.bg_pending_estimated_bytes =
                    self.bg_pending_estimated_bytes.saturating_sub(est);
            }
            self.bg_in_flight = self.bg_in_flight.saturating_sub(1);
            self.stats.jit_bg_compile_ns =
                self.stats.jit_bg_compile_ns.saturating_add(res.compile_ns);
            self.stats.jit_cranelift_compile_ns = self
                .stats
                .jit_cranelift_compile_ns
                .saturating_add(res.compile_ns);
            let pid = res.kind.proto_id();
            if self.proto_gen(pid) != res.proto_gen {
                self.stats.jit_bg_discard_fn_replaced += 1;
                self.stats.jit_bg_discarded += 1;
                continue;
            }
            self.set_bg_pending(&res.kind, false);
            let rearm_countdown = |protos: &mut [crate::bytecode::FunctionProto], pid: u32| {
                if let Some(p) = protos.get_mut(pid as usize) {
                    p.compile_countdown = 1;
                }
            };
            if res.evicted {
                self.stats.jit_bg_evicted += 1;
                self.stats.jit_bg_discard_evicted += 1;
                self.stats.jit_bg_discarded += 1;
                rearm_countdown(&mut self.protos, pid);
                continue;
            }
            if res.job_id != 0 && self.bg_dead_job_ids.remove(&res.job_id) {
                self.stats.jit_bg_discard_cell_changed += 1;
                self.stats.jit_bg_discarded += 1;
                rearm_countdown(&mut self.protos, pid);
                continue;
            }
            if res.panicked {
                self.stats.jit_compile_panics = self.stats.jit_compile_panics.saturating_add(1);
                self.stats.jit_compile_failures = self.stats.jit_compile_failures.saturating_add(1);
                self.stats.jit_bg_discard_unsupported =
                    self.stats.jit_bg_discard_unsupported.saturating_add(1);
                self.stats.jit_bg_discarded = self.stats.jit_bg_discarded.saturating_add(1);
                match res.kind {
                    crate::jit::bg::BgJobKind::WholeFn { proto_id } => {
                        let idx = proto_id as usize;
                        if self.jit_table.len() <= idx {
                            self.jit_table.resize_with(idx + 1, || None);
                        }
                        if let Some(slot) = self.jit_table.get_mut(idx) {
                            if let Some(entry) = slot.as_mut() {
                                if res.optimize {
                                    entry.optimized = true;
                                    entry.opt_disabled = true;
                                }
                                entry.recompile_count = u8::MAX;
                                if entry.compiled.is_none() {
                                    entry.disabled = true;
                                }
                                entry.compiled_ic_epoch = entry.compiled_ic_epoch.max(res.ic_epoch);
                            } else {
                                *slot = Some(JitTableEntry {
                                    compiled: None,
                                    tier: if res.optimize {
                                        JitCodeTier::CraneliftSpeed
                                    } else {
                                        JitCodeTier::CraneliftFast
                                    },
                                    deopt_count: 0,
                                    disabled: true,
                                    compiled_ic_epoch: res.ic_epoch,
                                    recompile_count: u8::MAX,
                                    optimized: res.optimize,
                                    fast_execs: 0,
                                    bg_pending: false,
                                    bg_cancel: None,
                                    eviction_count: 0,
                                    used: false,
                                    last_used_epoch: 0,
                                    evicted_in_cleanup_epoch: None,
                                    no_room_cleanup_epoch: None,
                                    baseline_unsupported: false,
                                    deopted_pcs: crate::fxhash::FxHashSet::default(),
                                    index_feedback: crate::fxhash::FxHashMap::default(),
                                    opt_disabled: res.optimize,
                                    opt_deopt_count: 0,
                                });
                            }
                        }
                    }
                    crate::jit::bg::BgJobKind::Osr {
                        proto_id,
                        entry_pc,
                        boxed_key,
                    } => {
                        if let Some(boxed) = boxed_key {
                            let okey = (proto_id, entry_pc, boxed);
                            if let Some(entry) = self.osr_boxed_cache.get_mut(&okey) {
                                if res.optimize {
                                    entry.optimized = true;
                                    entry.opt_disabled = true;
                                }
                                entry.recompile_count = u8::MAX;
                                if entry.compiled.is_none() {
                                    entry.disabled = true;
                                }
                                entry.compiled_ic_epoch = entry.compiled_ic_epoch.max(res.ic_epoch);
                            } else if self.osr_unboxed_cache.len() + self.osr_boxed_cache.len()
                                < MAX_OSR_CACHE_ENTRIES
                            {
                                self.osr_boxed_cache.insert(
                                    okey,
                                    OsrCacheEntry {
                                        compiled: None,
                                        deopt_count: 0,
                                        disabled: true,
                                        compiled_ic_epoch: res.ic_epoch,
                                        recompile_count: u8::MAX,
                                        optimized: res.optimize,
                                        fast_execs: 0,
                                        bg_pending: false,
                                        bg_cancel: None,
                                        eviction_count: 0,
                                        used: false,
                                        last_used_epoch: 0,
                                        evicted_in_cleanup_epoch: None,
                                        no_room_cleanup_epoch: None,
                                        opt_disabled: res.optimize,
                                        opt_deopt_count: 0,
                                        tier_up_disabled: true,
                                    },
                                );
                            }
                        } else {
                            let okey = (proto_id, entry_pc);
                            if let Some(entry) = self.osr_unboxed_cache.get_mut(&okey) {
                                if res.optimize {
                                    entry.optimized = true;
                                    entry.opt_disabled = true;
                                }
                                entry.recompile_count = u8::MAX;
                                if entry.compiled.is_none() {
                                    entry.disabled = true;
                                }
                                entry.compiled_ic_epoch = entry.compiled_ic_epoch.max(res.ic_epoch);
                            } else if self.osr_unboxed_cache.len() + self.osr_boxed_cache.len()
                                < MAX_OSR_CACHE_ENTRIES
                            {
                                self.osr_unboxed_cache.insert(
                                    okey,
                                    OsrCacheEntry {
                                        compiled: None,
                                        deopt_count: 0,
                                        disabled: true,
                                        compiled_ic_epoch: res.ic_epoch,
                                        recompile_count: u8::MAX,
                                        optimized: res.optimize,
                                        fast_execs: 0,
                                        bg_pending: false,
                                        bg_cancel: None,
                                        eviction_count: 0,
                                        used: false,
                                        last_used_epoch: 0,
                                        evicted_in_cleanup_epoch: None,
                                        no_room_cleanup_epoch: None,
                                        opt_disabled: res.optimize,
                                        opt_deopt_count: 0,
                                        tier_up_disabled: true,
                                    },
                                );
                            }
                        }
                    }
                }
                continue;
            }
            if res.validity_cells.iter().any(|g| !g.is_valid())
                || res.object_proto_clean != self.is_virtual_alloc_proto_clean()
            {
                self.stats.jit_bg_discard_cell_changed += 1;
                self.stats.jit_bg_discarded += 1;
                // Requeue once with fresh data without marking the entry optimized.
                // Continuous prototype mutations stop after the single retry.
                if !res.requeued {
                    let current_ic_epoch = self
                        .protos
                        .get(pid as usize)
                        .filter(|p| !p.is_dead())
                        .map(|p| p.ic_epoch);
                    if let Some(ic_epoch) = current_ic_epoch
                        && !self.should_skip_bg_compile(&res.kind, res.optimize, ic_epoch)
                    {
                        let (priority, mut extra_boxed) = match &res.kind {
                            crate::jit::bg::BgJobKind::WholeFn { .. } => {
                                (u8::from(res.optimize), Vec::new())
                            }
                            crate::jit::bg::BgJobKind::Osr { boxed_key, .. } => {
                                (2, boxed_key.as_ref().map_or_else(Vec::new, |b| b.to_vec()))
                            }
                        };
                        extra_boxed.extend(self.collect_captured_local_regs(pid));
                        self.enqueue_bg_compile_inner(
                            res.kind,
                            priority,
                            res.optimize,
                            extra_boxed,
                            true,
                        );
                    }
                } else {
                    match &res.kind {
                        crate::jit::bg::BgJobKind::WholeFn { proto_id } => {
                            if let Some(Some(entry)) = self.jit_table.get_mut(*proto_id as usize) {
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                            }
                        }
                        crate::jit::bg::BgJobKind::Osr {
                            proto_id,
                            entry_pc,
                            boxed_key,
                        } => {
                            let entry = match boxed_key {
                                Some(boxed) => self.osr_boxed_cache.get_mut(&(
                                    *proto_id,
                                    *entry_pc,
                                    boxed.clone(),
                                )),
                                None => self.osr_unboxed_cache.get_mut(&(*proto_id, *entry_pc)),
                            };
                            if let Some(entry) = entry {
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                            }
                        }
                    }
                }
                continue;
            }
            let Some((param_count, reg_count, live_base)) = self
                .protos
                .get(pid as usize)
                .filter(|p| !p.is_dead())
                .map(|p| {
                    (
                        p.param_count as usize,
                        p.reg_count as usize,
                        Self::proto_live_ics_base(p),
                    )
                })
            else {
                self.stats.jit_bg_discard_fn_replaced += 1;
                self.stats.jit_bg_discarded += 1;
                continue;
            };
            if live_base != res.main_live_proto_ics_base {
                self.stats.jit_bg_discard_ic_base_moved += 1;
                self.stats.jit_bg_discarded += 1;
                rearm_countdown(&mut self.protos, pid);
                continue;
            }
            let callees_valid = res.callee_live_bases.iter().all(|&(cid, cgen, cbase)| {
                self.proto_gen(cid) == cgen
                    && self
                        .protos
                        .get(cid as usize)
                        .is_some_and(|cp| !cp.is_dead() && Self::proto_live_ics_base(cp) == cbase)
            });
            let embedded_valid = res
                .embedded_proto_ids
                .iter()
                .all(|&epid| self.protos.get(epid as usize).is_some_and(|p| !p.is_dead()));
            if !callees_valid || !embedded_valid {
                self.stats.jit_bg_discard_callee_changed += 1;
                self.stats.jit_bg_discarded += 1;
                rearm_countdown(&mut self.protos, pid);
                continue;
            }
            // Reject stale/disabled/downgrading results before allocating into code_arena.
            if self.should_skip_bg_compile(&res.kind, res.optimize, res.ic_epoch) {
                self.cancel_bg_job_for_kind(&res.kind);
                self.stats.jit_bg_discard_superseded += 1;
                self.stats.jit_bg_discarded += 1;
                rearm_countdown(&mut self.protos, pid);
                continue;
            }
            self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(res.compile_ns);
            let slot_count = match res.kind {
                crate::jit::bg::BgJobKind::WholeFn { .. } => param_count,
                crate::jit::bg::BgJobKind::Osr { .. } => reg_count,
            };
            let install_outcome = match res.compiled {
                Some((code_bytes, boxed_regs, deopt_sites)) => {
                    if self.code_cache_full || !self.code_arena.has_room(code_bytes.len()) {
                        crate::jit::CompileOutcome::NoRoom
                    } else {
                        crate::jit::CompiledNativeFn::from_bytes_with_deopt_checked(
                            &code_bytes,
                            slot_count,
                            boxed_regs,
                            deopt_sites,
                            Some(&mut self.code_arena),
                        )
                        .map(|f| {
                            let f = if let Some(fbytes) = &res.fast_code_bytes
                                && self.code_arena.has_room(fbytes.len())
                                && let Ok(fmem) = self.code_arena.alloc_checked(fbytes, slot_count)
                            {
                                f.with_fast_entry(Some(fmem), fbytes.len())
                            } else {
                                f
                            };
                            std::sync::Arc::new(
                                f.with_proto_id(pid)
                                    .with_call_sites(res.call_sites, res.inline_call_chains)
                                    .with_fast_call_sites(res.fast_call_sites)
                                    .with_embedded_proto_ids(res.embedded_proto_ids)
                                    .with_validity_cells(
                                        res.validity_cells.into_iter().map(|g| g.cell).collect(),
                                    )
                                    .with_inline_stats(res.inline_stats),
                            )
                        })
                    }
                }
                None => crate::jit::CompileOutcome::Unsupported,
            };
            let installed = match install_outcome {
                crate::jit::CompileOutcome::Compiled(f) => Some(f),
                crate::jit::CompileOutcome::NoRoom => {
                    self.cancel_bg_job_for_kind(&res.kind);
                    self.note_jit_no_room();
                    self.mark_bg_kind_no_room(&res.kind);
                    self.stats.jit_bg_discard_no_room += 1;
                    self.stats.jit_bg_discarded += 1;
                    continue;
                }
                crate::jit::CompileOutcome::Unsupported => None,
            };
            if let Some(f) = &installed {
                self.record_inline_stats(res.inline_stats);
                let op_count = self.protos.get(pid as usize).map_or(0, |p| p.code.len());
                let code_size = f.code_size();
                self.record_cranelift_code_size(op_count, code_size);
                self.record_cranelift_compile_cost(code_size, res.compile_ns);
                let is_osr = matches!(res.kind, crate::jit::bg::BgJobKind::Osr { .. });
                let tier = match (is_osr, res.optimize) {
                    (false, false) => "cl-fast",
                    (false, true) => "cl-speed",
                    (true, false) => "osr-fast",
                    (true, true) => "osr-speed",
                };
                let name = self
                    .protos
                    .get(pid as usize)
                    .and_then(|p| p.name.as_deref());
                f.note_perf_map(name, pid, tier);
            }
            if installed.is_some() {
                self.heap.enable_fast_meta();
                self.stats.native_jit_compilations += 1;
                self.stats.jit_bg_installed += 1;
                if res.optimize {
                    self.stats.jit_tier2_compiles += 1;
                    let compile_us = res.compile_ns / 1_000;
                    if res.inline_stats.used_opt {
                        self.stats.opt_compiles += 1;
                        self.stats.opt_compile_us =
                            self.stats.opt_compile_us.saturating_add(compile_us);
                    } else {
                        self.stats.legacy_tier2_compiles += 1;
                        self.stats.legacy_tier2_compile_us = self
                            .stats
                            .legacy_tier2_compile_us
                            .saturating_add(compile_us);
                    }
                } else {
                    self.stats.jit_tier1_compiles += 1;
                }
            } else {
                self.record_opt_refusal(res.inline_stats.opt_refusal);
                self.stats.jit_compile_failures += 1;
                self.stats.jit_bg_discard_unsupported += 1;
                self.stats.jit_bg_discarded += 1;
            }
            match res.kind {
                crate::jit::bg::BgJobKind::WholeFn { proto_id } => {
                    let idx = proto_id as usize;
                    if self.jit_table.len() <= idx {
                        self.jit_table.resize_with(idx + 1, || None);
                    }
                    let mut bg_installed_stats = None;
                    if let Some(slot) = self.jit_table.get_mut(idx) {
                        let new_tier = if res.optimize {
                            JitCodeTier::CraneliftSpeed
                        } else {
                            JitCodeTier::CraneliftFast
                        };
                        let jit_active = self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                        if let Some(entry) = slot.as_mut() {
                            let failed = installed.is_none();
                            // First install or initial upgrade to Tier-2 must not consume the
                            // IC-driven Tier-2 recompile budget (which is 1 for large functions).
                            let is_first_install =
                                entry.compiled.is_none() || (res.optimize && !entry.optimized);
                            if let Some(new_fn) = installed {
                                let new_bytes = new_fn.code_size();
                                let replace_reason = if res.optimize && !entry.optimized {
                                    crate::vm::ReplaceReason::Tier2Upgrade
                                } else if res.optimize {
                                    crate::vm::ReplaceReason::Invalidation
                                } else {
                                    crate::vm::ReplaceReason::Superseded
                                };
                                let kind = if res.optimize {
                                    crate::vm::CompiledCodeKind::Tier2
                                } else {
                                    crate::vm::CompiledCodeKind::Tier1
                                };
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    Some(new_fn),
                                    jit_active,
                                    &mut self.jit_retired_code,
                                );
                                self.jit_code_ranges.borrow_mut().invalidate();
                                entry.tier = new_tier;
                                entry.last_used_epoch = self.code_age_epoch;
                                entry.no_room_cleanup_epoch = None;
                                if res.optimize {
                                    entry.used = false;
                                }
                                if self.jit_stats_enabled {
                                    bg_installed_stats = Some((kind, new_bytes, replace_reason));
                                }
                            }
                            if res.optimize {
                                entry.optimized = true;
                                if res.inline_stats.used_opt {
                                    if self.jit_stats_enabled {
                                        self.opt_refusals.remove(&proto_id);
                                    }
                                } else if let Some(refusal) = res.inline_stats.opt_refusal {
                                    entry.opt_disabled = true;
                                    if self.jit_stats_enabled {
                                        self.opt_refusals.entry(proto_id).or_insert(refusal);
                                    }
                                }
                            }
                            if failed {
                                entry.recompile_count = u8::MAX;
                                if entry.compiled.is_none() {
                                    entry.disabled = true;
                                }
                            } else if !is_first_install {
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                            }
                            entry.compiled_ic_epoch = entry.compiled_ic_epoch.max(res.ic_epoch);
                        } else {
                            let disabled = installed.is_none();
                            let last_used_epoch = if installed.is_some() {
                                self.code_age_epoch
                            } else {
                                0
                            };
                            let installed_bytes = installed.as_ref().map(|f| f.code_size());
                            *slot = Some(JitTableEntry {
                                compiled: installed,
                                tier: new_tier,
                                deopt_count: 0,
                                disabled,
                                compiled_ic_epoch: res.ic_epoch,
                                recompile_count: 0,
                                optimized: res.optimize,
                                fast_execs: 0,
                                bg_pending: false,
                                bg_cancel: None,
                                eviction_count: 0,
                                used: true,
                                last_used_epoch,
                                evicted_in_cleanup_epoch: None,
                                no_room_cleanup_epoch: None,
                                baseline_unsupported: false,
                                deopted_pcs: crate::fxhash::FxHashSet::default(),
                                index_feedback: crate::fxhash::FxHashMap::default(),
                                opt_disabled: res.optimize
                                    && !res.inline_stats.used_opt
                                    && res.inline_stats.opt_refusal.is_some(),
                                opt_deopt_count: 0,
                            });
                            if self.jit_stats_enabled && res.optimize {
                                if res.inline_stats.used_opt {
                                    self.opt_refusals.remove(&proto_id);
                                } else if let Some(refusal) = res.inline_stats.opt_refusal {
                                    self.opt_refusals.entry(proto_id).or_insert(refusal);
                                }
                            }
                            if self.jit_stats_enabled
                                && let Some(new_bytes) = installed_bytes
                            {
                                let kind = if res.optimize {
                                    crate::vm::CompiledCodeKind::Tier2
                                } else {
                                    crate::vm::CompiledCodeKind::Tier1
                                };
                                bg_installed_stats =
                                    Some((kind, new_bytes, crate::vm::ReplaceReason::Superseded));
                            }
                        }
                    }
                    if let Some((kind, new_bytes, replace_reason)) = bg_installed_stats {
                        self.record_jit_compile_install(
                            proto_id,
                            kind,
                            res.compile_ns,
                            new_bytes,
                            replace_reason,
                        );
                    }
                    self.update_direct_call_target(proto_id);
                    if res.optimize
                        && res.inline_stats.refused_no_feedback > 0
                        && let Some(cur_ic_epoch) =
                            self.protos.get(pid as usize).map(|p| p.ic_epoch)
                        && cur_ic_epoch != res.ic_epoch
                        && self
                            .jit_table
                            .get(pid as usize)
                            .and_then(|s| s.as_ref())
                            .is_some_and(|e| e.recompile_count == 0 && !e.disabled)
                    {
                        self.maybe_compile_native_jit(proto_id);
                    }
                }
                crate::jit::bg::BgJobKind::Osr {
                    proto_id,
                    entry_pc,
                    boxed_key,
                } => {
                    if let Some(boxed) = boxed_key {
                        let okey = (proto_id, entry_pc, boxed);
                        let jit_active = self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                        if let Some(entry) = self.osr_boxed_cache.get_mut(&okey) {
                            let failed = installed.is_none();
                            let is_first_install =
                                entry.compiled.is_none() || (res.optimize && !entry.optimized);
                            if let Some(new_fn) = installed {
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    Some(new_fn),
                                    jit_active,
                                    &mut self.jit_retired_code,
                                );
                                self.jit_code_ranges.borrow_mut().invalidate();
                                if res.optimize {
                                    entry.used = false;
                                }
                                entry.last_used_epoch = self.code_age_epoch;
                                entry.no_room_cleanup_epoch = None;
                            }
                            if res.optimize {
                                entry.optimized = true;
                                if !res.inline_stats.used_opt
                                    && res.inline_stats.opt_refusal.is_some()
                                {
                                    entry.opt_disabled = true;
                                }
                            }
                            if failed {
                                entry.recompile_count = u8::MAX;
                                if entry.compiled.is_none() {
                                    entry.disabled = true;
                                }
                            } else if !is_first_install {
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                            }
                            entry.compiled_ic_epoch = res.ic_epoch;
                        } else if self.osr_unboxed_cache.len() + self.osr_boxed_cache.len()
                            < MAX_OSR_CACHE_ENTRIES
                        {
                            let disabled = installed.is_none();
                            let last_used_epoch = if installed.is_some() {
                                self.code_age_epoch
                            } else {
                                0
                            };
                            self.osr_boxed_cache.insert(
                                okey,
                                OsrCacheEntry {
                                    compiled: installed,
                                    deopt_count: 0,
                                    disabled,
                                    compiled_ic_epoch: res.ic_epoch,
                                    recompile_count: 0,
                                    optimized: res.optimize,
                                    fast_execs: 0,
                                    bg_pending: false,
                                    bg_cancel: None,
                                    eviction_count: 0,
                                    used: true,
                                    last_used_epoch,
                                    evicted_in_cleanup_epoch: None,
                                    no_room_cleanup_epoch: None,
                                    opt_disabled: res.optimize
                                        && !res.inline_stats.used_opt
                                        && res.inline_stats.opt_refusal.is_some(),
                                    opt_deopt_count: 0,
                                    tier_up_disabled: false,
                                },
                            );
                        }
                    } else {
                        let okey = (proto_id, entry_pc);
                        let jit_active = self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                        if let Some(entry) = self.osr_unboxed_cache.get_mut(&okey) {
                            let failed = installed.is_none();
                            let is_first_install =
                                entry.compiled.is_none() || (res.optimize && !entry.optimized);
                            if let Some(new_fn) = installed {
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    Some(new_fn),
                                    jit_active,
                                    &mut self.jit_retired_code,
                                );
                                self.jit_code_ranges.borrow_mut().invalidate();
                                if res.optimize {
                                    entry.used = false;
                                }
                                entry.last_used_epoch = self.code_age_epoch;
                                entry.no_room_cleanup_epoch = None;
                            }
                            if res.optimize {
                                entry.optimized = true;
                                if !res.inline_stats.used_opt
                                    && res.inline_stats.opt_refusal.is_some()
                                {
                                    entry.opt_disabled = true;
                                }
                            }
                            if failed {
                                entry.recompile_count = u8::MAX;
                                if entry.compiled.is_none() {
                                    entry.disabled = true;
                                }
                            } else if !is_first_install {
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                            }
                            entry.compiled_ic_epoch = res.ic_epoch;
                        } else if self.osr_unboxed_cache.len() + self.osr_boxed_cache.len()
                            < MAX_OSR_CACHE_ENTRIES
                        {
                            let disabled = installed.is_none();
                            let last_used_epoch = if installed.is_some() {
                                self.code_age_epoch
                            } else {
                                0
                            };
                            self.osr_unboxed_cache.insert(
                                okey,
                                OsrCacheEntry {
                                    compiled: installed,
                                    deopt_count: 0,
                                    disabled,
                                    compiled_ic_epoch: res.ic_epoch,
                                    recompile_count: 0,
                                    optimized: res.optimize,
                                    fast_execs: 0,
                                    bg_pending: false,
                                    bg_cancel: None,
                                    eviction_count: 0,
                                    used: true,
                                    last_used_epoch,
                                    evicted_in_cleanup_epoch: None,
                                    no_room_cleanup_epoch: None,
                                    opt_disabled: res.optimize
                                        && !res.inline_stats.used_opt
                                        && res.inline_stats.opt_refusal.is_some(),
                                    opt_deopt_count: 0,
                                    tier_up_disabled: false,
                                },
                            );
                        }
                    }
                    if res.optimize
                        && !res.inline_stats.used_opt
                        && res.inline_stats.opt_refusal.is_some()
                    {
                        self.record_proto_opt_refusal(proto_id, res.inline_stats.opt_refusal);
                    }
                }
            }
        }
    }

    #[cfg(feature = "jit")]
    pub(super) fn try_exec_osr(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        target: u32,
    ) -> OsrOutcome {
        if self.jit_compiler.is_none() {
            return OsrOutcome::Skip;
        }
        if !self.sync_jit {
            self.poll_bg_compilations();
        }
        if let Some(Some(e)) = self.jit_table.get(proto_id as usize)
            && e.compiled.is_none()
            && (e.disabled || e.bg_pending)
        {
            if e.disabled {
                self.record_jit_osr_event(proto_id, target, "proto_disabled");
            }
            return OsrOutcome::Skip;
        }
        if self.frames.get(frame_idx).is_none() {
            return OsrOutcome::Skip;
        };
        let boxed_key: Option<Box<[u16]>> = None;
        let Some((proto_ic_epoch, is_large_fn, code_len)) =
            self.protos.get(proto_id as usize).map(|p| {
                (
                    p.ic_epoch,
                    p.code.len() > 512 || p.reg_count > 64,
                    p.code.len(),
                )
            })
        else {
            return OsrOutcome::Skip;
        };
        let max_recompiles = if is_large_fn || code_len > 256 {
            1
        } else if code_len > 200 {
            2
        } else {
            MAX_JIT_RECOMPILES
        };
        let scalar_repl_guard = self.scalar_repl_guard();
        let string_proto_guard = self
            .string_proto_cell()
            .map(crate::vm::ValidityCellGuard::capture);
        let virtual_alloc_clean = self.is_virtual_alloc_proto_clean();
        const BASELINE_OSR_TIER_UP_SLICE: u64 = 2_048;
        let osr_tier_up_threshold = if is_large_fn && self.sync_jit { 8 } else { 1 };
        let (compiled, is_unopt_osr, is_tier_up_disabled) = if let Some(boxed) = &boxed_key {
            let key = (proto_id, target, boxed.clone());
            if self
                .osr_boxed_cache
                .get(&key)
                .is_some_and(|e| self.is_eviction_blocked(e.evicted_in_cleanup_epoch))
            {
                return OsrOutcome::Skip;
            }
            let no_room_this_epoch = self.is_proto_no_room(proto_id)
                || self
                    .osr_boxed_cache
                    .get(&key)
                    .is_some_and(|e| e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch));
            if no_room_this_epoch {
                self.poll_code_reclaim_timer();
            }
            let needs_tier_up = !no_room_this_epoch
                && self.osr_boxed_cache.get(&key).is_some_and(|entry| {
                    !entry.disabled
                        && !entry.tier_up_disabled
                        && !entry.bg_pending
                        && entry.compiled.is_some()
                        && !entry.optimized
                        && entry.fast_execs >= osr_tier_up_threshold
                });
            let needs_recompile = !no_room_this_epoch
                && self.osr_boxed_cache.get(&key).is_some_and(|entry| {
                    !entry.disabled
                        && !entry.bg_pending
                        && entry.compiled.is_some()
                        && entry.compiled_ic_epoch != proto_ic_epoch
                        && entry.recompile_count < max_recompiles
                });
            let baseline_enabled =
                self.baseline_threshold > 0 && self.baseline_threshold < u32::MAX;
            let needs_baseline_respec = !no_room_this_epoch
                && !self.sync_jit
                && baseline_enabled
                && self.osr_boxed_cache.get(&key).is_some_and(|entry| {
                    !entry.disabled
                        && entry.compiled.is_some()
                        && !entry.optimized
                        && entry.compiled_ic_epoch != proto_ic_epoch
                        && entry.recompile_count < 2
                });
            if needs_baseline_respec {
                let op_count = self
                    .protos
                    .get(proto_id as usize)
                    .map_or(0, |p| p.code.len());
                let estimate = self.estimate_baseline_code_bytes(op_count);
                if !self.check_jit_code_room(estimate) {
                    self.mark_osr_boxed_no_room(&key);
                } else {
                    let mut osr_boxed = boxed.to_vec();
                    osr_boxed.extend(self.collect_captured_local_regs(proto_id));
                    self.ensure_proto_const_strs(proto_id);
                    let respec = match self.protos.get(proto_id as usize) {
                        Some(proto) => {
                            let t0 = std::time::Instant::now();
                            let outcome = crate::jit::baseline::compile_baseline_osr_checked(
                                proto,
                                target as usize,
                                &osr_boxed,
                                Some(&mut self.code_arena),
                            )
                            .map(std::sync::Arc::new);
                            if let crate::jit::CompileOutcome::Compiled(f) = &outcome {
                                f.note_perf_map(proto.name.as_deref(), proto_id, "baseline");
                            }
                            let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            self.stats.jit_compile_ns =
                                self.stats.jit_compile_ns.saturating_add(fg_ns);
                            self.stats.jit_fg_compile_ns =
                                self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                            outcome
                        }
                        None => crate::jit::CompileOutcome::Unsupported,
                    };
                    match respec {
                        crate::jit::CompileOutcome::Compiled(f) => {
                            self.record_baseline_code_size(op_count, f.code_size());
                            self.stats.native_jit_compilations += 1;
                            self.stats.jit_baseline_compiles += 1;
                            let jit_active = self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                            if let Some(entry) = self.osr_boxed_cache.get_mut(&key) {
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    Some(f),
                                    jit_active,
                                    &mut self.jit_retired_code,
                                );
                                self.jit_code_ranges.borrow_mut().invalidate();
                                entry.compiled_ic_epoch = proto_ic_epoch;
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                                entry.last_used_epoch = self.code_age_epoch;
                                entry.no_room_cleanup_epoch = None;
                            }
                        }
                        crate::jit::CompileOutcome::NoRoom => {
                            self.note_jit_no_room();
                            self.mark_osr_boxed_no_room(&key);
                        }
                        crate::jit::CompileOutcome::Unsupported => {
                            if crate::jit::baseline::compiler::take_last_baseline_panic() {
                                self.stats.jit_compile_panics =
                                    self.stats.jit_compile_panics.saturating_add(1);
                            }
                        }
                    }
                }
            }
            let boxed_needs_compile = !no_room_this_epoch
                && self.osr_boxed_cache.get(&key).is_none_or(|e| {
                    e.compiled.is_none()
                        && !e.disabled
                        && !e.bg_pending
                        && !self.is_eviction_blocked(e.evicted_in_cleanup_epoch)
                });
            if boxed_needs_compile {
                if !self.osr_boxed_cache.contains_key(&key)
                    && self.osr_unboxed_cache.len() + self.osr_boxed_cache.len()
                        >= MAX_OSR_CACHE_ENTRIES
                {
                    self.record_jit_osr_event(proto_id, target, "cache_full");
                    return OsrOutcome::Skip;
                }
                let op_count = self
                    .protos
                    .get(proto_id as usize)
                    .map_or(0, |p| p.code.len());
                let mut osr_boxed = boxed.to_vec();
                osr_boxed.extend(self.collect_captured_local_regs(proto_id));
                let baseline_enabled =
                    self.baseline_threshold > 0 && self.baseline_threshold < u32::MAX;
                let baseline_outcome = if !self.sync_jit && baseline_enabled {
                    let estimate = self.estimate_baseline_code_bytes(op_count);
                    if !self.check_jit_code_room(estimate) {
                        self.mark_osr_boxed_no_room(&key);
                        self.record_jit_osr_event(proto_id, target, "no_room");
                        return OsrOutcome::Skip;
                    }
                    self.ensure_proto_const_strs(proto_id);
                    match self.protos.get(proto_id as usize) {
                        Some(proto) => {
                            let t0 = std::time::Instant::now();
                            let outcome = crate::jit::baseline::compile_baseline_osr_checked(
                                proto,
                                target as usize,
                                &osr_boxed,
                                Some(&mut self.code_arena),
                            )
                            .map(std::sync::Arc::new);
                            if let crate::jit::CompileOutcome::Compiled(f) = &outcome {
                                f.note_perf_map(proto.name.as_deref(), proto_id, "baseline");
                            }
                            let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            self.stats.jit_compile_ns =
                                self.stats.jit_compile_ns.saturating_add(fg_ns);
                            self.stats.jit_fg_compile_ns =
                                self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                            outcome
                        }
                        None => crate::jit::CompileOutcome::Unsupported,
                    }
                } else {
                    crate::jit::CompileOutcome::Unsupported
                };
                match baseline_outcome {
                    crate::jit::CompileOutcome::Compiled(f) => {
                        self.record_baseline_code_size(op_count, f.code_size());
                        self.stats.native_jit_compilations += 1;
                        self.stats.jit_baseline_compiles += 1;
                        self.heap.enable_fast_meta();
                        let (
                            prev_deopt,
                            prev_recompile,
                            prev_evict,
                            prev_opt_disabled,
                            prev_opt_deopt_count,
                            prev_tier_up_disabled,
                        ) = self.osr_boxed_cache.get(&key).map_or(
                            (0, 0, 0, false, 0, false),
                            |e| {
                                (
                                    e.deopt_count,
                                    e.recompile_count,
                                    e.eviction_count,
                                    e.opt_disabled,
                                    e.opt_deopt_count,
                                    e.tier_up_disabled,
                                )
                            },
                        );
                        self.osr_boxed_cache.insert(
                            key.clone(),
                            OsrCacheEntry {
                                compiled: Some(f),
                                deopt_count: prev_deopt,
                                disabled: false,
                                compiled_ic_epoch: proto_ic_epoch,
                                recompile_count: prev_recompile,
                                optimized: false,
                                fast_execs: 0,
                                bg_pending: false,
                                bg_cancel: None,
                                eviction_count: prev_evict,
                                used: true,
                                last_used_epoch: self.code_age_epoch,
                                evicted_in_cleanup_epoch: None,
                                no_room_cleanup_epoch: None,
                                opt_disabled: prev_opt_disabled,
                                opt_deopt_count: prev_opt_deopt_count,
                                tier_up_disabled: prev_tier_up_disabled,
                            },
                        );
                        self.jit_code_ranges.borrow_mut().invalidate();
                    }
                    crate::jit::CompileOutcome::NoRoom => {
                        self.note_jit_no_room();
                        self.mark_osr_boxed_no_room(&key);
                        self.record_jit_osr_event(proto_id, target, "no_room");
                        return OsrOutcome::Skip;
                    }
                    crate::jit::CompileOutcome::Unsupported => {
                        if crate::jit::baseline::compiler::take_last_baseline_panic() {
                            self.stats.jit_compile_panics =
                                self.stats.jit_compile_panics.saturating_add(1);
                        }
                        if self
                            .osr_boxed_cache
                            .get(&key)
                            .is_some_and(|e| e.tier_up_disabled)
                        {
                            if let Some(entry) = self.osr_boxed_cache.get_mut(&key) {
                                entry.disabled = true;
                                entry.bg_pending = false;
                            }
                            self.record_jit_osr_event(proto_id, target, "unsupported");
                            return OsrOutcome::Skip;
                        }
                        if !self.sync_jit {
                            let kind = crate::jit::bg::BgJobKind::Osr {
                                proto_id,
                                entry_pc: target,
                                boxed_key: Some(boxed.clone()),
                            };
                            let proto_gen = self.proto_gen(proto_id);
                            if !self
                                .pending_bg_jobs
                                .contains(&(kind.clone(), false, proto_gen))
                            {
                                self.enqueue_bg_compile(kind, 2, false, osr_boxed);
                            }
                            return OsrOutcome::Skip;
                        }
                        let estimate = self.estimate_cranelift_code_bytes(op_count);
                        if !self.check_jit_code_room(estimate) {
                            self.mark_osr_boxed_no_room(&key);
                            return OsrOutcome::Skip;
                        }
                        self.ensure_proto_const_strs(proto_id);
                        let allow_opt = self
                            .osr_boxed_cache
                            .get(&key)
                            .is_none_or(|e| !e.opt_disabled);
                        let Some(compiler) = self.jit_compiler.as_mut() else {
                            return OsrOutcome::Skip;
                        };
                        let Some(proto) = self.protos.get(proto_id as usize) else {
                            return OsrOutcome::Skip;
                        };
                        let empty_deopted = crate::fxhash::FxHashSet::default();
                        let empty_index_fb = crate::fxhash::FxHashMap::default();
                        let (deopted_pcs, index_feedback) = self
                            .jit_table
                            .get(proto_id as usize)
                            .and_then(Option::as_ref)
                            .map_or((&empty_deopted, &empty_index_fb), |e| {
                                (&e.deopted_pcs, &e.index_feedback)
                            });
                        let t0 = std::time::Instant::now();
                        let outcome = compiler
                            .compile_osr_checked(
                                proto,
                                target,
                                &osr_boxed,
                                deopted_pcs,
                                index_feedback,
                                &self.protos,
                                &self.proto_global_ic,
                                &scalar_repl_guard,
                                string_proto_guard.as_ref(),
                                virtual_alloc_clean,
                                self.fuel < (u64::MAX / 2),
                                false,
                                allow_opt,
                                Some(&mut self.code_arena),
                            )
                            .map(std::sync::Arc::new);
                        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_compile_ns =
                            self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_cranelift_compile_ns =
                            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_cranelift_compiles =
                            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
                        let compiled = match outcome {
                            crate::jit::CompileOutcome::Compiled(f) => {
                                let code_size = f.code_size();
                                self.record_cranelift_code_size(op_count, code_size);
                                self.record_inline_stats(f.inline_stats());
                                self.stats.native_jit_compilations += 1;
                                self.stats.jit_tier1_compiles += 1;
                                if self.jit_stats_enabled {
                                    self.record_jit_osr_install(
                                        proto_id,
                                        target,
                                        Some(boxed.clone()),
                                        fg_ns,
                                        code_size,
                                        crate::vm::ReplaceReason::Superseded,
                                    );
                                }
                                Some(f)
                            }
                            crate::jit::CompileOutcome::NoRoom => {
                                self.note_jit_no_room();
                                self.mark_osr_boxed_no_room(&key);
                                return OsrOutcome::Skip;
                            }
                            crate::jit::CompileOutcome::Unsupported => {
                                if self
                                    .jit_compiler
                                    .as_ref()
                                    .is_some_and(|c| c.last_inline_stats().compile_panicked)
                                {
                                    self.stats.jit_compile_panics =
                                        self.stats.jit_compile_panics.saturating_add(1);
                                }
                                self.stats.jit_compile_failures += 1;
                                None
                            }
                        };
                        let disabled = compiled.is_none();
                        let last_used_epoch = if !disabled { self.code_age_epoch } else { 0 };
                        if disabled {
                            self.record_jit_osr_event(proto_id, target, "unsupported");
                        }
                        let (
                            prev_deopt,
                            prev_recompile,
                            prev_evict,
                            prev_opt_disabled,
                            prev_opt_deopt_count,
                            prev_tier_up_disabled,
                        ) = self.osr_boxed_cache.get(&key).map_or(
                            (0, 0, 0, false, 0, false),
                            |e| {
                                (
                                    e.deopt_count,
                                    e.recompile_count,
                                    e.eviction_count,
                                    e.opt_disabled,
                                    e.opt_deopt_count,
                                    e.tier_up_disabled,
                                )
                            },
                        );
                        self.osr_boxed_cache.insert(
                            key.clone(),
                            OsrCacheEntry {
                                compiled,
                                deopt_count: prev_deopt,
                                disabled,
                                compiled_ic_epoch: proto_ic_epoch,
                                recompile_count: prev_recompile,
                                optimized: false,
                                fast_execs: 0,
                                bg_pending: false,
                                bg_cancel: None,
                                eviction_count: prev_evict,
                                used: true,
                                last_used_epoch,
                                evicted_in_cleanup_epoch: None,
                                no_room_cleanup_epoch: None,
                                opt_disabled: prev_opt_disabled,
                                opt_deopt_count: prev_opt_deopt_count,
                                tier_up_disabled: prev_tier_up_disabled,
                            },
                        );
                        self.jit_code_ranges.borrow_mut().invalidate();
                    }
                }
            } else if needs_tier_up {
                let mut osr_boxed = boxed.to_vec();
                osr_boxed.extend(self.collect_captured_local_regs(proto_id));
                let use_sync_tier2 = self.sync_jit
                    || (!is_large_fn
                        && self.frames.len() <= 1
                        && self.can_spend_sync_tier2_budget());
                if !use_sync_tier2 {
                    self.enqueue_bg_compile(
                        crate::jit::bg::BgJobKind::Osr {
                            proto_id,
                            entry_pc: target,
                            boxed_key: Some(boxed.clone()),
                        },
                        2,
                        true,
                        osr_boxed,
                    );
                } else if self.can_spend_sync_tier2_budget() {
                    let op_count = self
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.code.len());
                    let estimate = self.estimate_cranelift_code_bytes(op_count);
                    if !self.check_jit_code_room(estimate) {
                        self.mark_osr_boxed_no_room(&key);
                    } else {
                        self.ensure_proto_const_strs(proto_id);
                        let allow_opt = self
                            .osr_boxed_cache
                            .get(&key)
                            .is_none_or(|e| !e.opt_disabled);
                        let t0 = std::time::Instant::now();
                        let outcome = match (
                            self.jit_compiler.as_mut(),
                            self.protos.get(proto_id as usize),
                        ) {
                            (Some(compiler), Some(proto)) => {
                                let empty_deopted = crate::fxhash::FxHashSet::default();
                                let empty_index_fb = crate::fxhash::FxHashMap::default();
                                let (deopted_pcs, index_feedback) = self
                                    .jit_table
                                    .get(proto_id as usize)
                                    .and_then(Option::as_ref)
                                    .map_or((&empty_deopted, &empty_index_fb), |e| {
                                        (&e.deopted_pcs, &e.index_feedback)
                                    });
                                compiler
                                    .compile_osr_checked(
                                        proto,
                                        target,
                                        &osr_boxed,
                                        deopted_pcs,
                                        index_feedback,
                                        &self.protos,
                                        &self.proto_global_ic,
                                        &scalar_repl_guard,
                                        string_proto_guard.as_ref(),
                                        virtual_alloc_clean,
                                        self.fuel < (u64::MAX / 2),
                                        true,
                                        allow_opt,
                                        Some(&mut self.code_arena),
                                    )
                                    .map(std::sync::Arc::new)
                            }
                            _ => crate::jit::CompileOutcome::Unsupported,
                        };
                        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_compile_ns =
                            self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_cranelift_compile_ns =
                            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_cranelift_compiles =
                            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
                        self.record_sync_tier2_ns(fg_ns);
                        match outcome {
                            crate::jit::CompileOutcome::Compiled(new_fn) => {
                                let code_size = new_fn.code_size();
                                self.record_cranelift_code_size(op_count, code_size);
                                self.record_inline_stats(new_fn.inline_stats());
                                self.stats.native_jit_compilations += 1;
                                self.stats.jit_tier2_compiles += 1;
                                let compile_us = fg_ns / 1_000;
                                if new_fn.used_opt() {
                                    self.stats.opt_compiles += 1;
                                    self.stats.opt_compile_us =
                                        self.stats.opt_compile_us.saturating_add(compile_us);
                                } else {
                                    self.stats.legacy_tier2_compiles += 1;
                                    self.stats.legacy_tier2_compile_us = self
                                        .stats
                                        .legacy_tier2_compile_us
                                        .saturating_add(compile_us);
                                }
                                let jit_active =
                                    self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                                if let Some(entry) = self.osr_boxed_cache.get_mut(&key) {
                                    Self::replace_jit_compiled(
                                        &mut entry.compiled,
                                        Some(new_fn),
                                        jit_active,
                                        &mut self.jit_retired_code,
                                    );
                                    self.jit_code_ranges.borrow_mut().invalidate();
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.optimized = true;
                                    entry.last_used_epoch = self.code_age_epoch;
                                    entry.no_room_cleanup_epoch = None;
                                }
                                if self.jit_stats_enabled {
                                    self.record_jit_osr_install(
                                        proto_id,
                                        target,
                                        Some(boxed.clone()),
                                        fg_ns,
                                        code_size,
                                        crate::vm::ReplaceReason::Tier2Upgrade,
                                    );
                                }
                            }
                            crate::jit::CompileOutcome::NoRoom => {
                                self.note_jit_no_room();
                                self.mark_osr_boxed_no_room(&key);
                            }
                            crate::jit::CompileOutcome::Unsupported => {
                                if self
                                    .jit_compiler
                                    .as_ref()
                                    .is_some_and(|c| c.last_inline_stats().compile_panicked)
                                {
                                    self.stats.jit_compile_panics =
                                        self.stats.jit_compile_panics.saturating_add(1);
                                }
                                self.stats.jit_compile_failures += 1;
                                if let Some(entry) = self.osr_boxed_cache.get_mut(&key) {
                                    entry.optimized = true;
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.recompile_count = max_recompiles;
                                }
                            }
                        }
                    }
                }
            } else if needs_recompile {
                let optimize = self.osr_boxed_cache.get(&key).is_some_and(|e| e.optimized);
                let mut osr_boxed = boxed.to_vec();
                osr_boxed.extend(self.collect_captured_local_regs(proto_id));
                if !self.sync_jit {
                    self.enqueue_bg_compile(
                        crate::jit::bg::BgJobKind::Osr {
                            proto_id,
                            entry_pc: target,
                            boxed_key: Some(boxed.clone()),
                        },
                        2,
                        optimize,
                        osr_boxed,
                    );
                } else {
                    let op_count = self
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.code.len());
                    let estimate = self.estimate_cranelift_code_bytes(op_count);
                    if !self.check_jit_code_room(estimate) {
                        self.mark_osr_boxed_no_room(&key);
                    } else {
                        self.ensure_proto_const_strs(proto_id);
                        let allow_opt = self
                            .osr_boxed_cache
                            .get(&key)
                            .is_none_or(|e| !e.opt_disabled);
                        let t0 = std::time::Instant::now();
                        let outcome = match (
                            self.jit_compiler.as_mut(),
                            self.protos.get(proto_id as usize),
                        ) {
                            (Some(compiler), Some(proto)) => {
                                let empty_deopted = crate::fxhash::FxHashSet::default();
                                let empty_index_fb = crate::fxhash::FxHashMap::default();
                                let (deopted_pcs, index_feedback) = self
                                    .jit_table
                                    .get(proto_id as usize)
                                    .and_then(Option::as_ref)
                                    .map_or((&empty_deopted, &empty_index_fb), |e| {
                                        (&e.deopted_pcs, &e.index_feedback)
                                    });
                                compiler
                                    .compile_osr_checked(
                                        proto,
                                        target,
                                        &osr_boxed,
                                        deopted_pcs,
                                        index_feedback,
                                        &self.protos,
                                        &self.proto_global_ic,
                                        &scalar_repl_guard,
                                        string_proto_guard.as_ref(),
                                        virtual_alloc_clean,
                                        self.fuel < (u64::MAX / 2),
                                        optimize,
                                        allow_opt,
                                        Some(&mut self.code_arena),
                                    )
                                    .map(std::sync::Arc::new)
                            }
                            _ => crate::jit::CompileOutcome::Unsupported,
                        };
                        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_compile_ns =
                            self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_cranelift_compile_ns =
                            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_cranelift_compiles =
                            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
                        match outcome {
                            crate::jit::CompileOutcome::Compiled(new_fn) => {
                                self.record_cranelift_code_size(op_count, new_fn.code_size());
                                self.record_inline_stats(new_fn.inline_stats());
                                self.stats.native_jit_compilations += 1;
                                if optimize {
                                    self.stats.jit_tier2_compiles += 1;
                                    let compile_us = fg_ns / 1_000;
                                    if new_fn.used_opt() {
                                        self.stats.opt_compiles += 1;
                                        self.stats.opt_compile_us =
                                            self.stats.opt_compile_us.saturating_add(compile_us);
                                    } else {
                                        self.stats.legacy_tier2_compiles += 1;
                                        self.stats.legacy_tier2_compile_us = self
                                            .stats
                                            .legacy_tier2_compile_us
                                            .saturating_add(compile_us);
                                    }
                                } else {
                                    self.stats.jit_tier1_compiles += 1;
                                }
                                let jit_active =
                                    self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                                if let Some(entry) = self.osr_boxed_cache.get_mut(&key) {
                                    Self::replace_jit_compiled(
                                        &mut entry.compiled,
                                        Some(new_fn),
                                        jit_active,
                                        &mut self.jit_retired_code,
                                    );
                                    self.jit_code_ranges.borrow_mut().invalidate();
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.recompile_count = entry.recompile_count.saturating_add(1);
                                    entry.last_used_epoch = self.code_age_epoch;
                                    entry.no_room_cleanup_epoch = None;
                                }
                            }
                            crate::jit::CompileOutcome::NoRoom => {
                                self.note_jit_no_room();
                                self.mark_osr_boxed_no_room(&key);
                            }
                            crate::jit::CompileOutcome::Unsupported => {
                                if self
                                    .jit_compiler
                                    .as_ref()
                                    .is_some_and(|c| c.last_inline_stats().compile_panicked)
                                {
                                    self.stats.jit_compile_panics =
                                        self.stats.jit_compile_panics.saturating_add(1);
                                }
                                self.stats.jit_compile_failures += 1;
                                if let Some(entry) = self.osr_boxed_cache.get_mut(&key) {
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.recompile_count = max_recompiles;
                                }
                            }
                        }
                    }
                }
            }
            let Some(entry) = self.osr_boxed_cache.get_mut(&key) else {
                return OsrOutcome::Skip;
            };
            if entry.disabled {
                return OsrOutcome::Skip;
            }
            let Some(compiled) = entry.compiled.clone() else {
                return OsrOutcome::Skip;
            };
            entry.used = true;
            let is_unopt = !entry.optimized;
            if is_unopt {
                entry.fast_execs = entry.fast_execs.saturating_add(1);
            }
            let is_tier_up_disabled = entry.tier_up_disabled;
            if self.jit_stats_enabled {
                self.record_jit_osr_run(proto_id, target, Some(boxed));
            }
            (compiled, is_unopt, is_tier_up_disabled)
        } else {
            let key = (proto_id, target);
            let no_room_this_epoch = self.is_proto_no_room(proto_id)
                || self
                    .osr_unboxed_cache
                    .get(&key)
                    .is_some_and(|e| e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch));
            if no_room_this_epoch {
                self.poll_code_reclaim_timer();
            }
            let needs_tier_up = !no_room_this_epoch
                && self.osr_unboxed_cache.get(&key).is_some_and(|entry| {
                    !entry.disabled
                        && !entry.tier_up_disabled
                        && !entry.bg_pending
                        && entry.compiled.is_some()
                        && !entry.optimized
                        && entry.fast_execs >= osr_tier_up_threshold
                });
            let needs_recompile = !no_room_this_epoch
                && self.osr_unboxed_cache.get(&key).is_some_and(|entry| {
                    !entry.disabled
                        && !entry.bg_pending
                        && entry.compiled.is_some()
                        && entry.compiled_ic_epoch != proto_ic_epoch
                        && entry.recompile_count < max_recompiles
                });
            let baseline_enabled =
                self.baseline_threshold > 0 && self.baseline_threshold < u32::MAX;
            let needs_baseline_respec = !no_room_this_epoch
                && !self.sync_jit
                && baseline_enabled
                && self.osr_unboxed_cache.get(&key).is_some_and(|entry| {
                    !entry.disabled
                        && entry.compiled.is_some()
                        && !entry.optimized
                        && entry.compiled_ic_epoch != proto_ic_epoch
                        && entry.recompile_count < 2
                });
            if needs_baseline_respec {
                let op_count = self
                    .protos
                    .get(proto_id as usize)
                    .map_or(0, |p| p.code.len());
                let estimate = self.estimate_baseline_code_bytes(op_count);
                if !self.check_jit_code_room(estimate) {
                    self.mark_osr_unboxed_no_room(&key);
                } else {
                    let osr_boxed = self.collect_captured_local_regs(proto_id);
                    self.ensure_proto_const_strs(proto_id);
                    let respec = match self.protos.get(proto_id as usize) {
                        Some(proto) => {
                            let t0 = std::time::Instant::now();
                            let outcome = crate::jit::baseline::compile_baseline_osr_checked(
                                proto,
                                target as usize,
                                &osr_boxed,
                                Some(&mut self.code_arena),
                            )
                            .map(std::sync::Arc::new);
                            if let crate::jit::CompileOutcome::Compiled(f) = &outcome {
                                f.note_perf_map(proto.name.as_deref(), proto_id, "baseline");
                            }
                            let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            self.stats.jit_compile_ns =
                                self.stats.jit_compile_ns.saturating_add(fg_ns);
                            self.stats.jit_fg_compile_ns =
                                self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                            outcome
                        }
                        None => crate::jit::CompileOutcome::Unsupported,
                    };
                    match respec {
                        crate::jit::CompileOutcome::Compiled(f) => {
                            self.record_baseline_code_size(op_count, f.code_size());
                            self.stats.native_jit_compilations += 1;
                            self.stats.jit_baseline_compiles += 1;
                            let jit_active = self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                            if let Some(entry) = self.osr_unboxed_cache.get_mut(&key) {
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    Some(f),
                                    jit_active,
                                    &mut self.jit_retired_code,
                                );
                                self.jit_code_ranges.borrow_mut().invalidate();
                                entry.compiled_ic_epoch = proto_ic_epoch;
                                entry.recompile_count = entry.recompile_count.saturating_add(1);
                                entry.last_used_epoch = self.code_age_epoch;
                                entry.no_room_cleanup_epoch = None;
                            }
                        }
                        crate::jit::CompileOutcome::NoRoom => {
                            self.note_jit_no_room();
                            self.mark_osr_unboxed_no_room(&key);
                        }
                        crate::jit::CompileOutcome::Unsupported => {
                            if crate::jit::baseline::compiler::take_last_baseline_panic() {
                                self.stats.jit_compile_panics =
                                    self.stats.jit_compile_panics.saturating_add(1);
                            }
                        }
                    }
                }
            }
            if self
                .osr_unboxed_cache
                .get(&key)
                .is_some_and(|e| self.is_eviction_blocked(e.evicted_in_cleanup_epoch))
            {
                return OsrOutcome::Skip;
            }
            let unboxed_needs_compile = !no_room_this_epoch
                && self.osr_unboxed_cache.get(&key).is_none_or(|e| {
                    e.compiled.is_none()
                        && !e.disabled
                        && !e.bg_pending
                        && !self.is_eviction_blocked(e.evicted_in_cleanup_epoch)
                });
            if unboxed_needs_compile {
                if !self.osr_unboxed_cache.contains_key(&key)
                    && self.osr_unboxed_cache.len() + self.osr_boxed_cache.len()
                        >= MAX_OSR_CACHE_ENTRIES
                {
                    self.record_jit_osr_event(proto_id, target, "cache_full");
                    return OsrOutcome::Skip;
                }
                let op_count = self
                    .protos
                    .get(proto_id as usize)
                    .map_or(0, |p| p.code.len());
                let osr_boxed = self.collect_captured_local_regs(proto_id);
                let baseline_enabled =
                    self.baseline_threshold > 0 && self.baseline_threshold < u32::MAX;
                let baseline_outcome = if !self.sync_jit && baseline_enabled {
                    let estimate = self.estimate_baseline_code_bytes(op_count);
                    if !self.check_jit_code_room(estimate) {
                        self.mark_osr_unboxed_no_room(&key);
                        self.record_jit_osr_event(proto_id, target, "no_room");
                        return OsrOutcome::Skip;
                    }
                    self.ensure_proto_const_strs(proto_id);
                    match self.protos.get(proto_id as usize) {
                        Some(proto) => {
                            let t0 = std::time::Instant::now();
                            let outcome = crate::jit::baseline::compile_baseline_osr_checked(
                                proto,
                                target as usize,
                                &osr_boxed,
                                Some(&mut self.code_arena),
                            )
                            .map(std::sync::Arc::new);
                            if let crate::jit::CompileOutcome::Compiled(f) = &outcome {
                                f.note_perf_map(proto.name.as_deref(), proto_id, "baseline");
                            }
                            let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            self.stats.jit_compile_ns =
                                self.stats.jit_compile_ns.saturating_add(fg_ns);
                            self.stats.jit_fg_compile_ns =
                                self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                            outcome
                        }
                        None => crate::jit::CompileOutcome::Unsupported,
                    }
                } else {
                    crate::jit::CompileOutcome::Unsupported
                };
                match baseline_outcome {
                    crate::jit::CompileOutcome::Compiled(f) => {
                        self.record_baseline_code_size(op_count, f.code_size());
                        self.stats.native_jit_compilations += 1;
                        self.stats.jit_baseline_compiles += 1;
                        self.heap.enable_fast_meta();
                        let (
                            prev_deopt,
                            prev_recompile,
                            prev_evict,
                            prev_opt_disabled,
                            prev_opt_deopt_count,
                            prev_tier_up_disabled,
                        ) = self.osr_unboxed_cache.get(&key).map_or(
                            (0, 0, 0, false, 0, false),
                            |e| {
                                (
                                    e.deopt_count,
                                    e.recompile_count,
                                    e.eviction_count,
                                    e.opt_disabled,
                                    e.opt_deopt_count,
                                    e.tier_up_disabled,
                                )
                            },
                        );
                        self.osr_unboxed_cache.insert(
                            key,
                            OsrCacheEntry {
                                compiled: Some(f),
                                deopt_count: prev_deopt,
                                disabled: false,
                                compiled_ic_epoch: proto_ic_epoch,
                                recompile_count: prev_recompile,
                                optimized: false,
                                fast_execs: 0,
                                bg_pending: false,
                                bg_cancel: None,
                                eviction_count: prev_evict,
                                used: true,
                                last_used_epoch: self.code_age_epoch,
                                evicted_in_cleanup_epoch: None,
                                no_room_cleanup_epoch: None,
                                opt_disabled: prev_opt_disabled,
                                opt_deopt_count: prev_opt_deopt_count,
                                tier_up_disabled: prev_tier_up_disabled,
                            },
                        );
                        self.jit_code_ranges.borrow_mut().invalidate();
                    }
                    crate::jit::CompileOutcome::NoRoom => {
                        self.note_jit_no_room();
                        self.mark_osr_unboxed_no_room(&key);
                        self.record_jit_osr_event(proto_id, target, "no_room");
                        return OsrOutcome::Skip;
                    }
                    crate::jit::CompileOutcome::Unsupported => {
                        if crate::jit::baseline::compiler::take_last_baseline_panic() {
                            self.stats.jit_compile_panics =
                                self.stats.jit_compile_panics.saturating_add(1);
                        }
                        if self
                            .osr_unboxed_cache
                            .get(&key)
                            .is_some_and(|e| e.tier_up_disabled)
                        {
                            if let Some(entry) = self.osr_unboxed_cache.get_mut(&key) {
                                entry.disabled = true;
                                entry.bg_pending = false;
                            }
                            self.record_jit_osr_event(proto_id, target, "unsupported");
                            return OsrOutcome::Skip;
                        }
                        if !self.sync_jit {
                            let kind = crate::jit::bg::BgJobKind::Osr {
                                proto_id,
                                entry_pc: target,
                                boxed_key: None,
                            };
                            let proto_gen = self.proto_gen(proto_id);
                            if !self
                                .pending_bg_jobs
                                .contains(&(kind.clone(), false, proto_gen))
                            {
                                self.enqueue_bg_compile(kind, 2, false, osr_boxed);
                            }
                            return OsrOutcome::Skip;
                        }
                        let estimate = self.estimate_cranelift_code_bytes(op_count);
                        if !self.check_jit_code_room(estimate) {
                            self.mark_osr_unboxed_no_room(&key);
                            return OsrOutcome::Skip;
                        }
                        let allow_opt = self
                            .osr_unboxed_cache
                            .get(&key)
                            .is_none_or(|e| !e.opt_disabled);
                        let Some(compiler) = self.jit_compiler.as_mut() else {
                            return OsrOutcome::Skip;
                        };
                        let Some(proto) = self.protos.get(proto_id as usize) else {
                            return OsrOutcome::Skip;
                        };
                        let empty_deopted = crate::fxhash::FxHashSet::default();
                        let empty_index_fb = crate::fxhash::FxHashMap::default();
                        let (deopted_pcs, index_feedback) = self
                            .jit_table
                            .get(proto_id as usize)
                            .and_then(Option::as_ref)
                            .map_or((&empty_deopted, &empty_index_fb), |e| {
                                (&e.deopted_pcs, &e.index_feedback)
                            });
                        let t0 = std::time::Instant::now();
                        let outcome = compiler
                            .compile_osr_checked(
                                proto,
                                target,
                                &osr_boxed,
                                deopted_pcs,
                                index_feedback,
                                &self.protos,
                                &self.proto_global_ic,
                                &scalar_repl_guard,
                                string_proto_guard.as_ref(),
                                virtual_alloc_clean,
                                self.fuel < (u64::MAX / 2),
                                false,
                                allow_opt,
                                Some(&mut self.code_arena),
                            )
                            .map(std::sync::Arc::new);
                        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_compile_ns =
                            self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_cranelift_compile_ns =
                            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_cranelift_compiles =
                            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
                        let compiled = match outcome {
                            crate::jit::CompileOutcome::Compiled(f) => {
                                let code_size = f.code_size();
                                self.record_cranelift_code_size(op_count, code_size);
                                self.record_inline_stats(f.inline_stats());
                                self.stats.native_jit_compilations += 1;
                                self.stats.jit_tier1_compiles += 1;
                                if self.jit_stats_enabled {
                                    self.record_jit_osr_install(
                                        proto_id,
                                        target,
                                        None,
                                        fg_ns,
                                        code_size,
                                        crate::vm::ReplaceReason::Superseded,
                                    );
                                }
                                Some(f)
                            }
                            crate::jit::CompileOutcome::NoRoom => {
                                self.note_jit_no_room();
                                self.mark_osr_unboxed_no_room(&key);
                                return OsrOutcome::Skip;
                            }
                            crate::jit::CompileOutcome::Unsupported => {
                                if self
                                    .jit_compiler
                                    .as_ref()
                                    .is_some_and(|c| c.last_inline_stats().compile_panicked)
                                {
                                    self.stats.jit_compile_panics =
                                        self.stats.jit_compile_panics.saturating_add(1);
                                }
                                self.stats.jit_compile_failures += 1;
                                None
                            }
                        };
                        let disabled = compiled.is_none();
                        let last_used_epoch = if !disabled { self.code_age_epoch } else { 0 };
                        if disabled {
                            self.record_jit_osr_event(proto_id, target, "unsupported");
                        }
                        let (
                            prev_deopt,
                            prev_recompile,
                            prev_evict,
                            prev_opt_disabled,
                            prev_opt_deopt_count,
                            prev_tier_up_disabled,
                        ) = self.osr_unboxed_cache.get(&key).map_or(
                            (0, 0, 0, false, 0, false),
                            |e| {
                                (
                                    e.deopt_count,
                                    e.recompile_count,
                                    e.eviction_count,
                                    e.opt_disabled,
                                    e.opt_deopt_count,
                                    e.tier_up_disabled,
                                )
                            },
                        );
                        self.osr_unboxed_cache.insert(
                            key,
                            OsrCacheEntry {
                                compiled,
                                deopt_count: prev_deopt,
                                disabled,
                                compiled_ic_epoch: proto_ic_epoch,
                                recompile_count: prev_recompile,
                                optimized: false,
                                fast_execs: 0,
                                bg_pending: false,
                                bg_cancel: None,
                                eviction_count: prev_evict,
                                used: true,
                                last_used_epoch,
                                evicted_in_cleanup_epoch: None,
                                no_room_cleanup_epoch: None,
                                opt_disabled: prev_opt_disabled,
                                opt_deopt_count: prev_opt_deopt_count,
                                tier_up_disabled: prev_tier_up_disabled,
                            },
                        );
                        self.jit_code_ranges.borrow_mut().invalidate();
                    }
                }
            } else if needs_tier_up {
                let osr_boxed = self.collect_captured_local_regs(proto_id);
                let use_sync_tier2 = self.sync_jit
                    || (!is_large_fn
                        && self.frames.len() <= 1
                        && self.can_spend_sync_tier2_budget());
                if !use_sync_tier2 {
                    self.enqueue_bg_compile(
                        crate::jit::bg::BgJobKind::Osr {
                            proto_id,
                            entry_pc: target,
                            boxed_key: None,
                        },
                        2,
                        true,
                        osr_boxed,
                    );
                } else if self.can_spend_sync_tier2_budget() {
                    let op_count = self
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.code.len());
                    let estimate = self.estimate_cranelift_code_bytes(op_count);
                    if !self.check_jit_code_room(estimate) {
                        self.mark_osr_unboxed_no_room(&key);
                    } else {
                        let allow_opt = self
                            .osr_unboxed_cache
                            .get(&key)
                            .is_none_or(|e| !e.opt_disabled);
                        let t0 = std::time::Instant::now();
                        let outcome = match (
                            self.jit_compiler.as_mut(),
                            self.protos.get(proto_id as usize),
                        ) {
                            (Some(compiler), Some(proto)) => {
                                let empty_deopted = crate::fxhash::FxHashSet::default();
                                let empty_index_fb = crate::fxhash::FxHashMap::default();
                                let (deopted_pcs, index_feedback) = self
                                    .jit_table
                                    .get(proto_id as usize)
                                    .and_then(Option::as_ref)
                                    .map_or((&empty_deopted, &empty_index_fb), |e| {
                                        (&e.deopted_pcs, &e.index_feedback)
                                    });
                                compiler
                                    .compile_osr_checked(
                                        proto,
                                        target,
                                        &osr_boxed,
                                        deopted_pcs,
                                        index_feedback,
                                        &self.protos,
                                        &self.proto_global_ic,
                                        &scalar_repl_guard,
                                        string_proto_guard.as_ref(),
                                        virtual_alloc_clean,
                                        self.fuel < (u64::MAX / 2),
                                        true,
                                        allow_opt,
                                        Some(&mut self.code_arena),
                                    )
                                    .map(std::sync::Arc::new)
                            }
                            _ => crate::jit::CompileOutcome::Unsupported,
                        };
                        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_compile_ns =
                            self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_cranelift_compile_ns =
                            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_cranelift_compiles =
                            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
                        self.record_sync_tier2_ns(fg_ns);
                        match outcome {
                            crate::jit::CompileOutcome::Compiled(new_fn) => {
                                self.record_cranelift_code_size(op_count, new_fn.code_size());
                                self.record_inline_stats(new_fn.inline_stats());
                                self.stats.native_jit_compilations += 1;
                                self.stats.jit_tier2_compiles += 1;
                                let compile_us = fg_ns / 1_000;
                                if new_fn.used_opt() {
                                    self.stats.opt_compiles += 1;
                                    self.stats.opt_compile_us =
                                        self.stats.opt_compile_us.saturating_add(compile_us);
                                } else {
                                    self.stats.legacy_tier2_compiles += 1;
                                    self.stats.legacy_tier2_compile_us = self
                                        .stats
                                        .legacy_tier2_compile_us
                                        .saturating_add(compile_us);
                                }
                                let jit_active =
                                    self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                                if let Some(entry) = self.osr_unboxed_cache.get_mut(&key) {
                                    Self::replace_jit_compiled(
                                        &mut entry.compiled,
                                        Some(new_fn),
                                        jit_active,
                                        &mut self.jit_retired_code,
                                    );
                                    self.jit_code_ranges.borrow_mut().invalidate();
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.optimized = true;
                                    entry.last_used_epoch = self.code_age_epoch;
                                    entry.no_room_cleanup_epoch = None;
                                }
                            }
                            crate::jit::CompileOutcome::NoRoom => {
                                self.note_jit_no_room();
                                self.mark_osr_unboxed_no_room(&key);
                            }
                            crate::jit::CompileOutcome::Unsupported => {
                                if self
                                    .jit_compiler
                                    .as_ref()
                                    .is_some_and(|c| c.last_inline_stats().compile_panicked)
                                {
                                    self.stats.jit_compile_panics =
                                        self.stats.jit_compile_panics.saturating_add(1);
                                }
                                self.stats.jit_compile_failures += 1;
                                if let Some(entry) = self.osr_unboxed_cache.get_mut(&key) {
                                    entry.optimized = true;
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.recompile_count = max_recompiles;
                                }
                            }
                        }
                    }
                }
            } else if needs_recompile {
                let optimize = self
                    .osr_unboxed_cache
                    .get(&key)
                    .is_some_and(|e| e.optimized);
                let osr_boxed = self.collect_captured_local_regs(proto_id);
                if !self.sync_jit {
                    self.enqueue_bg_compile(
                        crate::jit::bg::BgJobKind::Osr {
                            proto_id,
                            entry_pc: target,
                            boxed_key: None,
                        },
                        2,
                        optimize,
                        osr_boxed,
                    );
                } else {
                    let op_count = self
                        .protos
                        .get(proto_id as usize)
                        .map_or(0, |p| p.code.len());
                    let estimate = self.estimate_cranelift_code_bytes(op_count);
                    if !self.check_jit_code_room(estimate) {
                        self.mark_osr_unboxed_no_room(&key);
                    } else {
                        let allow_opt = self
                            .osr_unboxed_cache
                            .get(&key)
                            .is_none_or(|e| !e.opt_disabled);
                        let t0 = std::time::Instant::now();
                        let outcome = match (
                            self.jit_compiler.as_mut(),
                            self.protos.get(proto_id as usize),
                        ) {
                            (Some(compiler), Some(proto)) => {
                                let empty_deopted = crate::fxhash::FxHashSet::default();
                                let empty_index_fb = crate::fxhash::FxHashMap::default();
                                let (deopted_pcs, index_feedback) = self
                                    .jit_table
                                    .get(proto_id as usize)
                                    .and_then(Option::as_ref)
                                    .map_or((&empty_deopted, &empty_index_fb), |e| {
                                        (&e.deopted_pcs, &e.index_feedback)
                                    });
                                compiler
                                    .compile_osr_checked(
                                        proto,
                                        target,
                                        &osr_boxed,
                                        deopted_pcs,
                                        index_feedback,
                                        &self.protos,
                                        &self.proto_global_ic,
                                        &scalar_repl_guard,
                                        string_proto_guard.as_ref(),
                                        virtual_alloc_clean,
                                        self.fuel < (u64::MAX / 2),
                                        optimize,
                                        allow_opt,
                                        Some(&mut self.code_arena),
                                    )
                                    .map(std::sync::Arc::new)
                            }
                            _ => crate::jit::CompileOutcome::Unsupported,
                        };
                        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_cranelift_compile_ns =
                            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
                        self.stats.jit_fg_cranelift_compiles =
                            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
                        match outcome {
                            crate::jit::CompileOutcome::Compiled(new_fn) => {
                                self.record_cranelift_code_size(op_count, new_fn.code_size());
                                self.record_inline_stats(new_fn.inline_stats());
                                self.stats.native_jit_compilations += 1;
                                if optimize {
                                    self.stats.jit_tier2_compiles += 1;
                                    let compile_us = fg_ns / 1_000;
                                    if new_fn.used_opt() {
                                        self.stats.opt_compiles += 1;
                                        self.stats.opt_compile_us =
                                            self.stats.opt_compile_us.saturating_add(compile_us);
                                    } else {
                                        self.stats.legacy_tier2_compiles += 1;
                                        self.stats.legacy_tier2_compile_us = self
                                            .stats
                                            .legacy_tier2_compile_us
                                            .saturating_add(compile_us);
                                    }
                                } else {
                                    self.stats.jit_tier1_compiles += 1;
                                }
                                let jit_active =
                                    self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
                                if let Some(entry) = self.osr_unboxed_cache.get_mut(&key) {
                                    Self::replace_jit_compiled(
                                        &mut entry.compiled,
                                        Some(new_fn),
                                        jit_active,
                                        &mut self.jit_retired_code,
                                    );
                                    self.jit_code_ranges.borrow_mut().invalidate();
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.recompile_count = entry.recompile_count.saturating_add(1);
                                    entry.last_used_epoch = self.code_age_epoch;
                                    entry.no_room_cleanup_epoch = None;
                                }
                            }
                            crate::jit::CompileOutcome::NoRoom => {
                                self.note_jit_no_room();
                                self.mark_osr_unboxed_no_room(&key);
                            }
                            crate::jit::CompileOutcome::Unsupported => {
                                if self
                                    .jit_compiler
                                    .as_ref()
                                    .is_some_and(|c| c.last_inline_stats().compile_panicked)
                                {
                                    self.stats.jit_compile_panics =
                                        self.stats.jit_compile_panics.saturating_add(1);
                                }
                                self.stats.jit_compile_failures += 1;
                                if let Some(entry) = self.osr_unboxed_cache.get_mut(&key) {
                                    entry.compiled_ic_epoch = proto_ic_epoch;
                                    entry.recompile_count = max_recompiles;
                                }
                            }
                        }
                    }
                }
            }
            let Some(entry) = self.osr_unboxed_cache.get_mut(&key) else {
                return OsrOutcome::Skip;
            };
            if entry.disabled {
                return OsrOutcome::Skip;
            }
            let Some(compiled) = entry.compiled.clone() else {
                return OsrOutcome::Skip;
            };
            entry.used = true;
            let is_unopt = !entry.optimized;
            if is_unopt {
                entry.fast_execs = entry.fast_execs.saturating_add(1);
            }
            let is_tier_up_disabled = entry.tier_up_disabled;
            if self.jit_stats_enabled {
                self.record_jit_osr_run(proto_id, target, None);
            }
            (compiled, is_unopt, is_tier_up_disabled)
        };
        if self.ensure_jit_ctx_initialized().is_none() {
            return OsrOutcome::Skip;
        }
        let (reg_base, reg_count, this_bits, context_bits) = match self.frames.get(frame_idx) {
            Some(f) => (
                f.reg_base,
                f.reg_count,
                f.this_val.to_bits(),
                f.context().map_or(0, |h| JsValue::from_handle(h).to_bits()),
            ),
            None => return OsrOutcome::Skip,
        };
        self.heap.enable_fast_meta();
        self.ensure_jit_reg_headroom();
        if (self.cur_realm.iteration_intact & Self::ITER_INTACT_ARRAY) != 0 {
            let end = reg_base.saturating_add(reg_count).min(self.reg_stack.len());
            for idx in reg_base..end {
                if let Some(iter_h) = self.reg_stack[idx].as_handle()
                    && iter_h.kind() == HeapKind::Iterator
                    && let Some(it) = self.heap.iterator(iter_h)
                    && let crate::heap::IteratorSource::Array { array, index } = it.source
                    && self.can_fast_iterate_array(array)
                    && let Ok(idx_u32) = u32::try_from(index)
                {
                    self.record_fast_array_iter_at(iter_h, array, idx_u32);
                }
            }
        }
        let tier_up_capped = is_unopt_osr && !is_large_fn && !is_tier_up_disabled;
        let baseline_osr_budget = if tier_up_capped {
            BASELINE_OSR_TIER_UP_SLICE
        } else {
            u64::MAX
        };
        self.add_proto_backedge_work(proto_id, self.hot_threshold.max(32));
        let mut has_saved = false;
        let prev_reentry = self.set_jit_reentry_caller("osr");
        let ctx_ptr = self.begin_jit_entry(
            &mut has_saved,
            frame_idx,
            proto_id,
            reg_base,
            reg_count,
            this_bits,
            context_bits,
            target,
            baseline_osr_budget,
        );
        self.restore_jit_reentry_caller(prev_reentry);
        if compiled.used_opt() {
            self.stats.opt_runs += 1;
        } else if !is_unopt_osr {
            self.stats.legacy_tier2_runs += 1;
        }
        let prev_frame_jit = self
            .frames
            .get(frame_idx)
            .is_some_and(|f| (f.flags & crate::vm::FRAME_JIT) != 0);
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.flags |= crate::vm::FRAME_JIT;
        }
        let stack_anchor = 0u64;
        let entry_sp = (&raw const stack_anchor) as usize;
        let prev_stack_top = self.jit_stack_top;
        if prev_stack_top == 0 {
            self.jit_stack_top = entry_sp;
        }
        let pushed_jit_seg = self.jit_stack_segments.last().is_none_or(|&(_, p)| p != 0);
        if pushed_jit_seg {
            self.jit_stack_segments.push((entry_sp, 0));
        }
        let outcome = compiled.execute_raw(ctx_ptr);
        if pushed_jit_seg {
            self.jit_stack_segments.pop();
        }
        self.jit_stack_top = prev_stack_top;
        if !prev_frame_jit && let Some(f) = self.frames.get_mut(frame_idx) {
            f.flags &= !crate::vm::FRAME_JIT;
        }
        let (
            ctx_fuel,
            _ctx_ic_hits,
            ctx_deopt_site_id,
            ctx_baseline_osr_budget,
            mut ctx_pending_error,
        ) = self.end_jit_entry(has_saved);

        let restore_frame = |vm: &mut Vm, resume_pc: u32| {
            if let Some(frame) = vm.frames.get_mut(frame_idx) {
                frame.ip = resume_pc as usize;
            }
        };

        match outcome {
            crate::jit::JitOutcome::Value(bits) => {
                if !self.sync_jit {
                    let should_enqueue = match &boxed_key {
                        Some(boxed) => self
                            .osr_boxed_cache
                            .get(&(proto_id, target, boxed.clone()))
                            .is_some_and(|e| {
                                !e.disabled
                                    && !e.tier_up_disabled
                                    && !e.bg_pending
                                    && e.compiled.is_some()
                                    && !e.optimized
                                    && e.fast_execs >= osr_tier_up_threshold
                            }),
                        None => self
                            .osr_unboxed_cache
                            .get(&(proto_id, target))
                            .is_some_and(|e| {
                                !e.disabled
                                    && !e.tier_up_disabled
                                    && !e.bg_pending
                                    && e.compiled.is_some()
                                    && !e.optimized
                                    && e.fast_execs >= osr_tier_up_threshold
                            }),
                    };
                    if should_enqueue {
                        let mut osr_boxed =
                            boxed_key.as_ref().map_or_else(Vec::new, |b| b.to_vec());
                        osr_boxed.extend(self.collect_captured_local_regs(proto_id));
                        self.enqueue_bg_compile(
                            crate::jit::bg::BgJobKind::Osr {
                                proto_id,
                                entry_pc: target,
                                boxed_key,
                            },
                            2,
                            true,
                            osr_boxed,
                        );
                    }
                }
                OsrOutcome::Return(JsValue::from_bits(bits))
            }
            crate::jit::JitOutcome::FuelExhausted { resume_pc } => {
                if compiled.omit_try_ops() {
                    self.sync_omitted_try_stack(frame_idx, proto_id, resume_pc);
                }
                restore_frame(self, resume_pc);
                if self.is_stop_requested() {
                    OsrOutcome::Error(EcmaError::Timeout)
                } else if tier_up_capped && ctx_baseline_osr_budget == 0 && ctx_fuel != 0 {
                    self.add_proto_backedge_work(proto_id, BASELINE_OSR_TIER_UP_SLICE as u32);
                    let use_sync_tier2 = self.sync_jit
                        || (!is_large_fn
                            && self.frames.len() <= 1
                            && self.can_spend_sync_tier2_budget());
                    if !use_sync_tier2 {
                        let should_enqueue = match &boxed_key {
                            Some(boxed) => self
                                .osr_boxed_cache
                                .get(&(proto_id, target, boxed.clone()))
                                .is_some_and(|e| {
                                    !e.disabled
                                        && !e.tier_up_disabled
                                        && !e.bg_pending
                                        && e.compiled.is_some()
                                        && !e.optimized
                                        && e.fast_execs >= osr_tier_up_threshold
                                }),
                            None => {
                                self.osr_unboxed_cache
                                    .get(&(proto_id, target))
                                    .is_some_and(|e| {
                                        !e.disabled
                                            && !e.tier_up_disabled
                                            && !e.bg_pending
                                            && e.compiled.is_some()
                                            && !e.optimized
                                            && e.fast_execs >= osr_tier_up_threshold
                                    })
                            }
                        };
                        if should_enqueue {
                            let mut osr_boxed =
                                boxed_key.as_ref().map_or_else(Vec::new, |b| b.to_vec());
                            osr_boxed.extend(self.collect_captured_local_regs(proto_id));
                            self.enqueue_bg_compile(
                                crate::jit::bg::BgJobKind::Osr {
                                    proto_id,
                                    entry_pc: target,
                                    boxed_key,
                                },
                                2,
                                true,
                                osr_boxed,
                            );
                        }
                    }
                    OsrOutcome::Deopt
                } else {
                    OsrOutcome::Error(EcmaError::FuelExhausted)
                }
            }
            crate::jit::JitOutcome::Error { resume_pc } => {
                let throw_pc = if compiled.used_opt() {
                    resume_pc
                } else {
                    resume_pc.saturating_sub(1)
                };
                if compiled.omit_try_ops() {
                    self.sync_omitted_try_stack(frame_idx, proto_id, throw_pc);
                }
                restore_frame(self, throw_pc.saturating_add(1));
                let err = ctx_pending_error
                    .take()
                    .unwrap_or_else(|| EcmaError::TypeError("JIT runtime error".into()));
                if let crate::vm::state::PendingErrorFrames::Captured(Some(ref mut frames)) =
                    self.pending_error_frames
                {
                    frames.patch_frame_pc(frame_idx as u32, throw_pc);
                }
                self.record_error_frames_if_needed(&err);
                restore_frame(self, resume_pc);
                OsrOutcome::Error(err)
            }
            crate::jit::JitOutcome::Bailout { resume_pc } => {
                let (check_pc, check_kind) = compiled
                    .deopt_sites()
                    .get(ctx_deopt_site_id as usize)
                    .map_or((resume_pc, crate::jit::DeoptKind::Other), |s| {
                        (s.check_pc.unwrap_or(resume_pc), s.kind)
                    });
                let frame_reg_base = self.frames.get(frame_idx).map_or(0, |f| f.reg_base);
                let new_index_fb =
                    self.record_index_feedback(proto_id, check_pc, frame_reg_base, check_kind);
                let idx = proto_id as usize;
                if self.jit_table.len() <= idx {
                    self.jit_table.resize_with(idx + 1, || None);
                }
                let new_deopt_pc = self.jit_table[idx]
                    .get_or_insert_with(JitTableEntry::default)
                    .deopted_pcs
                    .insert(check_pc);
                let new_feedback = new_index_fb || new_deopt_pc;
                let used_opt = compiled.used_opt();
                let baseline_enabled =
                    self.baseline_threshold > 0 && self.baseline_threshold < u32::MAX;
                let mut retired = None;
                let mut osr_event_reason: Option<&'static str> = None;
                let entry = if let Some(boxed) = boxed_key {
                    self.osr_boxed_cache.get_mut(&(proto_id, target, boxed))
                } else {
                    self.osr_unboxed_cache.get_mut(&(proto_id, target))
                };
                if let Some(entry) = entry {
                    if used_opt {
                        if new_feedback {
                            entry.optimized = false;
                            entry.bg_pending = false;
                            retired = entry.compiled.take();
                            osr_event_reason = Some("bailout");
                        } else {
                            entry.opt_deopt_count = entry.opt_deopt_count.saturating_add(1);
                            if entry.opt_deopt_count >= 2 {
                                entry.opt_disabled = true;
                                entry.optimized = false;
                                entry.bg_pending = false;
                                entry.deopt_count = 0;
                                entry.disabled = false;
                                retired = entry.compiled.take();
                                osr_event_reason = Some("opt_deopt_fallback");
                            } else {
                                osr_event_reason = Some("bailout");
                            }
                        }
                    } else {
                        entry.deopt_count = entry.deopt_count.saturating_add(1);
                        if entry.deopt_count >= MAX_JIT_DEOPTS {
                            if !is_unopt_osr && baseline_enabled && !self.sync_jit {
                                entry.opt_disabled = true;
                                entry.tier_up_disabled = true;
                                entry.optimized = false;
                                entry.bg_pending = false;
                                entry.deopt_count = 0;
                                entry.disabled = false;
                                retired = entry.compiled.take();
                                osr_event_reason = Some("deopt_to_baseline");
                            } else {
                                entry.disabled = true;
                                retired = entry.compiled.take();
                                osr_event_reason = Some("deopt_disabled");
                            }
                        } else {
                            osr_event_reason = Some("bailout");
                        }
                    }
                }
                if let Some(reason) = osr_event_reason {
                    self.record_jit_osr_event(proto_id, target, reason);
                }
                if let Some(old) = retired {
                    self.jit_retired_code.push(old);
                    self.jit_code_ranges.borrow_mut().invalidate();
                }
                if compiled.omit_try_ops() {
                    self.sync_omitted_try_stack(frame_idx, proto_id, resume_pc);
                }
                restore_frame(self, resume_pc);
                OsrOutcome::Deopt
            }
        }
    }

    pub(super) fn collect_captured_local_regs(&self, _proto_id: u32) -> Vec<u16> {
        Vec::new()
    }

    pub(crate) fn is_virtual_alloc_proto_clean(&self) -> bool {
        let cur_ver = self.cur_realm.scalar_repl_cell.version();
        let (cached_ver, cached_val) = self.cur_realm.virtual_alloc_clean_cache.get();
        if cached_ver == cur_ver {
            return cached_val;
        }
        let obj_clean = match self.cur_realm.object_proto.and_then(|h| self.heap.cell(h)) {
            Some(CellRef::Object(o)) => {
                if let Some(dict) = o.dict() {
                    dict.iter().all(|(k, v, desc)| {
                        v.is_empty()
                            || k.is_private()
                            || self.shapes.key_name(k) == "__proto__"
                            || desc.is_none_or(|d| {
                                matches!(d.kind, crate::property::PropertyKind::Data)
                                    && d.attrs.writable
                            })
                    })
                } else {
                    let proto_slot = self.shapes.slot_of(o.shape(), "__proto__");
                    self.shapes
                        .keys(o.shape())
                        .iter()
                        .zip(self.shapes.attrs(o.shape()))
                        .enumerate()
                        .all(|(slot, (k, a))| {
                            Some(slot as u32) == proto_slot
                                || k.is_private()
                                || a.is_writable_data()
                        })
                }
            }
            _ => true,
        };
        let arr_clean = match self.cur_realm.array_proto.and_then(|h| self.heap.cell(h)) {
            Some(CellRef::Object(o)) => {
                if let Some(dict) = o.dict() {
                    dict.iter().all(|(k, v, desc)| {
                        v.is_empty()
                            || k.is_symbol()
                            || k.is_private()
                            || desc.is_none_or(|d| {
                                matches!(d.kind, crate::property::PropertyKind::Data)
                                    && d.attrs.writable
                            })
                    })
                } else {
                    self.shapes
                        .keys(o.shape())
                        .iter()
                        .zip(self.shapes.attrs(o.shape()))
                        .all(|(k, a)| k.is_symbol() || k.is_private() || a.is_writable_data())
                }
            }
            _ => true,
        };
        let clean = obj_clean && arr_clean;
        self.cur_realm
            .virtual_alloc_clean_cache
            .set((self.cur_realm.scalar_repl_cell.version(), clean));
        clean
    }

    #[cfg(feature = "jit")]
    fn can_spend_sync_tier2_budget(&mut self) -> bool {
        if self.sync_tier2_budget_ns_per_sec == u64::MAX {
            return true;
        }
        if self.sync_tier2_budget_ns_per_sec == 0 {
            return false;
        }
        let now = std::time::Instant::now();
        match self.tier2_window_start {
            Some(start) if now.duration_since(start) < std::time::Duration::from_secs(1) => {}
            _ => {
                self.tier2_window_start = Some(now);
                self.tier2_window_spent_ns = 0;
            }
        }
        self.tier2_window_spent_ns < self.sync_tier2_budget_ns_per_sec
    }

    #[cfg(feature = "jit")]
    fn record_sync_tier2_ns(&mut self, ns: u64) {
        if self.sync_tier2_budget_ns_per_sec == u64::MAX {
            return;
        }
        if self.tier2_window_start.is_none() {
            self.tier2_window_start = Some(std::time::Instant::now());
        }
        self.tier2_window_spent_ns = self.tier2_window_spent_ns.saturating_add(ns);
    }

    /// Minimum Baseline call count before a loopy function may promote to Cranelift.
    #[cfg(feature = "jit")]
    pub(crate) const BASELINE_LOOP_TIER_UP_MIN_CALLS: u32 = 1;

    /// Minimum accumulated work (`fast_execs + proto_backedge_work`) before a
    /// Baseline-compiled loopy function may promote to Cranelift.
    #[cfg(feature = "jit")]
    pub(crate) const BASELINE_LOOP_TIER_UP_WORK: u32 = 256;

    #[cfg(all(test, feature = "jit"))]
    #[inline]
    pub(crate) fn is_baseline_loop_tier_up_ready(
        sync_jit: bool,
        fast_execs: u32,
        backedge_work: u32,
    ) -> bool {
        let combined_work = fast_execs.saturating_add(backedge_work);
        if sync_jit {
            fast_execs >= Self::tier_up_threshold(true, false)
                || (fast_execs >= 2 && combined_work >= Self::BASELINE_LOOP_TIER_UP_WORK)
        } else {
            fast_execs >= Self::BASELINE_LOOP_TIER_UP_MIN_CALLS
                && combined_work >= Self::BASELINE_LOOP_TIER_UP_WORK
        }
    }

    #[cfg(feature = "jit")]
    pub(super) fn baseline_tier_up_threshold(
        &self,
        proto_id: u32,
        has_loop: bool,
        code_len: usize,
    ) -> u32 {
        if has_loop {
            let work = self
                .proto_backedge_work(proto_id)
                .max(self.protos.get(proto_id as usize).map_or(0, |p| p.hotness));
            if self.sync_jit {
                let by_calls = Self::tier_up_threshold(true, false);
                let by_work = Self::BASELINE_LOOP_TIER_UP_WORK.saturating_sub(work).max(2);
                by_calls.min(by_work)
            } else {
                Self::BASELINE_LOOP_TIER_UP_WORK
                    .saturating_sub(work)
                    .max(Self::BASELINE_LOOP_TIER_UP_MIN_CALLS)
            }
        } else if self.sync_jit {
            self.jit_loop_free_threshold.max(64)
        } else if self.hot_threshold >= 8 {
            let roi_calls = ((code_len as u32).saturating_mul(12)).max(600);
            self.loop_free_work_call_threshold(code_len).max(roi_calls)
        } else {
            self.loop_free_work_call_threshold(code_len)
        }
    }

    #[cfg(feature = "jit")]
    pub(super) fn baseline_tier_up_ready(
        &self,
        proto_id: u32,
        has_loop: bool,
        code_len: usize,
        fast_execs: u32,
    ) -> bool {
        if self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.deopt_count >= MAX_JIT_DEOPTS)
        {
            return false;
        }
        fast_execs >= self.baseline_tier_up_threshold(proto_id, has_loop, code_len)
    }

    #[cfg(feature = "jit")]
    fn tier_up_threshold(has_loop: bool, is_large_fn: bool) -> u32 {
        if has_loop {
            if is_large_fn { 8 } else { 4 }
        } else {
            512
        }
    }

    #[cfg(feature = "jit")]
    pub(super) fn maybe_compile_baseline_jit(&mut self, proto_id: u32) {
        if self.jit_compiler.is_none() {
            return;
        }
        self.ensure_proto_ics_fresh(proto_id);
        let idx = proto_id as usize;
        if let Some(e) = self.jit_table.get(idx).and_then(Option::as_ref) {
            if e.no_room_cleanup_epoch == Some(self.code_cleanup_epoch) {
                self.poll_code_reclaim_timer();
                return;
            }
            if e.compiled.is_some()
                || e.disabled
                || e.baseline_unsupported
                || self.is_eviction_blocked(e.evicted_in_cleanup_epoch)
            {
                return;
            }
        }
        if self
            .osr_unboxed_cache
            .iter()
            .any(|(&(p, _), e)| p == proto_id && e.optimized)
            || self
                .osr_boxed_cache
                .iter()
                .any(|(&(p, _, _), e)| p == proto_id && e.optimized)
        {
            return;
        }
        // If this function already ran via Baseline OSR, let its next call
        // hit `try_exec_osr` Tier-2 promotion rather than installing a second
        // whole-function Baseline copy that resets `fast_execs`.
        if self.osr_unboxed_cache.iter().any(|(&(p, _), e)| {
            p == proto_id && !e.disabled && (e.compiled.is_some() || e.bg_pending)
        }) || self.osr_boxed_cache.iter().any(|(&(p, _, _), e)| {
            p == proto_id && !e.disabled && (e.compiled.is_some() || e.bg_pending)
        }) {
            return;
        }
        if self
            .protos
            .get(idx)
            .is_some_and(|p| (p.call_flags & crate::bytecode::CALL_FLAG_TIER1) == 0)
        {
            let captured = self.collect_captured_local_regs(proto_id);
            if let Some(proto) = self.protos.get_mut(idx) {
                if crate::tier1::optimize_proto(proto, &captured) {
                    self.stats.tier1_compilations += 1;
                }
                let (has_loop, benefits, tight) =
                    crate::bytecode::FunctionProto::compute_tier2_flags(&proto.code);
                proto.has_loop = has_loop;
                if has_loop {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_LOOP;
                }
                if benefits {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_BENEFITS_TIER2;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_BENEFITS_TIER2;
                }
                if tight {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_TIGHT_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_TIGHT_LOOP;
                }
            }
        }
        let Some(proto_ic_epoch) = self.protos.get(idx).map(|p| p.ic_epoch) else {
            return;
        };
        let extra_boxed = self.collect_captured_local_regs(proto_id);
        let Some(op_count) = self.protos.get(idx).map(|p| {
            if (p.call_flags
                & (crate::bytecode::CALL_FLAG_HAS_REST | crate::bytecode::CALL_FLAG_HAS_ARGUMENTS))
                != 0
            {
                usize::MAX
            } else {
                p.code.len()
            }
        }) else {
            return;
        };
        if op_count == usize::MAX {
            let idx = proto_id as usize;
            if self.jit_table.len() <= idx {
                self.jit_table.resize_with(idx + 1, || None);
            }
            let entry = self.jit_table[idx].get_or_insert_with(JitTableEntry::default);
            entry.baseline_unsupported = true;
            return;
        }
        let estimate = self.estimate_baseline_code_bytes(op_count);
        if !self.check_jit_code_room(estimate) {
            self.mark_proto_no_room(proto_id);
            return;
        }
        self.ensure_proto_const_strs(proto_id);
        let Some(proto) = self.protos.get(idx) else {
            return;
        };
        let t0 = std::time::Instant::now();
        let outcome = crate::jit::baseline::compile_baseline_for_proto_checked(
            proto,
            proto_id,
            &extra_boxed,
            Some(&mut self.code_arena),
        )
        .map(std::sync::Arc::new);
        let baseline_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(baseline_ns);
        let compiled = match outcome {
            crate::jit::CompileOutcome::Compiled(c) => c,
            crate::jit::CompileOutcome::NoRoom => {
                self.note_jit_no_room();
                self.mark_proto_no_room(proto_id);
                return;
            }
            crate::jit::CompileOutcome::Unsupported => {
                if crate::jit::baseline::compiler::take_last_baseline_panic() {
                    self.stats.jit_compile_panics = self.stats.jit_compile_panics.saturating_add(1);
                }
                self.stats.jit_baseline_rejected += 1;
                if self.jit_table.len() <= idx {
                    self.jit_table.resize_with(idx + 1, || None);
                }
                if let Some(slot) = self.jit_table.get_mut(idx) {
                    let entry = slot.get_or_insert_with(|| JitTableEntry {
                        compiled: None,
                        tier: JitCodeTier::Baseline,
                        deopt_count: 0,
                        disabled: false,
                        compiled_ic_epoch: proto_ic_epoch,
                        recompile_count: 0,
                        optimized: false,
                        fast_execs: 0,
                        bg_pending: false,
                        bg_cancel: None,
                        eviction_count: 0,
                        used: false,
                        last_used_epoch: 0,
                        evicted_in_cleanup_epoch: None,
                        no_room_cleanup_epoch: None,
                        baseline_unsupported: true,
                        deopted_pcs: crate::fxhash::FxHashSet::default(),
                        index_feedback: crate::fxhash::FxHashMap::default(),
                        opt_disabled: false,
                        opt_deopt_count: 0,
                    });
                    entry.baseline_unsupported = true;
                }
                return;
            }
        };
        compiled.note_perf_map(proto.name.as_deref(), proto_id, "baseline");
        let code_size = compiled.code_size();
        self.record_baseline_code_size(op_count, code_size);
        self.record_baseline_compile_cost(code_size, baseline_ns);
        self.heap.enable_fast_meta();
        self.stats.native_jit_compilations += 1;
        self.stats.jit_baseline_compiles += 1;
        if self.jit_stats_enabled {
            self.record_jit_compile_install(
                proto_id,
                crate::vm::CompiledCodeKind::Baseline,
                baseline_ns,
                code_size,
                crate::vm::ReplaceReason::Superseded,
            );
        }
        if self.jit_table.len() <= idx {
            self.jit_table.resize_with(idx + 1, || None);
        }
        if let Some(slot) = self.jit_table.get_mut(idx) {
            let (
                prev_deopt,
                prev_recompile,
                prev_evict,
                prev_bg_pending,
                prev_bg_cancel,
                prev_deopted_pcs,
                prev_index_feedback,
                prev_opt_disabled,
                prev_opt_deopt_count,
            ) = slot.as_mut().map_or_else(
                || {
                    (
                        0,
                        0,
                        0,
                        false,
                        None,
                        crate::fxhash::FxHashSet::default(),
                        crate::fxhash::FxHashMap::default(),
                        false,
                        0,
                    )
                },
                |e| {
                    (
                        e.deopt_count,
                        e.recompile_count,
                        e.eviction_count,
                        e.bg_pending,
                        e.bg_cancel.take(),
                        std::mem::take(&mut e.deopted_pcs),
                        std::mem::take(&mut e.index_feedback),
                        e.opt_disabled,
                        e.opt_deopt_count,
                    )
                },
            );
            *slot = Some(JitTableEntry {
                compiled: Some(compiled),
                tier: JitCodeTier::Baseline,
                deopt_count: prev_deopt,
                disabled: false,
                compiled_ic_epoch: proto_ic_epoch,
                recompile_count: prev_recompile,
                optimized: false,
                fast_execs: 0,
                bg_pending: prev_bg_pending,
                bg_cancel: prev_bg_cancel,
                eviction_count: prev_evict,
                used: true,
                last_used_epoch: self.code_age_epoch,
                evicted_in_cleanup_epoch: None,
                no_room_cleanup_epoch: None,
                baseline_unsupported: false,
                deopted_pcs: prev_deopted_pcs,
                index_feedback: prev_index_feedback,
                opt_disabled: prev_opt_disabled,
                opt_deopt_count: prev_opt_deopt_count,
            });
        }
        self.update_direct_call_target(proto_id);
    }

    #[cfg(feature = "jit")]
    pub(super) fn maybe_compile_native_jit(&mut self, proto_id: u32) {
        self.ensure_proto_ics_fresh(proto_id);
        let idx = proto_id as usize;
        if self
            .protos
            .get(idx)
            .is_some_and(|p| (p.call_flags & crate::bytecode::CALL_FLAG_TIER1) == 0)
        {
            let captured = self.collect_captured_local_regs(proto_id);
            if let Some(proto) = self.protos.get_mut(idx) {
                if crate::tier1::optimize_proto(proto, &captured) {
                    self.stats.tier1_compilations += 1;
                }
                let (has_loop, benefits, tight) =
                    crate::bytecode::FunctionProto::compute_tier2_flags(&proto.code);
                proto.has_loop = has_loop;
                if has_loop {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_LOOP;
                }
                if benefits {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_BENEFITS_TIER2;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_BENEFITS_TIER2;
                }
                if tight {
                    proto.call_flags |= crate::bytecode::CALL_FLAG_HAS_TIGHT_LOOP;
                } else {
                    proto.call_flags &= !crate::bytecode::CALL_FLAG_HAS_TIGHT_LOOP;
                }
            }
        }
        let Some((proto_ic_epoch, is_large_fn, has_loop, code_len, _proto_hotness)) =
            self.protos.get(idx).map(|p| {
                (
                    p.ic_epoch,
                    p.code.len() > 512 || p.reg_count > 64,
                    (p.call_flags & crate::bytecode::CALL_FLAG_HAS_LOOP) != 0,
                    p.code.len(),
                    p.hotness,
                )
            })
        else {
            return;
        };
        let bl_unsupported = self
            .jit_table
            .get(idx)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.baseline_unsupported);
        if !self.sync_jit
            && self.baseline_threshold != u32::MAX
            && !bl_unsupported
            && self
                .protos
                .get(idx)
                .is_some_and(|p| !Self::proto_benefits_from_tier2(p))
        {
            return;
        }
        let max_recompiles = if is_large_fn || code_len > 256 {
            1
        } else if code_len > 200 {
            2
        } else {
            MAX_JIT_RECOMPILES
        };
        let scalar_repl_guard = self.scalar_repl_guard();
        let string_proto_guard = self
            .string_proto_cell()
            .map(crate::vm::ValidityCellGuard::capture);
        let virtual_alloc_clean = self.is_virtual_alloc_proto_clean();
        if let Some(entry) = self.jit_table.get(idx).and_then(Option::as_ref) {
            if entry.no_room_cleanup_epoch == Some(self.code_cleanup_epoch) {
                self.poll_code_reclaim_timer();
                return;
            }
            if self.is_eviction_blocked(entry.evicted_in_cleanup_epoch) || entry.disabled {
                return;
            }
            if entry.compiled.is_some() {
                let is_baseline = entry.tier == JitCodeTier::Baseline;
                let fast_execs = entry.fast_execs;
                let ic_stale = !is_baseline
                    && entry.compiled_ic_epoch != proto_ic_epoch
                    && entry.recompile_count < max_recompiles
                    && (!entry.optimized || entry.used || self.sync_jit);
                let tier_up = if is_baseline {
                    !entry.optimized
                        && self.baseline_tier_up_ready(proto_id, has_loop, code_len, fast_execs)
                } else {
                    !entry.optimized && fast_execs >= Self::tier_up_threshold(has_loop, is_large_fn)
                };
                let needs_recompile = (self.sync_jit || !entry.bg_pending) && (ic_stale || tier_up);
                if !needs_recompile {
                    return;
                }
            } else if !self.sync_jit && entry.bg_pending {
                return;
            }
        }
        if let Some(entry) = self.jit_table.get(idx).and_then(Option::as_ref)
            && entry.compiled.is_some()
        {
            let is_baseline = entry.tier == JitCodeTier::Baseline;
            let fast_execs = entry.fast_execs;
            let ic_stale = !is_baseline
                && entry.compiled_ic_epoch != proto_ic_epoch
                && entry.recompile_count < max_recompiles
                && (!entry.optimized || entry.used || self.sync_jit);
            let tier_up = if is_baseline {
                !entry.optimized
                    && self.baseline_tier_up_ready(proto_id, has_loop, code_len, fast_execs)
            } else {
                !entry.optimized && fast_execs >= Self::tier_up_threshold(has_loop, is_large_fn)
            };
            let mut optimize = if is_baseline {
                true
            } else {
                tier_up || entry.optimized
            };
            if self.sync_jit && optimize && !self.can_spend_sync_tier2_budget() {
                if ic_stale || is_baseline {
                    optimize = false;
                } else {
                    return;
                }
            }
            let extra_boxed = self.collect_captured_local_regs(proto_id);
            let has_osr = is_baseline
                && optimize
                && has_loop
                && !is_large_fn
                && (self
                    .osr_unboxed_cache
                    .iter()
                    .any(|(&(p, _), e)| p == proto_id && e.compiled.is_some())
                    || self
                        .osr_boxed_cache
                        .iter()
                        .any(|(&(p, _, _), e)| p == proto_id && e.compiled.is_some()));
            let use_sync_tier2 = self.sync_jit
                || (has_osr && self.frames.len() <= 1 && self.can_spend_sync_tier2_budget());
            if !use_sync_tier2 {
                self.poll_bg_compilations();
                let priority = if is_baseline && optimize {
                    2
                } else if optimize && (has_loop || fast_execs >= 512) {
                    1
                } else {
                    0
                };
                self.enqueue_bg_compile(
                    crate::jit::bg::BgJobKind::WholeFn { proto_id },
                    priority,
                    optimize,
                    extra_boxed,
                );
                return;
            }
            let op_count = self.protos.get(idx).map_or(0, |p| p.code.len());
            let estimate = self.estimate_cranelift_code_bytes(op_count);
            if !self.check_jit_code_room(estimate) {
                self.mark_proto_no_room(proto_id);
                return;
            }
            self.ensure_proto_const_strs(proto_id);
            let t0 = std::time::Instant::now();
            let outcome = match (self.jit_compiler.as_mut(), self.protos.get(idx)) {
                (Some(compiler), Some(proto)) => {
                    let empty_deopted = crate::fxhash::FxHashSet::default();
                    let empty_index_fb = crate::fxhash::FxHashMap::default();
                    let (deopted_pcs, index_feedback) = self
                        .jit_table
                        .get(idx)
                        .and_then(Option::as_ref)
                        .map_or((&empty_deopted, &empty_index_fb), |e| {
                            (&e.deopted_pcs, &e.index_feedback)
                        });
                    let allow_opt = self
                        .jit_table
                        .get(idx)
                        .and_then(Option::as_ref)
                        .is_none_or(|e| !e.opt_disabled);
                    compiler
                        .compile_with_boxed_checked(
                            proto,
                            &extra_boxed,
                            deopted_pcs,
                            index_feedback,
                            &self.protos,
                            &self.proto_global_ic,
                            &scalar_repl_guard,
                            string_proto_guard.as_ref(),
                            virtual_alloc_clean,
                            self.fuel < (u64::MAX / 2),
                            optimize,
                            allow_opt,
                            Some(&mut self.code_arena),
                        )
                        .map(std::sync::Arc::new)
                }
                _ => crate::jit::CompileOutcome::Unsupported,
            };
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(elapsed_ns);
            self.stats.jit_fg_compile_ns = self.stats.jit_fg_compile_ns.saturating_add(elapsed_ns);
            self.stats.jit_cranelift_compile_ns = self
                .stats
                .jit_cranelift_compile_ns
                .saturating_add(elapsed_ns);
            self.stats.jit_fg_cranelift_compiles =
                self.stats.jit_fg_cranelift_compiles.saturating_add(1);
            if optimize {
                self.record_sync_tier2_ns(elapsed_ns);
            }
            let mut fg_opt_refusal = None;
            let recompiled = match outcome {
                crate::jit::CompileOutcome::Compiled(new_fn) => {
                    self.record_cranelift_code_size(op_count, new_fn.code_size());
                    let stats = new_fn.inline_stats();
                    if optimize && !stats.used_opt {
                        fg_opt_refusal = stats.opt_refusal;
                    }
                    self.record_inline_stats(stats);
                    self.heap.enable_fast_meta();
                    self.stats.native_jit_compilations += 1;
                    if optimize {
                        self.stats.jit_tier2_compiles += 1;
                        let compile_us = elapsed_ns / 1_000;
                        if new_fn.used_opt() {
                            self.stats.opt_compiles += 1;
                            self.stats.opt_compile_us =
                                self.stats.opt_compile_us.saturating_add(compile_us);
                        } else {
                            self.stats.legacy_tier2_compiles += 1;
                            self.stats.legacy_tier2_compile_us = self
                                .stats
                                .legacy_tier2_compile_us
                                .saturating_add(compile_us);
                        }
                    } else {
                        self.stats.jit_tier1_compiles += 1;
                    }
                    Some(new_fn)
                }
                crate::jit::CompileOutcome::NoRoom => {
                    self.note_jit_no_room();
                    self.mark_proto_no_room(proto_id);
                    return;
                }
                crate::jit::CompileOutcome::Unsupported => {
                    let stats = self
                        .jit_compiler
                        .as_ref()
                        .map(|c| c.last_inline_stats())
                        .unwrap_or_default();
                    if stats.compile_panicked {
                        self.stats.jit_compile_panics =
                            self.stats.jit_compile_panics.saturating_add(1);
                    }
                    let refusal = stats.opt_refusal;
                    if optimize {
                        fg_opt_refusal = refusal;
                    }
                    self.record_opt_refusal(refusal);
                    self.stats.jit_compile_failures += 1;
                    None
                }
            };
            let jit_active = self.jit_ctx_depth > 0 || self.frames.has_jit_frames();
            let mut fg_installed_stats = None;
            if let Some(Some(entry)) = self.jit_table.get_mut(idx) {
                if let Some(new_fn) = recompiled {
                    let new_bytes = new_fn.code_size();
                    let used_opt = new_fn.used_opt();
                    let is_first_install =
                        entry.compiled.is_none() || (optimize && !entry.optimized);
                    Self::replace_jit_compiled(
                        &mut entry.compiled,
                        Some(new_fn),
                        jit_active,
                        &mut self.jit_retired_code,
                    );
                    self.jit_code_ranges.borrow_mut().invalidate();
                    entry.tier = if optimize {
                        JitCodeTier::CraneliftSpeed
                    } else {
                        JitCodeTier::CraneliftFast
                    };
                    entry.optimized = optimize;
                    if optimize {
                        if used_opt {
                            if self.jit_stats_enabled {
                                self.opt_refusals.remove(&proto_id);
                            }
                        } else if let Some(refusal) = fg_opt_refusal
                            && self.jit_stats_enabled
                        {
                            self.opt_refusals.entry(proto_id).or_insert(refusal);
                        }
                    }
                    if !is_first_install {
                        entry.recompile_count = entry.recompile_count.saturating_add(1);
                    }
                    entry.last_used_epoch = self.code_age_epoch;
                    entry.no_room_cleanup_epoch = None;
                    if self.jit_stats_enabled {
                        let kind = if optimize {
                            crate::vm::CompiledCodeKind::Tier2
                        } else {
                            crate::vm::CompiledCodeKind::Tier1
                        };
                        let replace_reason = if optimize {
                            crate::vm::ReplaceReason::Tier2Upgrade
                        } else {
                            crate::vm::ReplaceReason::Superseded
                        };
                        fg_installed_stats = Some((kind, new_bytes, replace_reason));
                    }
                } else {
                    entry.optimized = true;
                    entry.recompile_count = max_recompiles;
                    if let Some(refusal) = fg_opt_refusal
                        && self.jit_stats_enabled
                    {
                        self.opt_refusals.entry(proto_id).or_insert(refusal);
                    }
                    if entry.compiled.is_none() {
                        entry.disabled = true;
                    }
                }
                entry.compiled_ic_epoch = proto_ic_epoch;
            }
            if let Some((kind, new_bytes, replace_reason)) = fg_installed_stats {
                self.record_jit_compile_install(
                    proto_id,
                    kind,
                    elapsed_ns,
                    new_bytes,
                    replace_reason,
                );
            }
            self.update_direct_call_target(proto_id);
            return;
        }
        let extra_boxed = self.collect_captured_local_regs(proto_id);
        if !self.sync_jit {
            self.poll_bg_compilations();
            let optimize = true;
            let priority = if optimize { 1 } else { 0 };
            self.enqueue_bg_compile(
                crate::jit::bg::BgJobKind::WholeFn { proto_id },
                priority,
                optimize,
                extra_boxed,
            );
            return;
        }
        let op_count = self.protos.get(idx).map_or(0, |p| p.code.len());
        let estimate = self.estimate_cranelift_code_bytes(op_count);
        if !self.check_jit_code_room(estimate) {
            self.mark_proto_no_room(proto_id);
            return;
        }
        self.ensure_proto_const_strs(proto_id);
        let Some(compiler) = self.jit_compiler.as_mut() else {
            return;
        };
        let Some(proto) = self.protos.get(idx) else {
            return;
        };
        let optimize = false;
        let t0 = std::time::Instant::now();
        let empty_deopted = crate::fxhash::FxHashSet::default();
        let empty_index_fb = crate::fxhash::FxHashMap::default();
        let (deopted_pcs, index_feedback) = self
            .jit_table
            .get(idx)
            .and_then(Option::as_ref)
            .map_or((&empty_deopted, &empty_index_fb), |e| {
                (&e.deopted_pcs, &e.index_feedback)
            });
        let allow_opt = self
            .jit_table
            .get(idx)
            .and_then(Option::as_ref)
            .is_none_or(|e| !e.opt_disabled);
        let outcome = compiler
            .compile_with_boxed_checked(
                proto,
                &extra_boxed,
                deopted_pcs,
                index_feedback,
                &self.protos,
                &self.proto_global_ic,
                &scalar_repl_guard,
                string_proto_guard.as_ref(),
                virtual_alloc_clean,
                self.fuel < (u64::MAX / 2),
                optimize,
                allow_opt,
                Some(&mut self.code_arena),
            )
            .map(std::sync::Arc::new);
        let fg_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats.jit_compile_ns = self.stats.jit_compile_ns.saturating_add(fg_ns);
        self.stats.jit_fg_compile_ns = self.stats.jit_fg_compile_ns.saturating_add(fg_ns);
        self.stats.jit_cranelift_compile_ns =
            self.stats.jit_cranelift_compile_ns.saturating_add(fg_ns);
        self.stats.jit_fg_cranelift_compiles =
            self.stats.jit_fg_cranelift_compiles.saturating_add(1);
        let mut fg_panicked = false;
        let compiled = match outcome {
            crate::jit::CompileOutcome::Compiled(c) => {
                let code_size = c.code_size();
                self.record_cranelift_code_size(op_count, code_size);
                self.record_cranelift_compile_cost(code_size, fg_ns);
                self.record_inline_stats(c.inline_stats());
                self.heap.enable_fast_meta();
                self.stats.native_jit_compilations += 1;
                self.stats.jit_tier1_compiles += 1;
                if self.jit_stats_enabled {
                    self.record_jit_compile_install(
                        proto_id,
                        crate::vm::CompiledCodeKind::Tier1,
                        fg_ns,
                        code_size,
                        crate::vm::ReplaceReason::Superseded,
                    );
                }
                Some(c)
            }
            crate::jit::CompileOutcome::NoRoom => {
                self.note_jit_no_room();
                self.mark_proto_no_room(proto_id);
                return;
            }
            crate::jit::CompileOutcome::Unsupported => {
                let stats = self
                    .jit_compiler
                    .as_ref()
                    .map(|c| c.last_inline_stats())
                    .unwrap_or_default();
                if stats.compile_panicked {
                    fg_panicked = true;
                    self.stats.jit_compile_panics = self.stats.jit_compile_panics.saturating_add(1);
                }
                let refusal = stats.opt_refusal;
                self.record_opt_refusal(refusal);
                self.record_proto_opt_refusal(proto_id, refusal);
                self.stats.jit_compile_failures += 1;
                None
            }
        };
        let compiled_ok = compiled.is_some();
        if self.jit_table.len() <= idx {
            self.jit_table.resize_with(idx + 1, || None);
        }
        let last_used_epoch = if compiled_ok { self.code_age_epoch } else { 0 };
        if let Some(slot) = self.jit_table.get_mut(idx) {
            if !compiled_ok
                && fg_panicked
                && let Some(entry) = slot.as_mut()
                && entry.compiled.is_some()
            {
                Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                if optimize {
                    entry.optimized = true;
                    entry.opt_disabled = true;
                }
                entry.recompile_count = u8::MAX;
                entry.compiled_ic_epoch = proto_ic_epoch;
                return;
            }
            let (
                prev_deopt,
                prev_recompile,
                prev_baseline_unsupported,
                prev_evict,
                prev_deopted_pcs,
                prev_index_feedback,
                prev_opt_disabled,
                prev_opt_deopt_count,
            ) = slot.as_mut().map_or_else(
                || {
                    (
                        0,
                        0,
                        false,
                        0,
                        crate::fxhash::FxHashSet::default(),
                        crate::fxhash::FxHashMap::default(),
                        false,
                        0,
                    )
                },
                |e| {
                    (
                        e.deopt_count,
                        e.recompile_count,
                        e.baseline_unsupported,
                        e.eviction_count,
                        std::mem::take(&mut e.deopted_pcs),
                        std::mem::take(&mut e.index_feedback),
                        e.opt_disabled,
                        e.opt_deopt_count,
                    )
                },
            );
            if let Some(old) = slot.as_mut() {
                Self::cancel_entry_bg_job(&mut old.bg_cancel);
            }
            *slot = Some(JitTableEntry {
                compiled,
                tier: if optimize {
                    JitCodeTier::CraneliftSpeed
                } else {
                    JitCodeTier::CraneliftFast
                },
                deopt_count: prev_deopt,
                disabled: !compiled_ok,
                compiled_ic_epoch: proto_ic_epoch,
                recompile_count: prev_recompile,
                optimized: false,
                fast_execs: 0,
                bg_pending: false,
                bg_cancel: None,
                eviction_count: prev_evict,
                used: true,
                last_used_epoch,
                evicted_in_cleanup_epoch: None,
                no_room_cleanup_epoch: None,
                baseline_unsupported: prev_baseline_unsupported,
                deopted_pcs: prev_deopted_pcs,
                index_feedback: prev_index_feedback,
                opt_disabled: prev_opt_disabled,
                opt_deopt_count: prev_opt_deopt_count,
            });
        }
        self.update_direct_call_target(proto_id);
        if compiled_ok
            && !is_large_fn
            && self.bg_in_flight < crate::jit::bg::MAX_BG_IN_FLIGHT_PER_REALM
        {
            self.enqueue_bg_compile(
                crate::jit::bg::BgJobKind::WholeFn { proto_id },
                1,
                true,
                extra_boxed,
            );
        }
    }

    /// Materializes omitted `PushTry`/`PopTry` handlers onto `frame_idx`'s `try_stack`
    /// so interpreter resumption or exception unwinding observes the exact handler stack
    /// active before `proto.code[resume_pc]`.
    #[cfg(feature = "jit")]
    pub(crate) fn sync_omitted_try_stack(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        resume_pc: u32,
    ) {
        let Some(active) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.try_stack_at_pc(resume_pc))
        else {
            return;
        };
        let context = self.frames.get(frame_idx).and_then(|f| f.context());
        if active.is_empty() {
            if let Some(extras) = self.frames.extras_mut(frame_idx) {
                extras.try_stack.clear();
            }
            return;
        }
        if let Some(extras) = self.frames.extras_or_alloc(frame_idx) {
            let with_depth = extras.with_stack.len();
            extras.try_stack.clear();
            for range in active {
                extras.try_stack.push(TryHandler {
                    catch_target: range.catch_target,
                    catch_reg: range.catch_reg,
                    finally_target: range.finally_target,
                    with_depth,
                    context,
                });
            }
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn resume_direct_child_bailout(
        &mut self,
        proto_id: u32,
        reg_base: usize,
        reg_count: usize,
        resume_pc: u32,
        this_val: JsValue,
    ) -> EcmaResult<JsValue> {
        let omit_try_ops = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .and_then(|e| e.compiled.as_ref())
            .is_some_and(|c| c.omit_try_ops());
        let new_index_fb =
            self.record_index_feedback(proto_id, resume_pc, reg_base, crate::jit::DeoptKind::Other);
        let mut disable_direct = false;
        let mut retired = None;
        let mut should_recompile = false;
        let mut fallback_baseline = false;
        let mut baseline_unsupported = false;
        if let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize)
            && entry.tier != JitCodeTier::Baseline
        {
            baseline_unsupported = entry.baseline_unsupported;
            let used_opt = entry.compiled.as_ref().is_some_and(|c| c.used_opt());
            if used_opt {
                let newly_deopted = entry.deopted_pcs.insert(resume_pc) || new_index_fb;
                if newly_deopted && entry.recompile_count < MAX_JIT_RECOMPILES {
                    retired = entry.compiled.take();
                    entry.optimized = false;
                    entry.bg_pending = false;
                    entry.recompile_count = entry.recompile_count.saturating_add(1);
                    entry.deopt_count = 0;
                    disable_direct = true;
                    should_recompile = true;
                } else {
                    entry.opt_deopt_count = entry.opt_deopt_count.saturating_add(1);
                    if entry.opt_deopt_count >= 2 {
                        entry.opt_disabled = true;
                        retired = entry.compiled.take();
                        entry.optimized = false;
                        entry.bg_pending = false;
                        entry.deopt_count = 0;
                        entry.recompile_count = 0;
                        entry.disabled = false;
                        disable_direct = true;
                        should_recompile = true;
                    } else {
                        retired = entry.compiled.take();
                        entry.optimized = false;
                        entry.bg_pending = false;
                        entry.recompile_count = entry.recompile_count.saturating_add(1);
                        entry.deopt_count = 0;
                        disable_direct = true;
                        should_recompile = true;
                    }
                }
            } else {
                let newly_deopted = entry.deopted_pcs.insert(resume_pc) || new_index_fb;
                if newly_deopted
                    && entry.recompile_count < MAX_JIT_RECOMPILES
                    && entry.compiled.is_some()
                {
                    retired = entry.compiled.take();
                    entry.optimized = false;
                    entry.bg_pending = false;
                    entry.recompile_count = entry.recompile_count.saturating_add(1);
                    entry.deopt_count = 0;
                    disable_direct = true;
                    should_recompile = true;
                } else {
                    entry.deopt_count = entry.deopt_count.saturating_add(1);
                    if entry.deopt_count >= MAX_JIT_DEOPTS {
                        if self.baseline_threshold != u32::MAX && !entry.baseline_unsupported {
                            retired = entry.compiled.take();
                            entry.disabled = false;
                            entry.optimized = false;
                            entry.opt_disabled = true;
                            entry.bg_pending = false;
                            Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                            entry.tier = JitCodeTier::Baseline;
                            disable_direct = true;
                            fallback_baseline = true;
                        } else {
                            entry.disabled = true;
                            disable_direct = true;
                        }
                    }
                }
            }
        }
        if let Some(old) = retired {
            self.jit_retired_code.push(old);
            self.jit_code_ranges.borrow_mut().invalidate();
        }
        if disable_direct {
            self.disable_direct_call_target(proto_id);
        }
        if fallback_baseline {
            self.maybe_compile_baseline_jit(proto_id);
            if self
                .jit_table
                .get(proto_id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.compiled.is_none())
                && let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize)
            {
                entry.disabled = true;
            }
        } else if should_recompile && !self.sync_jit {
            if self.baseline_threshold != u32::MAX && !baseline_unsupported {
                self.maybe_compile_baseline_jit(proto_id);
            }
            self.enqueue_bg_compile(
                crate::jit::bg::BgJobKind::WholeFn { proto_id },
                1,
                true,
                Vec::new(),
            );
        }
        // Turn the child's JIT frame into an interpreter frame in place. The registers
        // the child already wrote at `reg_base` stay as they are.
        let top = self.frames.len().checked_sub(1).filter(|&i| {
            self.frames
                .get(i)
                .is_some_and(|f| f.is_jit() && f.proto_id == proto_id && f.reg_base == reg_base)
        });
        let frame_idx = match top.and_then(|i| self.frames.get_mut(i).map(|f| (i, f))) {
            Some((idx, f)) => {
                f.flags &= !crate::vm::FRAME_JIT;
                f.ip = resume_pc as usize;
                f.reg_count = reg_count;
                f.this_val = this_val;
                idx
            }
            None => {
                let mut frame = Frame::new(proto_id, reg_base, reg_count, this_val);
                frame.ip = resume_pc as usize;
                self.push_raw_frame(frame)?
            }
        };
        if omit_try_ops {
            self.sync_omitted_try_stack(frame_idx, proto_id, resume_pc);
        }
        let res = self.run_frame_loop(frame_idx).map(|exit| match exit {
            FrameExit::Return(v) => v,
            FrameExit::SuspendedAsync(p) => JsValue::from_handle(p),
            FrameExit::SuspendedYield { value, .. } => value,
        });
        let _ = self.pop_frame();
        res
    }

    /// Handles an exception thrown inside a direct-called JIT child that has an active
    /// `try`/`catch`/`finally` handler on its `try_stack`.
    #[cfg(feature = "jit")]
    pub(crate) fn resume_direct_child_error(
        &mut self,
        top: usize,
        reg_count: usize,
        this_val: JsValue,
        err: EcmaError,
    ) -> EcmaResult<JsValue> {
        if let Some(f) = self.frames.get_mut(top) {
            f.flags &= !crate::vm::FRAME_JIT;
            f.reg_count = reg_count;
            f.this_val = this_val;
        }
        let caught = self.handle_exception(top, &err)?;
        if !caught {
            let _ = self.pop_frame();
            return Err(err);
        }
        let res = self.run_frame_loop(top).map(|exit| match exit {
            FrameExit::Return(v) => v,
            FrameExit::SuspendedAsync(p) => JsValue::from_handle(p),
            FrameExit::SuspendedYield { value, .. } => value,
        });
        let _ = self.pop_frame();
        res
    }

    /// Lazily allocates the persistent `Box<JitContext>` owned by `Vm` and caches `typeof_bits`.
    #[cfg(feature = "jit")]
    #[inline]
    fn ensure_jit_ctx_initialized(&mut self) -> Option<()> {
        if self.jit_ctx.is_some() {
            return Some(());
        }
        let typeof_bits = self.ensure_typeof_bits()?;
        let ascii_chars_ptr = self.ensure_ascii_char_bits()?;
        let arena_mask = self.heap.arena_mask();
        let arena_base = self.heap.arena_base_mut();
        let vm_ptr = std::ptr::from_mut(self);
        let global_epoch_ptr = std::ptr::addr_of!(self.heap.global_value_epoch);
        let global_struct_epoch_ptr = std::ptr::addr_of!(self.heap.global_struct_epoch);
        let scalar_repl_ver_ptr = self.cur_realm.scalar_repl_cell.version_ptr();
        let for_in_ver_ptr = std::ptr::addr_of!(self.cur_realm.for_in_proto_ver);
        let string_proto_ver_ptr = self
            .string_proto_cell()
            .map_or_else(crate::vm::invalid_cell_version_ptr, |c| c.version_ptr());
        let array_props_len_ptr = std::ptr::addr_of!(self.array_props_len);
        let iteration_intact_ptr = std::ptr::addr_of!(self.cur_realm.iteration_intact);
        let fast_array_iters_ptr = self.cur_realm.fast_array_iters.as_mut_ptr();
        let reg_top_ptr = std::ptr::addr_of_mut!(self.reg_top);
        self.sync_fn_call_apply_bits();
        let builtin_fn_bits = self.cur_realm.builtin_fn_bits;
        let fn_call_bits = self.cur_realm.fn_call_bits;
        let fn_apply_bits = self.cur_realm.fn_apply_bits;
        let weakmap_get_bits = self.cur_realm.weakmap_get_bits;
        let global_this_bits = self.cur_realm.global_this.to_bits();
        let alloc = self
            .heap
            .jit_alloc_state(self.cur_realm.object_proto, self.cur_realm.array_proto);
        let stop_word_ptr = self.stop_word_ptr();
        let mega_prop_cache_ptr = self.mega_prop_cache.as_ptr();
        let mut ctx = Box::new(crate::jit::JitContext::new_persistent(
            vm_ptr,
            typeof_bits,
            ascii_chars_ptr,
            builtin_fn_bits,
            fn_call_bits,
            fn_apply_bits,
            weakmap_get_bits,
            global_epoch_ptr,
            global_struct_epoch_ptr,
            scalar_repl_ver_ptr,
            for_in_ver_ptr,
            string_proto_ver_ptr,
            array_props_len_ptr,
            reg_top_ptr,
            iteration_intact_ptr,
            fast_array_iters_ptr,
            global_this_bits,
            arena_base,
            arena_mask,
            alloc,
            stop_word_ptr,
            mega_prop_cache_ptr,
        ));
        let (global_lex_ptr, global_lex_len) = self.global_lex_raw();
        ctx.global_lex_ptr = global_lex_ptr;
        ctx.global_lex_len = global_lex_len;
        let (global_dict_entries_ptr, global_dict_entries_len) = self.global_dict_entries_raw();
        ctx.global_dict_entries_ptr = global_dict_entries_ptr;
        ctx.global_dict_entries_len = global_dict_entries_len;
        ctx.realm_index = self.current_realm.index();
        ctx.string_proto_idx = self.cur_realm.string_proto.map_or(0, Handle::index);
        ctx.symbol_proto_idx = self.cur_realm.symbol_proto.map_or(0, Handle::index);
        ctx.function_proto_idx = self.fn_default_proto(false, false).map_or(0, Handle::index);
        ctx.obj_has_own_prop_bits = self.current_obj_has_own_prop_bits();
        ctx.object_proto_clean = u32::from(self.is_virtual_alloc_proto_clean());
        ctx.shape_enum_arrays_ptr = self.shape_enum_arrays.as_ptr();
        ctx.shape_enum_arrays_len = self.shape_enum_arrays.len();
        ctx.small_int_strs_ptr = self.small_int_strs.as_ptr();
        ctx.object_proto_idx = self.cur_realm.object_proto.map_or(0, Handle::index);
        ctx.for_in_proto_clean =
            u32::from(self.proto_chain_has_no_enum_keys(self.cur_realm.object_proto));
        self.jit_ctx = Some(ctx);
        Some(())
    }

    /// Synchronizes all per-realm cached pointers/values inside `self.jit_ctx` after a realm switch.
    #[cfg(feature = "jit")]
    pub(crate) fn sync_jit_ctx_realm(&mut self) {
        if self.jit_ctx.is_none() {
            return;
        }
        let string_proto_ver_ptr = self
            .string_proto_cell()
            .map_or_else(crate::vm::invalid_cell_version_ptr, |c| c.version_ptr());
        self.sync_fn_call_apply_bits();
        let realm_index = self.current_realm.index();
        let global_epoch_ptr = std::ptr::addr_of!(self.heap.global_value_epoch);
        let global_struct_epoch_ptr = std::ptr::addr_of!(self.heap.global_struct_epoch);
        let scalar_repl_ver_ptr = self.cur_realm.scalar_repl_cell.version_ptr();
        let for_in_ver_ptr = std::ptr::addr_of!(self.cur_realm.for_in_proto_ver);
        let iteration_intact_ptr = std::ptr::addr_of!(self.cur_realm.iteration_intact);
        let fast_array_iters_ptr = self.cur_realm.fast_array_iters.as_mut_ptr();
        let builtin_fn_bits = self.cur_realm.builtin_fn_bits;
        let fn_call_bits = self.cur_realm.fn_call_bits;
        let fn_apply_bits = self.cur_realm.fn_apply_bits;
        let weakmap_get_bits = self.cur_realm.weakmap_get_bits;
        let global_this_bits = self.cur_realm.global_this.to_bits();
        let object_proto = self
            .cur_realm
            .object_proto
            .map_or(0, |h| u64::from(h.index()));
        let array_proto = self
            .cur_realm
            .array_proto
            .map_or(0, |h| u64::from(h.index()));
        let string_proto_idx = self.cur_realm.string_proto.map_or(0, Handle::index);
        let symbol_proto_idx = self.cur_realm.symbol_proto.map_or(0, Handle::index);
        let function_proto_idx = self.fn_default_proto(false, false).map_or(0, Handle::index);
        let obj_has_own_prop_bits = self.current_obj_has_own_prop_bits();
        let object_proto_clean = u32::from(self.is_virtual_alloc_proto_clean());
        let (global_lex_ptr, global_lex_len) = self.global_lex_raw();
        let (global_dict_entries_ptr, global_dict_entries_len) = self.global_dict_entries_raw();
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.global_lex_ptr = global_lex_ptr;
            ctx.global_lex_len = global_lex_len;
            ctx.global_dict_entries_ptr = global_dict_entries_ptr;
            ctx.global_dict_entries_len = global_dict_entries_len;
            ctx.realm_index = realm_index;
            ctx.global_epoch_ptr = global_epoch_ptr;
            ctx.global_struct_epoch_ptr = global_struct_epoch_ptr;
            ctx.scalar_repl_ver_ptr = scalar_repl_ver_ptr;
            ctx.for_in_ver_ptr = for_in_ver_ptr;
            ctx.string_proto_ver_ptr = string_proto_ver_ptr;
            ctx.string_proto_idx = string_proto_idx;
            ctx.symbol_proto_idx = symbol_proto_idx;
            ctx.function_proto_idx = function_proto_idx;
            ctx.iteration_intact_ptr = iteration_intact_ptr;
            ctx.fast_array_iters_ptr = fast_array_iters_ptr;
            ctx.builtin_fn_bits = builtin_fn_bits;
            ctx.fn_call_bits = fn_call_bits;
            ctx.fn_apply_bits = fn_apply_bits;
            ctx.weakmap_get_bits = weakmap_get_bits;
            ctx.global_this_bits = global_this_bits;
            ctx.alloc.object_proto = object_proto;
            ctx.alloc.array_proto = array_proto;
            ctx.obj_has_own_prop_bits = obj_has_own_prop_bits;
            ctx.object_proto_clean = object_proto_clean;
        }
    }

    /// Configures the persistent `JitContext` for a native JIT or OSR entry.
    ///
    /// Saves dynamic per-entry fields when nested so re-entrant calls restore the outer frame.
    #[cfg(feature = "jit")]
    #[allow(clippy::too_many_arguments)]
    fn begin_jit_entry(
        &mut self,
        saved_out: &mut bool,
        frame_idx: usize,
        proto_id: u32,
        reg_base: usize,
        reg_count: usize,
        this_bits: u64,
        context_bits: u64,
        resume_pc: u32,
        baseline_osr_budget: u64,
    ) -> *mut crate::jit::JitContext {
        let was_nested = self.jit_ctx_depth > 0;
        if was_nested {
            self.stats.jit_exit_reentry_from_jit += 1;
            if self.jit_stats_enabled {
                let caller = self.jit_reentry_caller;
                self.record_jit_reentry_caller(caller);
            }
        }
        self.jit_ctx_depth += 1;

        let (global_ics_ptr, global_ics_len) = self.global_ic_raw(proto_id);
        let (global_lex_ptr, global_lex_len) = self.global_lex_raw();
        let (global_dict_entries_ptr, global_dict_entries_len) = self.global_dict_entries_raw();
        let reg_stack_base_ptr = self.reg_stack.as_mut_ptr().cast::<u64>();
        let reg_stack_cap = self.reg_stack.len();
        let vm_frames_depth = self.frames.len() as u32;
        let fuel = self.fuel;
        let vm_ptr_addr = std::ptr::from_ref(self) as usize;
        let realm_index = self.current_realm.index();
        let gc_runs = self.heap.gc_runs();
        let global_epoch = self.heap.global_value_epoch;
        let scalar_repl_ver = self.cur_realm.scalar_repl_cell.version();
        let max_call_depth = self.max_call_depth;
        let need_vm_init = self.jit_cache_vm_ptr != vm_ptr_addr
            || self.jit_cache_realm_index != realm_index
            || self.jit_cache_gc_runs != gc_runs
            || self.jit_cache_global_epoch != global_epoch
            || self.jit_cache_scalar_repl_ver != u64::from(scalar_repl_ver);
        let need_frame_stack =
            self.jit_cache_vm_ptr != vm_ptr_addr || self.jit_cache_max_call_depth != max_call_depth;
        let frame_stack = if need_frame_stack {
            Some(self.frames.prepare_jit(max_call_depth))
        } else {
            None
        };
        let outer_ptrs = if need_vm_init {
            let string_proto_ver_ptr = self
                .string_proto_cell()
                .map_or_else(crate::vm::invalid_cell_version_ptr, |c| c.version_ptr());
            self.sync_fn_call_apply_bits();
            Some((
                std::ptr::addr_of!(self.heap.global_value_epoch),
                std::ptr::addr_of!(self.heap.global_struct_epoch),
                self.cur_realm.scalar_repl_cell.version_ptr(),
                std::ptr::addr_of!(self.cur_realm.for_in_proto_ver),
                string_proto_ver_ptr,
                std::ptr::addr_of!(self.array_props_len),
                std::ptr::addr_of_mut!(self.reg_top),
                std::ptr::addr_of!(self.cur_realm.iteration_intact),
                self.cur_realm.fast_array_iters.as_mut_ptr(),
                self.cur_realm.builtin_fn_bits,
                self.cur_realm.fn_call_bits,
                self.cur_realm.fn_apply_bits,
                self.cur_realm.weakmap_get_bits,
                self.cur_realm
                    .object_proto
                    .map_or(0, |h| u64::from(h.index())),
                self.cur_realm.string_proto.map_or(0, Handle::index),
                self.cur_realm.symbol_proto.map_or(0, Handle::index),
                self.fn_default_proto(false, false).map_or(0, Handle::index),
                self.current_obj_has_own_prop_bits(),
                u32::from(self.is_virtual_alloc_proto_clean()),
                self.cur_realm.global_this.to_bits(),
                self.mega_prop_cache.as_ptr(),
            ))
        } else {
            None
        };
        let (fast_meta_ptr, fast_meta_len) = self.heap.fast_meta_raw();
        let inline_slots_ptr = self.heap.inline_slots_raw();
        let slot_gen_ptr = self.heap.slot_gen_raw();
        let direct_targets_ptr = self.jit_direct_targets.as_ptr();
        let direct_targets_len = self.jit_direct_targets.len();
        let direct_targets_addr = direct_targets_ptr as usize;
        let need_direct_targets = self.jit_cache_direct_targets_ptr != direct_targets_addr
            || self.jit_cache_direct_targets_len != direct_targets_len;
        let need_reg_stack = self.jit_cache_reg_stack_cap != reg_stack_cap;
        let cur_argc = self.frames.get(frame_idx).map_or(0, |f| u32::from(f.argc));
        if need_vm_init {
            self.jit_cache_vm_ptr = vm_ptr_addr;
            self.jit_cache_realm_index = realm_index;
            self.jit_cache_gc_runs = gc_runs;
            self.jit_cache_global_epoch = global_epoch;
            self.jit_cache_scalar_repl_ver = u64::from(scalar_repl_ver);
        }
        if need_frame_stack {
            self.jit_cache_max_call_depth = max_call_depth;
        }
        if need_direct_targets {
            self.jit_cache_direct_targets_ptr = direct_targets_addr;
            self.jit_cache_direct_targets_len = direct_targets_len;
        }
        if need_reg_stack {
            self.jit_cache_reg_stack_cap = reg_stack_cap;
        }
        let vm_ptr = std::ptr::from_mut(self);

        let saved_jit_entries = &mut self.saved_jit_entries;
        let Some(ctx) = self.jit_ctx.as_deref_mut() else {
            *saved_out = false;
            return std::ptr::null_mut();
        };
        if was_nested {
            saved_jit_entries.push(ctx.save_entry());
            *saved_out = true;
        } else {
            *saved_out = false;
        }
        if let Some((
            global_epoch_ptr,
            global_struct_epoch_ptr,
            scalar_repl_ver_ptr,
            for_in_ver_ptr,
            string_proto_ver_ptr,
            array_props_len_ptr,
            reg_top_ptr,
            iteration_intact_ptr,
            fast_array_iters_ptr,
            builtin_fn_bits,
            fn_call_bits,
            fn_apply_bits,
            weakmap_get_bits,
            object_proto,
            string_proto_idx,
            symbol_proto_idx,
            function_proto_idx,
            obj_has_own_prop_bits,
            object_proto_clean,
            global_this_bits,
            mega_prop_cache_ptr,
        )) = outer_ptrs
        {
            ctx.vm = vm_ptr;
            ctx.realm_index = realm_index;
            ctx.mega_prop_cache_ptr = mega_prop_cache_ptr;
            ctx.global_epoch_ptr = global_epoch_ptr;
            ctx.global_struct_epoch_ptr = global_struct_epoch_ptr;
            ctx.scalar_repl_ver_ptr = scalar_repl_ver_ptr;
            ctx.for_in_ver_ptr = for_in_ver_ptr;
            ctx.string_proto_ver_ptr = string_proto_ver_ptr;
            ctx.string_proto_idx = string_proto_idx;
            ctx.symbol_proto_idx = symbol_proto_idx;
            ctx.function_proto_idx = function_proto_idx;
            ctx.array_props_len_ptr = array_props_len_ptr;
            ctx.reg_top_ptr = reg_top_ptr;
            ctx.iteration_intact_ptr = iteration_intact_ptr;
            ctx.fast_array_iters_ptr = fast_array_iters_ptr;
            ctx.builtin_fn_bits = builtin_fn_bits;
            ctx.fn_call_bits = fn_call_bits;
            ctx.fn_apply_bits = fn_apply_bits;
            ctx.weakmap_get_bits = weakmap_get_bits;
            ctx.alloc.object_proto = object_proto;
            ctx.obj_has_own_prop_bits = obj_has_own_prop_bits;
            ctx.object_proto_clean = object_proto_clean;
            ctx.global_this_bits = global_this_bits;
        }
        if let Some(fs) = frame_stack {
            ctx.frame_stack = fs;
        }
        let force_write = was_nested || need_vm_init;
        let regs_ptr = reg_stack_base_ptr.wrapping_add(reg_base);
        let cur_args_base = reg_base + reg_count;
        if force_write || ctx.native_stack_limit != self.native_stack_limit {
            ctx.native_stack_limit = self.native_stack_limit;
        }
        if ctx.fast_meta_ptr != fast_meta_ptr {
            ctx.fast_meta_ptr = fast_meta_ptr;
        }
        if ctx.fast_meta_len != fast_meta_len {
            ctx.fast_meta_len = fast_meta_len;
        }
        if ctx.inline_slots_ptr != inline_slots_ptr {
            ctx.inline_slots_ptr = inline_slots_ptr;
        }
        if ctx.slot_gen_ptr != slot_gen_ptr {
            ctx.slot_gen_ptr = slot_gen_ptr;
        }
        if need_direct_targets {
            ctx.direct_targets_ptr = direct_targets_ptr;
            ctx.direct_targets_len = direct_targets_len;
        }
        if need_reg_stack || ctx.reg_stack_base_ptr != reg_stack_base_ptr {
            ctx.reg_stack_base_ptr = reg_stack_base_ptr;
            ctx.reg_stack_cap = reg_stack_cap;
        }
        if force_write || ctx.frame_idx != frame_idx {
            ctx.frame_idx = frame_idx;
        }
        if force_write || ctx.proto_id != proto_id {
            ctx.proto_id = proto_id;
        }
        if ctx.has_error != 0 {
            ctx.has_error = 0;
        }
        if force_write || ctx.reg_base != reg_base {
            ctx.reg_base = reg_base;
        }
        if force_write || ctx.regs_ptr != regs_ptr {
            ctx.regs_ptr = regs_ptr;
        }
        if force_write || ctx.reg_count != reg_count {
            ctx.reg_count = reg_count;
        }
        if force_write || ctx.cur_args_base != cur_args_base {
            ctx.cur_args_base = cur_args_base;
        }
        if force_write || ctx.cur_argc != cur_argc {
            ctx.cur_argc = cur_argc;
        }
        ctx.fuel = fuel;
        ctx.out_bits = JsValue::undefined().to_bits();
        ctx.resume_pc = resume_pc;
        if force_write || ctx.this_bits != this_bits {
            ctx.this_bits = this_bits;
        }
        if force_write || ctx.global_ics_ptr != global_ics_ptr {
            ctx.global_ics_ptr = global_ics_ptr;
        }
        if force_write || ctx.global_ics_len != global_ics_len {
            ctx.global_ics_len = global_ics_len;
        }
        if force_write || ctx.global_lex_ptr != global_lex_ptr {
            ctx.global_lex_ptr = global_lex_ptr;
        }
        if force_write || ctx.global_lex_len != global_lex_len {
            ctx.global_lex_len = global_lex_len;
        }
        if force_write || ctx.global_dict_entries_ptr != global_dict_entries_ptr {
            ctx.global_dict_entries_ptr = global_dict_entries_ptr;
        }
        if force_write || ctx.global_dict_entries_len != global_dict_entries_len {
            ctx.global_dict_entries_len = global_dict_entries_len;
        }
        if ctx.ic_hits != 0 {
            ctx.ic_hits = 0;
        }
        if force_write || ctx.vm_frames_depth != vm_frames_depth {
            ctx.vm_frames_depth = vm_frames_depth;
        }
        if force_write || ctx.context_bits != context_bits {
            ctx.context_bits = context_bits;
        }
        if ctx.fast_status != 0 {
            ctx.fast_status = 0;
        }
        if ctx.deopt_site_id != u32::MAX {
            ctx.deopt_site_id = u32::MAX;
        }
        if ctx.pending_error.is_some() {
            ctx.pending_error = None;
        }
        ctx.jit_fp = 0;
        ctx.child_frame_exited = 0;
        ctx.caller_call_pc = u32::MAX;
        if force_write || ctx.baseline_osr_budget != baseline_osr_budget {
            ctx.baseline_osr_budget = baseline_osr_budget;
        }
        std::ptr::from_mut(ctx)
    }

    /// Reads exit state from the persistent `JitContext`, updates `Vm` stats/fuel,
    /// and restores the outer frame's dynamic fields and live buffer pointers when nested.
    #[cfg(feature = "jit")]
    fn end_jit_entry(&mut self, has_saved: bool) -> (u64, u64, u32, u64, Option<EcmaError>) {
        self.jit_ctx_depth = self.jit_ctx_depth.saturating_sub(1);
        let at_outermost = self.jit_ctx_depth == 0;
        if at_outermost && !self.jit_retired_code.is_empty() {
            self.clear_retired_jit_if_idle();
        }
        let (fuel, ic_hits, deopt_site_id, baseline_osr_budget, pending_error) =
            if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                if at_outermost {
                    ctx.jit_fp = 0;
                }
                (
                    ctx.fuel,
                    ctx.ic_hits,
                    std::mem::replace(&mut ctx.deopt_site_id, u32::MAX),
                    ctx.baseline_osr_budget,
                    ctx.pending_error.take(),
                )
            } else {
                (self.fuel, 0, u32::MAX, 0, None)
            };
        self.fuel = fuel;
        self.stats.ic_hits += ic_hits;
        self.stats.native_jit_executions += 1;
        if at_outermost
            && self
                .cur_realm
                .fast_array_iters
                .iter()
                .any(|e| e.iter_bits != 0)
        {
            self.sync_and_clear_fast_array_iters();
        }

        let saved = if has_saved {
            self.saved_jit_entries.pop()
        } else {
            None
        };
        if let Some(saved) = saved {
            let saved_proto_id = saved.proto_id;
            let saved_reg_base = saved.reg_base;
            let (fast_meta_ptr, fast_meta_len) = self.heap.fast_meta_raw();
            let inline_slots_ptr = self.heap.inline_slots_raw();
            let slot_gen_ptr = self.heap.slot_gen_raw();
            let (global_ics_ptr, global_ics_len) = self.global_ic_raw(saved_proto_id);
            let direct_targets_ptr = self.jit_direct_targets.as_ptr();
            let direct_targets_len = self.jit_direct_targets.len();
            let direct_targets_addr = direct_targets_ptr as usize;
            let reg_stack_base_ptr = self.reg_stack.as_mut_ptr().cast::<u64>();
            let reg_stack_cap = self.reg_stack.len();
            let max_call_depth = self.max_call_depth;
            let vm_ptr_addr = std::ptr::from_ref(self) as usize;
            let need_frame_stack = self.jit_cache_vm_ptr != vm_ptr_addr
                || self.jit_cache_max_call_depth != max_call_depth;
            let frame_stack = if need_frame_stack {
                self.jit_cache_max_call_depth = max_call_depth;
                Some(self.frames.prepare_jit(max_call_depth))
            } else {
                None
            };
            let need_direct_targets = self.jit_cache_direct_targets_ptr != direct_targets_addr
                || self.jit_cache_direct_targets_len != direct_targets_len;
            if need_direct_targets {
                self.jit_cache_direct_targets_ptr = direct_targets_addr;
                self.jit_cache_direct_targets_len = direct_targets_len;
            }
            let need_reg_stack = self.jit_cache_reg_stack_cap != reg_stack_cap;
            if need_reg_stack {
                self.jit_cache_reg_stack_cap = reg_stack_cap;
            }
            let global_this_bits = self.cur_realm.global_this.to_bits();
            let cur_fuel = self.fuel;
            if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                ctx.restore_entry(saved);
                // `restore_entry` already restored `ctx.jit_fp = saved.jit_fp`.
                ctx.fuel = cur_fuel;
                if ctx.fast_meta_ptr != fast_meta_ptr {
                    ctx.fast_meta_ptr = fast_meta_ptr;
                }
                if ctx.fast_meta_len != fast_meta_len {
                    ctx.fast_meta_len = fast_meta_len;
                }
                if ctx.inline_slots_ptr != inline_slots_ptr {
                    ctx.inline_slots_ptr = inline_slots_ptr;
                }
                if ctx.slot_gen_ptr != slot_gen_ptr {
                    ctx.slot_gen_ptr = slot_gen_ptr;
                }
                ctx.global_ics_ptr = global_ics_ptr;
                ctx.global_ics_len = global_ics_len;
                if need_direct_targets {
                    ctx.direct_targets_ptr = direct_targets_ptr;
                    ctx.direct_targets_len = direct_targets_len;
                }
                if let Some(fs) = frame_stack {
                    ctx.frame_stack = fs;
                }
                ctx.native_stack_limit = self.native_stack_limit;
                if need_reg_stack || ctx.reg_stack_base_ptr != reg_stack_base_ptr {
                    ctx.reg_stack_base_ptr = reg_stack_base_ptr;
                    ctx.reg_stack_cap = reg_stack_cap;
                }
                ctx.regs_ptr = reg_stack_base_ptr.wrapping_add(saved_reg_base);
                if ctx.global_this_bits != global_this_bits {
                    ctx.global_this_bits = global_this_bits;
                }
            }
        }
        if !has_saved && !self.jit_direct_promote_queue.is_empty() {
            self.flush_hot_direct_call_runs();
        }
        (
            fuel,
            ic_hits,
            deopt_site_id,
            baseline_osr_budget,
            pending_error,
        )
    }

    /// Returns `true` when `proto_id` may read `new.target` directly, via `super()`,
    /// via direct `eval`, or through a nested arrow closure.
    #[cfg(feature = "jit")]
    fn proto_needs_new_target(&self, proto_id: u32) -> bool {
        self.protos.get(proto_id as usize).is_some_and(|proto| {
            (proto.call_flags
                & (crate::bytecode::CALL_FLAG_USES_NEW_TARGET
                    | crate::bytecode::CALL_FLAG_USES_SUPER_CALL))
                != 0
        })
    }

    /// Counts distinct `this.<prop> =` / `DefineOwnPropIc` writes in `proto` and
    /// returns the overflow slot count to pre-reserve beyond `INLINE_PROP_SLOTS`.
    pub(crate) fn proto_ctor_overflow_cap(proto: &crate::bytecode::FunctionProto) -> u32 {
        let mut this_reg: Option<u16> = None;
        let mut names: [u16; 32] = [0; 32];
        let mut count: usize = 0;
        for &op in proto.code.iter() {
            match op {
                OpCode::LoadThis { dst } => {
                    this_reg = Some(dst);
                }
                OpCode::SetPropIc { obj, name_idx, .. }
                | OpCode::DefineOwnPropIc { obj, name_idx, .. }
                    if this_reg == Some(obj)
                        && count < names.len()
                        && !names[..count].contains(&name_idx) =>
                {
                    names[count] = name_idx;
                    count += 1;
                }
                _ => {}
            }
        }
        count.saturating_sub(crate::heap::INLINE_PROP_SLOTS).min(32) as u32
    }

    #[cfg(feature = "jit")]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[inline(never)]
    fn prepare_jit_frame(
        &mut self,
        callee: JsValue,
        proto_id: u32,
        args: &[JsValue],
        this_val: JsValue,
        new_target: JsValue,
        is_derived_ctor: bool,
        context: Option<Handle>,
    ) -> Result<
        Option<(
            usize,
            usize,
            usize,
            JitCodeTier,
            *const crate::jit::CompiledNativeFn,
        )>,
        EcmaError,
    > {
        self.check_native_stack()?;
        if !self.sync_jit {
            self.poll_bg_compilations();
        }
        let Some(proto) = self.protos.get(proto_id as usize) else {
            return Ok(None);
        };
        let call_flags = proto.call_flags;
        if (call_flags & crate::bytecode::CALL_FLAG_HAS_ARGUMENTS) != 0 {
            return Ok(None);
        }
        let proto_ic_epoch = proto.ic_epoch;
        let (reg_count, param_count, has_rest) = (
            proto.reg_count,
            usize::from(proto.param_count),
            (call_flags & crate::bytecode::CALL_FLAG_HAS_REST) != 0,
        );
        let (has_loop, code_len) = (
            (call_flags & crate::bytecode::CALL_FLAG_HAS_LOOP) != 0,
            proto.code.len(),
        );
        // Run GC safepoint before `jit_table` lookup so `reclaim_code()` cannot
        // invalidate a fetched `compiled_ptr` and no `Vec` is allocated on the fast path.
        if has_rest
            && self.needs_gc_safepoint()
            && self
                .jit_table
                .get(proto_id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|e| !e.disabled && e.compiled.is_some())
        {
            let saved = self.save_roots();
            self.push_root(callee);
            self.push_root(this_val);
            self.push_root(new_target);
            if let Some(ctx) = context {
                self.push_root(JsValue::from_handle(ctx));
            }
            for &arg in args {
                self.push_root(arg);
            }
            let res = self.gc_safepoint();
            self.restore_roots(saved);
            res?;
        }
        let is_large_fn = reg_count > 64 || code_len > 512;
        let max_recompiles = if is_large_fn || code_len > 256 {
            1
        } else if code_len > 200 {
            2
        } else {
            MAX_JIT_RECOMPILES
        };
        let tier_up_threshold = Self::tier_up_threshold(has_loop, is_large_fn);
        let sync_jit = self.sync_jit;
        let mut was_used = true;
        let mut needs_recompile = false;
        let mut missing_compiled: Option<(bool, bool)> = None;
        let (check_baseline, fast_hit) = if let Some(entry) = self
            .jit_table
            .get_mut(proto_id as usize)
            .and_then(Option::as_mut)
        {
            if entry.disabled {
                return Ok(None);
            }
            if entry.compiled.is_none() {
                missing_compiled = Some((entry.bg_pending, entry.baseline_unsupported));
                (None, None)
            } else if !sync_jit && entry.bg_pending {
                if !entry.optimized {
                    entry.fast_execs = entry.fast_execs.saturating_add(1);
                }
                was_used = entry.used;
                entry.used = true;
                let ptr = entry
                    .compiled
                    .as_ref()
                    .map_or(std::ptr::null(), std::sync::Arc::as_ptr);
                (None, Some((entry.tier, ptr)))
            } else if entry.tier == JitCodeTier::Baseline && !entry.optimized {
                (Some(entry.fast_execs), None)
            } else if (entry.compiled_ic_epoch != proto_ic_epoch
                && entry.recompile_count < max_recompiles
                && (!entry.optimized || entry.used || self.sync_jit))
                || (!entry.optimized && entry.fast_execs >= tier_up_threshold)
            {
                needs_recompile = true;
                (None, None)
            } else {
                if !entry.optimized {
                    entry.fast_execs = entry.fast_execs.saturating_add(1);
                }
                was_used = entry.used;
                entry.used = true;
                let ptr = entry
                    .compiled
                    .as_ref()
                    .map_or(std::ptr::null(), std::sync::Arc::as_ptr);
                (None, Some((entry.tier, ptr)))
            }
        } else {
            return Ok(None);
        };
        if let Some((bg_pending, baseline_unsupported)) = missing_compiled {
            if sync_jit {
                self.maybe_compile_native_jit(proto_id);
            } else {
                if self.baseline_threshold != u32::MAX && !baseline_unsupported {
                    self.maybe_compile_baseline_jit(proto_id);
                }
                if !bg_pending {
                    self.enqueue_bg_compile(
                        crate::jit::bg::BgJobKind::WholeFn { proto_id },
                        1,
                        true,
                        Vec::new(),
                    );
                }
            }
        }
        if let Some(fast_execs) = check_baseline {
            needs_recompile = self.baseline_tier_up_ready(proto_id, has_loop, code_len, fast_execs);
        }
        if needs_recompile {
            self.maybe_compile_native_jit(proto_id);
        }
        let Some((entry_tier, compiled_ptr)) = fast_hit.or_else(|| {
            self.jit_table
                .get_mut(proto_id as usize)
                .and_then(Option::as_mut)
                .filter(|entry| !entry.disabled && entry.compiled.is_some())
                .map(|entry| {
                    if !entry.optimized {
                        entry.fast_execs = entry.fast_execs.saturating_add(1);
                    }
                    was_used = entry.used;
                    entry.used = true;
                    let ptr = entry
                        .compiled
                        .as_ref()
                        .map_or(std::ptr::null(), std::sync::Arc::as_ptr);
                    (entry.tier, ptr)
                })
        }) else {
            return Ok(None);
        };
        if compiled_ptr.is_null() {
            return Ok(None);
        }
        if !was_used {
            self.update_direct_call_target(proto_id);
        }
        if self.jit_stats_enabled {
            self.record_jit_fn_run(proto_id);
        }
        let rest_val = if has_rest {
            let rest_slice = args.get(param_count..).unwrap_or(&[]);
            let alloc_rest = |vm: &mut Vm| {
                if rest_slice.len() <= crate::heap::INLINE_ARRAY_CAP {
                    let mut bits = [0u64; crate::heap::INLINE_ARRAY_CAP];
                    for (dst, &v) in bits[..rest_slice.len()].iter_mut().zip(rest_slice.iter()) {
                        *dst = v.to_bits();
                    }
                    vm.heap.alloc_inline_array_bits(&bits[..rest_slice.len()])
                } else {
                    vm.heap.alloc_array(rest_slice.to_vec())
                }
            };
            let arr_h = match alloc_rest(self) {
                Err(EcmaError::OutOfMemory) => {
                    let saved = self.save_roots();
                    self.push_root(callee);
                    self.push_root(this_val);
                    self.push_root(new_target);
                    if let Some(ctx) = context {
                        self.push_root(JsValue::from_handle(ctx));
                    }
                    for &arg in args {
                        self.push_root(arg);
                    }
                    self.collect_garbage_with_reason(crate::vm::GcReason::OverLimit);
                    self.restore_roots(saved);
                    alloc_rest(self)?
                }
                other => other?,
            };
            Some(JsValue::from_handle(arr_h))
        } else {
            None
        };
        let mut frame = Frame::new(proto_id, 0, reg_count as usize, this_val);
        if !new_target.is_undefined() {
            frame.flags |= crate::vm::FRAME_CONSTRUCT;
        }
        if is_derived_ctor {
            frame.flags |= FRAME_DERIVED_CTOR;
        }
        frame.callee = callee;
        frame.argc = u16::try_from(args.len()).unwrap_or(u16::MAX);
        frame.set_context(context);

        if self.ensure_jit_ctx_initialized().is_none() {
            return Ok(None);
        }
        let frame_idx = self.push_frame(frame)?;
        if !new_target.is_undefined()
            && (is_derived_ctor || self.proto_needs_new_target(proto_id))
            && let Some(e) = self.frames.extras_or_alloc(frame_idx)
        {
            e.new_target = new_target;
        }
        {
            let regs = self.frame_regs_mut(frame_idx);
            for i in 0..param_count {
                if let Some(slot) = regs.get_mut(i) {
                    *slot = args.get(i).copied().unwrap_or_else(JsValue::undefined);
                }
            }
            if let Some(rv) = rest_val
                && let Some(slot) = regs.get_mut(param_count)
            {
                *slot = rv;
            }
        }
        if (call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) != 0 && !args.is_empty() {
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
        let reg_base = self.frames.get(frame_idx).map_or(0, |f| f.reg_base);
        self.ensure_jit_reg_headroom();
        self.heap.enable_fast_meta();
        Ok(Some((
            frame_idx,
            reg_base,
            reg_count as usize,
            entry_tier,
            compiled_ptr,
        )))
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn record_baseline_backedge_and_maybe_promote(
        &mut self,
        proto_id: u32,
        ctx_baseline_osr_budget: u64,
    ) {
        let delta = (u64::MAX - ctx_baseline_osr_budget).min(u64::from(u32::MAX)) as u32;
        self.add_proto_backedge_work(proto_id, delta);
        let should_promote = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .is_some_and(|e| {
                !e.disabled
                    && !e.optimized
                    && e.tier == JitCodeTier::Baseline
                    && (self.sync_jit || !e.bg_pending)
                    && self.baseline_tier_up_ready(
                        proto_id,
                        self.protos
                            .get(proto_id as usize)
                            .is_some_and(|p| p.has_loop),
                        self.protos
                            .get(proto_id as usize)
                            .map_or(0, |p| p.code.len()),
                        e.fast_execs,
                    )
            });
        if should_promote {
            self.maybe_compile_native_jit(proto_id);
        }
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn handle_jit_error(
        &mut self,
        frame_idx: usize,
        effective_pc: u32,
        is_legacy_cranelift: bool,
        this_val: JsValue,
        inlined_frames: Option<Vec<(u32, u32)>>,
        mut ctx_pending_error: Option<EcmaError>,
    ) -> EcmaResult<JsValue> {
        let err = ctx_pending_error
            .take()
            .unwrap_or_else(|| EcmaError::TypeError("JIT runtime error".into()));
        let throw_pc = if is_legacy_cranelift {
            effective_pc.saturating_sub(1)
        } else {
            effective_pc
        };
        if let Some(frame) = self.frames.get_mut(frame_idx) {
            frame.ip = throw_pc.saturating_add(1) as usize;
        }
        // Push one record per inlined callee so the error's stack trace lists them.
        let saved_len = self.frames.len();
        if let Some(frames) = inlined_frames {
            for (inlined_proto_id, inlined_pc) in frames {
                let mut inlined = Frame::new(inlined_proto_id, self.reg_top, 0, this_val);
                inlined.flags = crate::vm::FRAME_JIT;
                inlined.ip = inlined_pc.saturating_add(1) as usize;
                if self.push_raw_frame(inlined).is_err() {
                    break;
                }
            }
        }
        if let crate::vm::state::PendingErrorFrames::Captured(Some(ref mut frames)) =
            self.pending_error_frames
        {
            frames.patch_frame_pc(frame_idx as u32, throw_pc);
        }
        self.record_error_frames_if_needed(&err);
        let handled = self.handle_exception(frame_idx, &err);
        while self.frames.len() > saved_len {
            self.frames.pop();
        }
        match handled {
            Ok(true) => self.run_frame_loop(frame_idx).map(|exit| match exit {
                FrameExit::Return(v) => v,
                FrameExit::SuspendedAsync(p) => JsValue::from_handle(p),
                FrameExit::SuspendedYield { value, .. } => value,
            }),
            Ok(false) => Err(err),
            Err(handler_err) => Err(handler_err),
        }
    }

    #[cfg(feature = "jit")]
    fn record_index_feedback(
        &mut self,
        proto_id: u32,
        check_pc: u32,
        frame_reg_base: usize,
        check_kind: crate::jit::DeoptKind,
    ) -> bool {
        use crate::heap::{
            FAST_META_ARRAY, FAST_META_INLINE_ARRAY, FAST_META_TA_F32, FAST_META_TA_F64,
            FAST_META_TA_I8,
        };
        use crate::jit::IndexFeedback;
        let Some(op) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.code.get(check_pc as usize))
            .copied()
        else {
            return false;
        };
        let (obj_reg, key_reg, set_val_reg) = match op {
            OpCode::GetIndex { obj, key, .. } => (obj, key, None),
            OpCode::SetIndex { obj, key, val } => (obj, key, Some(val)),
            _ => return false,
        };
        let obj_val = self
            .reg_stack
            .get(frame_reg_base + obj_reg as usize)
            .copied()
            .unwrap_or_else(JsValue::undefined);
        let key_val = self
            .reg_stack
            .get(frame_reg_base + key_reg as usize)
            .copied()
            .unwrap_or_else(JsValue::undefined);
        let mut fb = IndexFeedback::default();
        let int_key_idx = if let Some(i) = key_val.as_int() {
            if i >= 0 {
                fb.insert(IndexFeedback::KEY_INT);
                Some(i as usize)
            } else {
                fb.insert(IndexFeedback::KEY_OTHER);
                None
            }
        } else if let Some(n) = key_val.as_number() {
            if n.is_finite() && n >= 0.0 && n <= i32::MAX as f64 && n.trunc() == n {
                fb.insert(IndexFeedback::KEY_INT);
                Some(n as usize)
            } else {
                fb.insert(IndexFeedback::KEY_OTHER);
                None
            }
        } else if key_val.is_string() {
            fb.insert(IndexFeedback::KEY_STRING);
            None
        } else {
            fb.insert(IndexFeedback::KEY_OTHER);
            None
        };
        let obj_handle = obj_val.as_handle();
        let obj_meta = obj_handle.map(|h| self.heap.fast_meta_of(h));
        let mut is_ta_other = false;
        match obj_meta {
            Some(FAST_META_INLINE_ARRAY) => fb.insert(IndexFeedback::OBJ_INLINE_ARRAY),
            Some(FAST_META_ARRAY) => fb.insert(IndexFeedback::OBJ_DENSE_ARRAY),
            Some(FAST_META_TA_F64) => fb.insert(IndexFeedback::OBJ_TYPED_F64),
            Some(m) if (FAST_META_TA_I8..=FAST_META_TA_F32).contains(&m) => {
                fb.insert(IndexFeedback::OBJ_TYPED_OTHER);
                is_ta_other = true;
            }
            _ => fb.insert(IndexFeedback::OBJ_OTHER),
        }
        if let Some(val_reg) = set_val_reg {
            let val = self
                .reg_stack
                .get(frame_reg_base + val_reg as usize)
                .copied()
                .unwrap_or_else(JsValue::undefined);
            if val.as_int().is_some() {
                fb.insert(IndexFeedback::ELEM_I32);
            } else if val.is_number() {
                fb.insert(IndexFeedback::ELEM_F64);
            } else {
                fb.insert(IndexFeedback::ELEM_BOXED);
            }
        } else if matches!(obj_meta, Some(FAST_META_INLINE_ARRAY | FAST_META_ARRAY)) {
            if let (Some(idx), Some(arr)) =
                (int_key_idx, obj_handle.and_then(|h| self.heap.array(h)))
            {
                if let Some(elem) = arr.at(idx) {
                    if elem.is_empty() {
                        fb.insert(IndexFeedback::ELEM_BOXED);
                        fb.insert(IndexFeedback::SEQ_FAILED);
                    } else if elem.as_int().is_some() {
                        fb.insert(IndexFeedback::ELEM_I32);
                    } else if elem.is_number() {
                        fb.insert(IndexFeedback::ELEM_F64);
                    } else {
                        fb.insert(IndexFeedback::ELEM_BOXED);
                    }
                } else {
                    fb.insert(IndexFeedback::ELEM_BOXED);
                    fb.insert(IndexFeedback::SEQ_FAILED);
                }
            }
        } else if obj_meta == Some(FAST_META_TA_F64) {
            fb.insert(IndexFeedback::ELEM_F64);
        } else if is_ta_other {
            fb.insert(IndexFeedback::ELEM_I32);
        }
        let idx = proto_id as usize;
        if self.jit_table.len() <= idx {
            self.jit_table.resize_with(idx + 1, || None);
        }
        let entry = self.jit_table[idx].get_or_insert_with(JitTableEntry::default);
        if fb.has_other_obj()
            || fb.has_other_key()
            || entry.deopted_pcs.contains(&check_pc)
            || matches!(
                check_kind,
                crate::jit::DeoptKind::Bounds | crate::jit::DeoptKind::Hole
            )
        {
            fb.insert(IndexFeedback::SEQ_FAILED);
        }
        let slot = entry.index_feedback.entry(check_pc).or_default();
        let before = *slot;
        slot.insert(fb);
        *slot != before
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn handle_jit_deopt(
        &mut self,
        frame_idx: usize,
        proto_id: u32,
        entry_tier: JitCodeTier,
        effective_pc: u32,
        check_pc: u32,
    ) -> EcmaResult<JsValue> {
        if entry_tier != JitCodeTier::Baseline {
            let frame_reg_base = self.frames.get(frame_idx).map_or(0, |f| f.reg_base);
            let new_index_fb = self.record_index_feedback(
                proto_id,
                check_pc,
                frame_reg_base,
                crate::jit::DeoptKind::Other,
            );
            let mut disable_direct = false;
            let mut retired = None;
            let mut should_recompile = false;
            let mut fallback_baseline = false;
            let mut baseline_unsupported = false;
            if let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize) {
                baseline_unsupported = entry.baseline_unsupported;
                let used_opt = entry.compiled.as_ref().is_some_and(|c| c.used_opt());
                if used_opt {
                    let newly_deopted = entry.deopted_pcs.insert(check_pc) || new_index_fb;
                    if newly_deopted && entry.recompile_count < MAX_JIT_RECOMPILES {
                        retired = entry.compiled.take();
                        entry.optimized = false;
                        entry.bg_pending = false;
                        entry.recompile_count = entry.recompile_count.saturating_add(1);
                        entry.deopt_count = 0;
                        disable_direct = true;
                        should_recompile = true;
                    } else {
                        entry.opt_deopt_count = entry.opt_deopt_count.saturating_add(1);
                        if entry.opt_deopt_count >= 2 {
                            entry.opt_disabled = true;
                            retired = entry.compiled.take();
                            entry.optimized = false;
                            entry.bg_pending = false;
                            entry.deopt_count = 0;
                            entry.recompile_count = 0;
                            entry.disabled = false;
                            disable_direct = true;
                            should_recompile = true;
                        } else {
                            retired = entry.compiled.take();
                            entry.optimized = false;
                            entry.bg_pending = false;
                            entry.recompile_count = entry.recompile_count.saturating_add(1);
                            entry.deopt_count = 0;
                            disable_direct = true;
                            should_recompile = true;
                        }
                    }
                } else {
                    let newly_deopted = entry.deopted_pcs.insert(check_pc) || new_index_fb;
                    if newly_deopted
                        && entry.recompile_count < MAX_JIT_RECOMPILES
                        && entry.compiled.is_some()
                    {
                        retired = entry.compiled.take();
                        entry.optimized = false;
                        entry.bg_pending = false;
                        entry.recompile_count = entry.recompile_count.saturating_add(1);
                        entry.deopt_count = 0;
                        disable_direct = true;
                        should_recompile = true;
                    } else {
                        entry.deopt_count = entry.deopt_count.saturating_add(1);
                        if entry.deopt_count >= MAX_JIT_DEOPTS {
                            if self.baseline_threshold != u32::MAX && !entry.baseline_unsupported {
                                retired = entry.compiled.take();
                                entry.disabled = false;
                                entry.optimized = false;
                                entry.opt_disabled = true;
                                entry.bg_pending = false;
                                Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                                entry.tier = JitCodeTier::Baseline;
                                disable_direct = true;
                                fallback_baseline = true;
                            } else {
                                entry.disabled = true;
                                disable_direct = true;
                            }
                        }
                    }
                }
            }
            if let Some(old) = retired {
                self.jit_retired_code.push(old);
                self.jit_code_ranges.borrow_mut().invalidate();
            }
            if disable_direct {
                self.disable_direct_call_target(proto_id);
            }
            if fallback_baseline {
                self.maybe_compile_baseline_jit(proto_id);
                if self
                    .jit_table
                    .get(proto_id as usize)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| e.compiled.is_none())
                    && let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize)
                {
                    entry.disabled = true;
                }
            } else if should_recompile {
                if self.sync_jit {
                    self.maybe_compile_native_jit(proto_id);
                } else {
                    if self.baseline_threshold != u32::MAX && !baseline_unsupported {
                        self.maybe_compile_baseline_jit(proto_id);
                    }
                    self.enqueue_bg_compile(
                        crate::jit::bg::BgJobKind::WholeFn { proto_id },
                        1,
                        true,
                        Vec::new(),
                    );
                }
            }
        }
        if let Some(frame) = self.frames.get_mut(frame_idx) {
            frame.ip = effective_pc as usize;
        }
        self.run_frame_loop(frame_idx).map(|exit| match exit {
            FrameExit::Return(v) => v,
            FrameExit::SuspendedAsync(p) => JsValue::from_handle(p),
            FrameExit::SuspendedYield { value, .. } => value,
        })
    }

    #[cfg(feature = "jit")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(crate) fn try_exec_native_jit(
        &mut self,
        callee: JsValue,
        proto_id: u32,
        args: &[JsValue],
        this_val: JsValue,
        new_target: JsValue,
        is_derived_ctor: bool,
        context: Option<Handle>,
    ) -> Option<EcmaResult<JsValue>> {
        let (frame_idx, reg_base, reg_count, entry_tier, compiled_ptr) = match self
            .prepare_jit_frame(
                callee,
                proto_id,
                args,
                this_val,
                new_target,
                is_derived_ctor,
                context,
            ) {
            Ok(Some(info)) => info,
            Ok(None) => return None,
            Err(err) => return Some(Err(err)),
        };
        let mut has_saved = false;
        let ctx_ptr = self.begin_jit_entry(
            &mut has_saved,
            frame_idx,
            proto_id,
            reg_base,
            reg_count,
            this_val.to_bits(),
            context.map_or(0, |h| JsValue::from_handle(h).to_bits()),
            u32::MAX,
            u64::MAX,
        );
        let (omit_try_ops, used_opt) = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .and_then(|e| e.compiled.as_ref())
            .map_or((false, false), |c| (c.omit_try_ops(), c.used_opt()));
        let prev_frame_jit = self
            .frames
            .get(frame_idx)
            .is_some_and(|f| (f.flags & crate::vm::FRAME_JIT) != 0);
        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.flags |= crate::vm::FRAME_JIT;
        }
        let stack_anchor = 0u64;
        let entry_sp = (&raw const stack_anchor) as usize;
        let prev_stack_top = self.jit_stack_top;
        if prev_stack_top == 0 {
            self.jit_stack_top = entry_sp;
        }
        let pushed_jit_seg = self.jit_stack_segments.last().is_none_or(|&(_, p)| p != 0);
        if pushed_jit_seg {
            self.jit_stack_segments.push((entry_sp, 0));
        }
        let (outcome, effective_pc, check_pc, inlined_protos) =
            crate::jit::runtime::exec_compiled_raw(compiled_ptr, ctx_ptr);
        if pushed_jit_seg {
            self.jit_stack_segments.pop();
        }
        self.jit_stack_top = prev_stack_top;
        if !prev_frame_jit && let Some(f) = self.frames.get_mut(frame_idx) {
            f.flags &= !crate::vm::FRAME_JIT;
        }
        let (_, _, _, ctx_baseline_osr_budget, ctx_pending_error) = self.end_jit_entry(has_saved);
        if entry_tier == JitCodeTier::Baseline && ctx_baseline_osr_budget < u64::MAX {
            self.record_baseline_backedge_and_maybe_promote(proto_id, ctx_baseline_osr_budget);
        }
        let result = match outcome {
            crate::jit::JitOutcome::Value(bits) => Ok(JsValue::from_bits(bits)),
            crate::jit::JitOutcome::FuelExhausted { .. } => {
                if omit_try_ops {
                    self.sync_omitted_try_stack(frame_idx, proto_id, effective_pc);
                }
                if self.is_stop_requested() {
                    Err(EcmaError::Timeout)
                } else {
                    Err(EcmaError::FuelExhausted)
                }
            }
            crate::jit::JitOutcome::Error { resume_pc: _ } => {
                if omit_try_ops {
                    let throw_pc = if used_opt {
                        effective_pc
                    } else {
                        effective_pc.saturating_sub(1)
                    };
                    self.sync_omitted_try_stack(frame_idx, proto_id, throw_pc);
                }
                self.handle_jit_error(
                    frame_idx,
                    effective_pc,
                    !used_opt && entry_tier != crate::vm::JitCodeTier::Baseline,
                    this_val,
                    inlined_protos,
                    ctx_pending_error,
                )
            }
            crate::jit::JitOutcome::Bailout { resume_pc: _ } => {
                if omit_try_ops {
                    self.sync_omitted_try_stack(frame_idx, proto_id, effective_pc);
                }
                self.handle_jit_deopt(frame_idx, proto_id, entry_tier, effective_pc, check_pc)
            }
        };
        let _ = self.pop_frame();
        Some(result)
    }

    /// Calls a compiled JS function directly from Rust without pushing an interpreter
    /// `Frame` or allocating/copying an argument `Vec`.
    ///
    /// Falls back cleanly to [`Self::call_value`] on any eligibility miss or bailout.
    #[cfg(not(feature = "jit"))]
    #[inline]
    pub(crate) fn call_compiled_direct(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        self.call_value(callee, this_val, args)
    }

    /// Calls a compiled JS function directly from Rust without pushing an interpreter
    /// `Frame` or allocating/copying an argument `Vec`.
    ///
    /// Falls back cleanly to [`Self::call_value`] on any eligibility miss or bailout.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn call_compiled_direct(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        const DISALLOWED_CALL_FLAGS: u32 = crate::bytecode::CALL_FLAG_LAZY
            | crate::bytecode::CALL_FLAG_CLASS_CTOR
            | crate::bytecode::CALL_FLAG_HAS_ARGUMENTS
            | crate::bytecode::CALL_FLAG_UNESCAPED_ARGS
            | crate::bytecode::CALL_FLAG_HAS_REST;
        const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000_u64;

        if self.fuel == 0
            || self.frames.len() >= self.max_call_depth
            || self.check_native_stack().is_err()
        {
            return self.call_value(callee, this_val, args);
        }
        let Some(handle) = callee
            .as_handle()
            .filter(|h| h.kind() == HeapKind::Function)
        else {
            return self.call_value(callee, this_val, args);
        };
        let (proto_id, bound_this, has_bound_nt, is_async, is_generator, has_with, fn_context) =
            match self.heap.func(handle) {
                Some(f) => (
                    f.proto_id(),
                    f.bound_this(),
                    f.bound_new_target().is_some(),
                    f.is_async(),
                    f.is_generator(),
                    f.captured_with_stack().is_some(),
                    f.context(),
                ),
                None => return self.call_value(callee, this_val, args),
            };
        if is_async || is_generator || has_with || has_bound_nt {
            return self.call_value(callee, this_val, args);
        }
        if self.heap.fn_realm(handle) != self.current_realm {
            return self.call_value(callee, this_val, args);
        }
        let Some(proto) = self.protos.get(proto_id as usize) else {
            return self.call_value(callee, this_val, args);
        };
        if (proto.call_flags & DISALLOWED_CALL_FLAGS) != 0 {
            return self.call_value(callee, this_val, args);
        }
        let cur_ic_epoch = proto.ic_epoch;
        let is_strict = proto.is_strict || proto.is_arrow;

        let Some(target) = self.jit_direct_targets.get(proto_id as usize) else {
            return self.call_value(callee, this_val, args);
        };
        if target.fn_ptr.is_null()
            || (target.has_rest
                & (crate::jit::runtime::DT_FLAG_HAS_REST
                    | crate::jit::runtime::DT_FLAG_UNESCAPED_ARGS))
                != 0
        {
            return self.call_value(callee, this_val, args);
        }
        let fast_fn_ptr = target.fast_fn_ptr;
        let reg_count = target.reg_count as usize;
        let param_count = target.param_count as usize;
        let skip_local_init = (target.has_rest & crate::jit::runtime::DT_FLAG_SKIP_LOCAL_INIT) != 0;

        let (entry_tier, should_tier_up) = {
            let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize) else {
                return self.call_value(callee, this_val, args);
            };
            if entry.disabled || (entry.compiled_ic_epoch != cur_ic_epoch && !entry.bg_pending) {
                return self.call_value(callee, this_val, args);
            }
            if entry.compiled.is_none() {
                return self.call_value(callee, this_val, args);
            }
            let tier_up = if entry.tier == JitCodeTier::Baseline && !entry.bg_pending {
                entry.fast_execs = entry.fast_execs.saturating_add(1);
                (entry.fast_execs & 63) == 0
            } else {
                false
            };
            entry.used = true;
            entry.last_used_epoch = self.code_age_epoch;
            (entry.tier, tier_up)
        };
        if should_tier_up {
            return self.call_value(callee, this_val, args);
        }

        let effective_this = {
            let t = bound_this.unwrap_or(this_val);
            if is_strict {
                t
            } else if t.is_nullish() {
                self.cur_realm.global_this
            } else if let Some(h) = t.as_handle() {
                if matches!(
                    h.kind(),
                    HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                ) {
                    return self.call_value(callee, this_val, args);
                }
                t
            } else {
                return self.call_value(callee, this_val, args);
            }
        };

        if self.ensure_jit_ctx_initialized().is_none() {
            return self.call_value(callee, this_val, args);
        }

        let this_bits = effective_this.to_bits();

        // Refresh cached VM/heap buffer pointers only when invalidated.
        let vm_ptr_addr = std::ptr::from_ref(self) as usize;
        let realm_index = self.current_realm.index();
        let gc_runs = self.heap.gc_runs();
        let global_epoch = self.heap.global_value_epoch;
        let scalar_repl_ver = self.cur_realm.scalar_repl_cell.version();
        let max_call_depth = self.max_call_depth;
        let need_vm_init = self.jit_cache_vm_ptr != vm_ptr_addr
            || self.jit_cache_realm_index != realm_index
            || self.jit_cache_gc_runs != gc_runs
            || self.jit_cache_global_epoch != global_epoch
            || self.jit_cache_scalar_repl_ver != u64::from(scalar_repl_ver);
        let need_frame_stack =
            self.jit_cache_vm_ptr != vm_ptr_addr || self.jit_cache_max_call_depth != max_call_depth;
        let direct_targets_ptr = self.jit_direct_targets.as_ptr();
        let direct_targets_len = self.jit_direct_targets.len();
        let need_direct_targets = self.jit_cache_direct_targets_ptr != direct_targets_ptr as usize
            || self.jit_cache_direct_targets_len != direct_targets_len;
        let reg_stack_cap = self.reg_stack.len();
        let need_reg_stack = self.jit_cache_reg_stack_cap != reg_stack_cap;

        // Sub-path 1: register-passing `fast_fn_ptr(ctx, this, a0, a1, a2, a3) -> u64`.
        if !fast_fn_ptr.is_null() && args.len() <= 4 && fn_context.is_none() {
            let undef_bits = JsValue::undefined().to_bits();
            let a0 = args.first().map_or(undef_bits, |v| v.to_bits());
            let a1 = args.get(1).map_or(undef_bits, |v| v.to_bits());
            let a2 = args.get(2).map_or(undef_bits, |v| v.to_bits());
            let a3 = args.get(3).map_or(undef_bits, |v| v.to_bits());

            if need_vm_init || need_frame_stack || need_direct_targets || need_reg_stack {
                let mut has_saved = false;
                let _ = self.begin_jit_entry(
                    &mut has_saved,
                    usize::MAX,
                    proto_id,
                    0,
                    0,
                    this_bits,
                    0,
                    0,
                    u64::MAX,
                );
                let _ = self.end_jit_entry(has_saved);
            }

            let was_nested = self.jit_ctx_depth > 0;
            let (fast_meta_ptr, fast_meta_len) = self.heap.fast_meta_raw();
            let inline_slots_ptr = self.heap.inline_slots_raw();
            let slot_gen_ptr = self.heap.slot_gen_raw();
            let reg_stack_base_ptr = self.reg_stack.as_mut_ptr().cast::<u64>();
            let cur_fuel = self.fuel;
            let cur_native_limit = self.native_stack_limit;
            let next_vm_frames_depth = (self.frames.len() + 1) as u32;
            let compiled_ptr = self
                .jit_table
                .get(proto_id as usize)
                .and_then(Option::as_ref)
                .and_then(|e| e.compiled.as_deref())
                .map_or(std::ptr::null(), std::ptr::from_ref);

            let (global_ics_ptr, global_ics_len) = self.global_ic_raw(proto_id);
            let (ctx_ptr, saved_ptrs) = if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                let saved_ptrs = if was_nested {
                    let saved_entry = ctx.save_entry();
                    let regs_ptr = ctx.regs_ptr;
                    self.saved_jit_entries.push(saved_entry);
                    Some(regs_ptr)
                } else {
                    None
                };
                if ctx.fast_meta_ptr != fast_meta_ptr {
                    ctx.fast_meta_ptr = fast_meta_ptr;
                }
                if ctx.fast_meta_len != fast_meta_len {
                    ctx.fast_meta_len = fast_meta_len;
                }
                if ctx.inline_slots_ptr != inline_slots_ptr {
                    ctx.inline_slots_ptr = inline_slots_ptr;
                }
                if ctx.slot_gen_ptr != slot_gen_ptr {
                    ctx.slot_gen_ptr = slot_gen_ptr;
                }
                if ctx.reg_stack_base_ptr != reg_stack_base_ptr {
                    ctx.reg_stack_base_ptr = reg_stack_base_ptr;
                    ctx.reg_stack_cap = reg_stack_cap;
                }
                ctx.proto_id = proto_id;
                ctx.this_bits = this_bits;
                ctx.global_ics_ptr = global_ics_ptr;
                ctx.global_ics_len = global_ics_len;
                ctx.cur_argc = args.len() as u32;
                ctx.vm_frames_depth = next_vm_frames_depth;
                ctx.jit_fp = 0;
                ctx.child_frame_exited = 0;
                ctx.resume_pc_is_next = 0;
                ctx.caller_call_pc = u32::MAX;
                ctx.resume_pc = u32::MAX;
                ctx.active_compiled = compiled_ptr;
                ctx.fuel = cur_fuel;
                ctx.has_error = 0;
                ctx.deopt_site_id = u32::MAX;
                ctx.native_stack_limit = cur_native_limit;
                (std::ptr::from_mut(ctx), saved_ptrs)
            } else {
                return self.call_value(callee, this_val, args);
            };

            self.jit_ctx_depth += 1;
            let stack_anchor = 0u64;
            let entry_sp = (&raw const stack_anchor) as usize;
            let prev_stack_top = self.jit_stack_top;
            if prev_stack_top == 0 {
                self.jit_stack_top = entry_sp;
            }
            let pushed_jit_seg = self.jit_stack_segments.last().is_none_or(|&(_, p)| p != 0);
            if pushed_jit_seg {
                self.jit_stack_segments.push((entry_sp, 0));
            }
            #[allow(unsafe_code)]
            let res_bits = unsafe {
                let f: extern "C" fn(*mut crate::jit::JitContext, u64, u64, u64, u64, u64) -> u64 =
                    std::mem::transmute(fast_fn_ptr);
                f(ctx_ptr, this_bits, a0, a1, a2, a3)
            };
            if pushed_jit_seg {
                self.jit_stack_segments.pop();
            }
            self.jit_stack_top = prev_stack_top;
            self.jit_ctx_depth = self.jit_ctx_depth.saturating_sub(1);
            let at_outermost = self.jit_ctx_depth == 0;
            let saved_entry = if saved_ptrs.is_some() {
                self.saved_jit_entries.pop()
            } else {
                None
            };
            let restored_global_ic = saved_entry
                .as_ref()
                .map(|entry| self.global_ic_raw(entry.proto_id));

            let (out_fuel, out_ic_hits, out_has_error, out_pending_error) = if let Some(ctx) =
                self.jit_ctx.as_deref_mut()
            {
                let err_flag = ctx.has_error;
                let pending_err = if err_flag != 0 {
                    ctx.pending_error.take()
                } else {
                    None
                };
                let vals = (ctx.fuel, ctx.ic_hits, err_flag, pending_err);
                ctx.ic_hits = 0;
                if let (Some(entry), Some(s_regs_ptr), Some((s_global_ics_ptr, s_global_ics_len))) =
                    (saved_entry, saved_ptrs, restored_global_ic)
                {
                    ctx.restore_entry(entry);
                    ctx.regs_ptr = s_regs_ptr;
                    ctx.global_ics_ptr = s_global_ics_ptr;
                    ctx.global_ics_len = s_global_ics_len;
                } else if at_outermost {
                    ctx.jit_fp = 0;
                    ctx.active_compiled = std::ptr::null();
                }
                vals
            } else {
                (self.fuel, 0, 0, None)
            };
            self.fuel = out_fuel;
            self.stats.ic_hits += out_ic_hits;
            self.stats.native_jit_executions += 1;

            if was_nested {
                let (fm_ptr, fm_len) = self.heap.fast_meta_raw();
                let is_ptr = self.heap.inline_slots_raw();
                let sg_ptr = self.heap.slot_gen_raw();
                let rs_ptr = self.reg_stack.as_mut_ptr().cast::<u64>();
                let rs_cap = self.reg_stack.len();
                let dt_ptr = self.jit_direct_targets.as_ptr();
                let dt_len = self.jit_direct_targets.len();
                if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                    if ctx.fast_meta_ptr != fm_ptr {
                        ctx.fast_meta_ptr = fm_ptr;
                    }
                    if ctx.fast_meta_len != fm_len {
                        ctx.fast_meta_len = fm_len;
                    }
                    if ctx.inline_slots_ptr != is_ptr {
                        ctx.inline_slots_ptr = is_ptr;
                    }
                    if ctx.slot_gen_ptr != sg_ptr {
                        ctx.slot_gen_ptr = sg_ptr;
                    }
                    if ctx.reg_stack_base_ptr != rs_ptr || ctx.reg_stack_cap != rs_cap {
                        let s_base = ctx.reg_base;
                        ctx.reg_stack_base_ptr = rs_ptr;
                        ctx.reg_stack_cap = rs_cap;
                        ctx.regs_ptr = rs_ptr.wrapping_add(s_base);
                    }
                    if ctx.direct_targets_ptr != dt_ptr || ctx.direct_targets_len != dt_len {
                        ctx.direct_targets_ptr = dt_ptr;
                        ctx.direct_targets_len = dt_len;
                    }
                }
            } else if at_outermost {
                if !self.jit_retired_code.is_empty() {
                    self.clear_retired_jit_if_idle();
                }
                if self
                    .cur_realm
                    .fast_array_iters
                    .iter()
                    .any(|e| e.iter_bits != 0)
                {
                    self.sync_and_clear_fast_array_iters();
                }
            }

            if out_has_error != 0 {
                return Err(out_pending_error
                    .unwrap_or_else(|| EcmaError::TypeError("JIT runtime error".into())));
            }
            if res_bits != TAG_EMPTY {
                return Ok(JsValue::from_bits(res_bits));
            }
            return self.call_value(callee, this_val, args);
        }

        // Sub-path 2: general `fn_ptr` direct `reg_stack` entry (no `Frame` push or arg `Vec`).
        let (compiled_ptr, omit_try_ops, used_opt) = {
            let Some(compiled) = self
                .jit_table
                .get(proto_id as usize)
                .and_then(Option::as_ref)
                .and_then(|e| e.compiled.as_ref())
            else {
                return self.call_value(callee, this_val, args);
            };
            (
                std::sync::Arc::as_ptr(compiled),
                compiled.omit_try_ops(),
                compiled.used_opt(),
            )
        };
        let base = self.reg_top;
        let new_top = base.saturating_add(reg_count);
        if new_top > crate::vm::state::MAX_REG_STACK || !self.grow_reg_stack(new_top) {
            return self.call_value(callee, this_val, args);
        }
        let copy_len = args.len().min(param_count);
        if let Some(regs) = self.reg_stack.get_mut(base..new_top) {
            if copy_len > 0 {
                regs[..copy_len].copy_from_slice(&args[..copy_len]);
            }
            let init_end = if skip_local_init {
                param_count.min(reg_count)
            } else {
                reg_count
            };
            if copy_len < init_end {
                regs[copy_len..init_end].fill(JsValue::undefined());
            }
        }
        self.reg_top = new_top;

        let context_bits = fn_context.map_or(0, |h| JsValue::from_handle(h).to_bits());
        // Push the `FRAME_JIT` record before entering `fn_ptr` so helpers that call
        // `active_frame` (e.g. `jit_exec_single_op` from Baseline `EqEq` on distinct
        // string handles, `jit_context_op`, etc.) operate on the callee's frame and
        // registers instead of the caller's.
        let frame_idx = self.frames.len();
        let mut frame = Frame::new(proto_id, base, reg_count, effective_this);
        frame.flags = crate::vm::FRAME_JIT;
        frame.callee = callee;
        frame.argc = args.len().min(u16::MAX as usize) as u16;
        frame.set_context(fn_context);
        if let Err(err) = self.push_raw_frame(frame) {
            self.reg_top = base;
            return Err(err);
        }

        let mut has_saved = false;
        let ctx_ptr = self.begin_jit_entry(
            &mut has_saved,
            frame_idx,
            proto_id,
            base,
            reg_count,
            this_bits,
            context_bits,
            u32::MAX,
            u64::MAX,
        );
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.cur_argc = args.len() as u32;
        }
        let stack_anchor = 0u64;
        let entry_sp = (&raw const stack_anchor) as usize;
        let prev_stack_top = self.jit_stack_top;
        if prev_stack_top == 0 {
            self.jit_stack_top = entry_sp;
        }
        let pushed_jit_seg = self.jit_stack_segments.last().is_none_or(|&(_, p)| p != 0);
        if pushed_jit_seg {
            self.jit_stack_segments.push((entry_sp, 0));
        }
        let (outcome, effective_pc, check_pc, inlined_protos) =
            crate::jit::runtime::exec_compiled_raw(compiled_ptr, ctx_ptr);
        if pushed_jit_seg {
            self.jit_stack_segments.pop();
        }
        self.jit_stack_top = prev_stack_top;
        let (_, _, _, ctx_baseline_osr_budget, ctx_pending_error) = self.end_jit_entry(has_saved);
        if entry_tier == JitCodeTier::Baseline && ctx_baseline_osr_budget < u64::MAX {
            self.record_baseline_backedge_and_maybe_promote(proto_id, ctx_baseline_osr_budget);
        }

        if let crate::jit::JitOutcome::Value(bits) = outcome {
            let _ = self.pop_frame();
            return Ok(JsValue::from_bits(bits));
        }

        if let Some(f) = self.frames.get_mut(frame_idx) {
            f.flags &= !crate::vm::FRAME_JIT;
        }

        let result = match outcome {
            crate::jit::JitOutcome::Value(bits) => Ok(JsValue::from_bits(bits)),
            crate::jit::JitOutcome::FuelExhausted { .. } => {
                if omit_try_ops {
                    self.sync_omitted_try_stack(frame_idx, proto_id, effective_pc);
                }
                if self.is_stop_requested() {
                    Err(EcmaError::Timeout)
                } else {
                    Err(EcmaError::FuelExhausted)
                }
            }
            crate::jit::JitOutcome::Error { resume_pc: _ } => {
                if omit_try_ops {
                    let throw_pc = if used_opt {
                        effective_pc
                    } else {
                        effective_pc.saturating_sub(1)
                    };
                    self.sync_omitted_try_stack(frame_idx, proto_id, throw_pc);
                }
                self.handle_jit_error(
                    frame_idx,
                    effective_pc,
                    !used_opt && entry_tier != crate::vm::JitCodeTier::Baseline,
                    effective_this,
                    inlined_protos,
                    ctx_pending_error,
                )
            }
            crate::jit::JitOutcome::Bailout { resume_pc: _ } => {
                if omit_try_ops {
                    self.sync_omitted_try_stack(frame_idx, proto_id, effective_pc);
                }
                self.handle_jit_deopt(frame_idx, proto_id, entry_tier, effective_pc, check_pc)
            }
        };
        let _ = self.pop_frame();
        result
    }

    #[cfg(feature = "jit")]
    pub(crate) fn prepare_fast_cmp(
        &mut self,
        cmp_fn: JsValue,
        elem_len: usize,
    ) -> Option<Box<FastJsComparator>> {
        self.prepare_fast_callback_inner(cmp_fn, JsValue::undefined(), 2, elem_len, 16)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn prepare_fast_callback(
        &mut self,
        cb_fn: JsValue,
        this_arg: JsValue,
        argc: usize,
        elem_len: usize,
    ) -> Option<Box<FastJsComparator>> {
        self.prepare_fast_callback_inner(cb_fn, this_arg, argc, elem_len, 4)
    }

    #[cfg(feature = "jit")]
    fn prepare_fast_callback_inner(
        &mut self,
        cb_fn: JsValue,
        this_arg: JsValue,
        argc: usize,
        elem_len: usize,
        min_len: usize,
    ) -> Option<Box<FastJsComparator>> {
        if self.jit_compiler.is_none() || elem_len < min_len {
            return None;
        }
        let h = cb_fn.as_handle()?;
        let (proto_id, bound_this, fn_context) = match self.heap.cell(h)? {
            CellRef::Function(f)
                if f.bound_new_target().is_none_or(|v| v.is_undefined())
                    && !f.is_async()
                    && !f.is_generator()
                    && f.captured_with_stack().is_none() =>
            {
                (f.proto_id(), f.bound_this(), f.context())
            }
            _ => return None,
        };
        if !self.sync_jit {
            self.poll_bg_compilations();
        }
        if let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize)
            && !entry.disabled
            && !entry.optimized
        {
            entry.fast_execs = entry
                .fast_execs
                .saturating_add(u32::try_from(elem_len).unwrap_or(u32::MAX));
        }
        let (is_small_cb, has_cold_ics, proto_ic_epoch, unsupported_cb) =
            self.protos.get(proto_id as usize).map(|p| {
                (
                    p.code.len() <= 64 && p.reg_count <= 32,
                    p.has_ics() && p.ic_epoch == 0,
                    p.ic_epoch,
                    (p.call_flags
                        & (crate::bytecode::CALL_FLAG_HAS_TRY_OR_WITH
                            | crate::bytecode::CALL_FLAG_UNESCAPED_ARGS))
                        != 0,
                )
            })?;
        if unsupported_cb {
            return None;
        }
        // Avoid compiling a callback with completely empty property ICs; let
        // the initial calls warm the ICs in the interpreter/baseline first.
        if has_cold_ics {
            return None;
        }
        let needs_compile = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .is_none_or(|entry| {
                !entry.disabled
                    && (entry.compiled.is_none()
                        || entry.tier == JitCodeTier::Baseline
                        || !entry.optimized
                        || entry.compiled_ic_epoch != proto_ic_epoch)
            });
        if needs_compile {
            if is_small_cb && elem_len >= 64 && self.can_spend_sync_tier2_budget() {
                let prev_sync = self.sync_jit;
                self.sync_jit = true;
                self.maybe_compile_native_jit(proto_id);
                // If first compile produced Tier-1, immediately promote tiny callback to Tier-2.
                let still_unopt = self
                    .jit_table
                    .get(proto_id as usize)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| !e.disabled && e.compiled.is_some() && !e.optimized);
                if still_unopt {
                    if let Some(Some(entry)) = self.jit_table.get_mut(proto_id as usize) {
                        entry.fast_execs = entry.fast_execs.max(512);
                    }
                    self.maybe_compile_native_jit(proto_id);
                }
                self.sync_jit = prev_sync;
            } else {
                self.maybe_compile_native_jit(proto_id);
            }
        }
        let compiled = self
            .jit_table
            .get(proto_id as usize)
            .and_then(Option::as_ref)
            .filter(|entry| !entry.disabled)
            .and_then(|entry| entry.compiled.as_ref().cloned())?;
        let compiled_ptr = std::sync::Arc::as_ptr(&compiled);
        let cache_idx = ((compiled_ptr as usize >> 5) ^ (compiled_ptr as usize >> 11))
            & (FAST_CB_CACHE_LEN - 1);
        let cached = FAST_CB_ELIGIBILITY_CACHE.with(|cache| {
            let c = cache.borrow();
            c[cache_idx].as_ref().and_then(|slot| {
                if std::ptr::eq(slot.weak.as_ptr(), compiled_ptr) {
                    Some((
                        slot.eligible,
                        slot.reg_count,
                        slot.param_count,
                        slot.is_strict,
                        slot.is_arrow,
                    ))
                } else {
                    None
                }
            })
        });
        let (reg_count, param_count, is_strict, is_arrow) = match cached {
            Some((false, ..)) => return None,
            Some((true, rc, pc, strict, arrow)) => {
                if pc > argc {
                    return None;
                }
                (rc, pc, strict, arrow)
            }
            None => {
                let (ok, rc, pc, strict, arrow) = self.protos.get(proto_id as usize).map(|p| {
                    let ok = p.arguments_reg.is_none()
                        && !p.has_rest
                        && !p.is_class_ctor
                        && (p.reg_count as usize) >= (p.param_count as usize)
                        && !p.code.iter().any(|op| {
                            matches!(
                                op,
                                crate::bytecode::OpCode::PushContext { .. }
                                    | crate::bytecode::OpCode::PopContext
                                    | crate::bytecode::OpCode::CopyContext
                                    | crate::bytecode::OpCode::MakeClosure { .. }
                                    | crate::bytecode::OpCode::LoadNewTarget { .. }
                            )
                        });
                    (
                        ok,
                        p.reg_count as usize,
                        p.param_count as usize,
                        p.is_strict,
                        p.is_arrow,
                    )
                })?;
                FAST_CB_ELIGIBILITY_CACHE.with(|cache| {
                    let mut c = cache.borrow_mut();
                    c[cache_idx] = Some(FastCbEligibilitySlot {
                        weak: std::sync::Arc::downgrade(&compiled),
                        reg_count: rc,
                        param_count: pc,
                        is_strict: strict,
                        is_arrow: arrow,
                        eligible: ok,
                    });
                });
                if !ok || pc > argc {
                    return None;
                }
                (rc, pc, strict, arrow)
            }
        };
        self.ensure_jit_ctx_initialized()?;
        let typeof_bits = self.jit_ctx.as_ref()?.typeof_bits;
        self.heap.enable_fast_meta();
        self.ensure_jit_reg_headroom();
        if self.frames.len() >= self.max_call_depth {
            return None;
        }
        if self.reg_top + reg_count > self.reg_stack.len() {
            self.reg_stack
                .resize(self.reg_top + reg_count, JsValue::undefined());
        }
        let mut effective_this = bound_this.unwrap_or(this_arg);
        if !is_arrow && !is_strict && !self.cur_realm.global_this.is_undefined() {
            if effective_this.is_nullish() {
                effective_this = self.cur_realm.global_this;
            } else if !effective_this.is_empty() {
                let is_prim = match effective_this.as_handle() {
                    None => true,
                    Some(th) => matches!(
                        th.kind(),
                        crate::value::HeapKind::String
                            | crate::value::HeapKind::Symbol
                            | crate::value::HeapKind::BigInt
                    ),
                };
                if is_prim {
                    return None;
                }
            }
        }
        let this_bits = effective_this.to_bits();
        let base = self.reg_top;
        self.reg_top = base + reg_count;
        if let Some(regs) = self.reg_stack.get_mut(base..base + reg_count) {
            regs.fill(JsValue::undefined());
        }
        let saved_frames_len = self.frames.len();
        let mut frame = Frame::new(proto_id, base, reg_count, effective_this);
        frame.flags = crate::vm::FRAME_JIT;
        frame.callee = cb_fn;
        frame.argc = argc as u16;
        frame.set_context(fn_context);
        let context_bits = fn_context.map_or(0, |c| JsValue::from_handle(c).to_bits());
        if self.push_raw_frame(frame).is_err() {
            self.reg_top = base;
            return None;
        }
        let (fast_meta_ptr, fast_meta_len) = self.heap.fast_meta_raw();
        let inline_slots_ptr = self.heap.inline_slots_raw();
        let slot_gen_ptr = self.heap.slot_gen_raw();
        let (global_ics_ptr, global_ics_len) = self.global_ic_raw(proto_id);
        let global_epoch_ptr = std::ptr::addr_of!(self.heap.global_value_epoch);
        let global_struct_epoch_ptr = std::ptr::addr_of!(self.heap.global_struct_epoch);
        let scalar_repl_ver_ptr = self.cur_realm.scalar_repl_cell.version_ptr();
        let for_in_ver_ptr = std::ptr::addr_of!(self.cur_realm.for_in_proto_ver);
        let string_proto_ver_ptr = self
            .string_proto_cell()
            .map_or_else(crate::vm::invalid_cell_version_ptr, |c| c.version_ptr());
        let array_props_len_ptr = std::ptr::addr_of!(self.array_props_len);
        let direct_targets_ptr = self.jit_direct_targets.as_ptr();
        let direct_targets_len = self.jit_direct_targets.len();
        let frame_stack = self.frames.prepare_jit(self.max_call_depth);
        let reg_stack_base_ptr = self.reg_stack.as_mut_ptr().cast::<u64>();
        let reg_stack_cap = self.reg_stack.len();
        let reg_top_ptr = std::ptr::addr_of_mut!(self.reg_top);
        let global_this_bits = self.cur_realm.global_this.to_bits();
        let arena_mask = self.heap.arena_mask();
        let arena_base = self.heap.arena_base_mut();
        let alloc = self
            .heap
            .jit_alloc_state(self.cur_realm.object_proto, self.cur_realm.array_proto);
        let realm_index = self.current_realm.index();
        let stop_word_ptr = self.stop_word_ptr();
        let vm_ptr = std::ptr::from_mut(self);
        let ctx = crate::jit::JitContext {
            vm: vm_ptr,
            frame_idx: usize::MAX,
            proto_id,
            realm_index,
            has_error: 0,
            reg_base: base,
            regs_ptr: reg_stack_base_ptr.wrapping_add(base),
            reg_count,
            cur_args_base: base + reg_count,
            cur_argc: 0,
            fast_call_depth: 0,
            fuel: self.fuel,
            out_bits: JsValue::undefined().to_bits(),
            resume_pc: 0,
            jit_fp: 0,
            child_frame_exited: 0,
            resume_pc_is_next: 0,
            caller_call_pc: u32::MAX,
            helpers: std::ptr::addr_of!(crate::jit::DEFAULT_JIT_HELPERS),
            this_bits,
            fast_meta_ptr,
            fast_meta_len,
            inline_slots_ptr,
            slot_gen_ptr,
            global_epoch_ptr,
            global_struct_epoch_ptr,
            scalar_repl_ver_ptr,
            for_in_ver_ptr,
            string_proto_ver_ptr,
            string_proto_idx: self.cur_realm.string_proto.map_or(0, Handle::index),
            symbol_proto_idx: self.cur_realm.symbol_proto.map_or(0, Handle::index),
            function_proto_idx: self.fn_default_proto(false, false).map_or(0, Handle::index),
            array_props_len_ptr,
            iteration_intact_ptr: std::ptr::addr_of!(self.cur_realm.iteration_intact),
            fast_array_iters_ptr: self.cur_realm.fast_array_iters.as_mut_ptr(),
            global_ics_ptr,
            global_ics_len,
            global_lex_ptr: std::ptr::null_mut(),
            global_lex_len: 0,
            global_dict_entries_ptr: std::ptr::null_mut(),
            global_dict_entries_len: 0,
            _global_dict_pad: 0,
            ic_hits: 0,
            typeof_bits,
            ascii_chars_ptr: self.ensure_ascii_char_bits().unwrap_or(std::ptr::null()),
            small_int_strs_ptr: self.small_int_strs.as_ptr(),
            builtin_fn_bits: self.cur_realm.builtin_fn_bits,
            fn_call_bits: self.cur_realm.fn_call_bits,
            fn_apply_bits: self.cur_realm.fn_apply_bits,
            weakmap_get_bits: self.cur_realm.weakmap_get_bits,
            last_bound_call: crate::ic::BoundCallIc::EMPTY,
            direct_targets_ptr,
            direct_targets_len,
            frame_stack,
            reg_stack_base_ptr,
            reg_top_ptr,
            reg_stack_cap,
            native_stack_limit: self.native_stack_limit,
            global_this_bits,
            vm_frames_depth: self.frames.len() as u32,
            context_bits,
            fast_status: 0,
            deopt_site_id: u32::MAX,
            active_compiled: std::ptr::null(),
            pending_error: None,
            baseline_osr_budget: u64::MAX,
            arena_base,
            arena_mask,
            alloc,
            stop_word_ptr,
            mega_prop_cache_ptr: self.mega_prop_cache.as_ptr(),
            obj_has_own_prop_bits: self.current_obj_has_own_prop_bits(),
            object_proto_clean: u32::from(self.is_virtual_alloc_proto_clean()),
            shape_enum_arrays_ptr: self.shape_enum_arrays.as_ptr(),
            shape_enum_arrays_len: self.shape_enum_arrays.len(),
            object_proto_idx: self.object_proto().map_or(0, crate::Handle::index),
            for_in_proto_clean: u32::from(self.proto_chain_has_no_enum_keys(self.object_proto())),
        };
        let last_gc_runs = self.heap.gc_runs();
        let last_reg_stack_cap = self.reg_stack.capacity();
        let pooled = FAST_CB_POOL.with(|pool| pool.borrow_mut().pop());
        let fast = if let Some(mut b) = pooled {
            b.proto_id = proto_id;
            b.compiled = Some(compiled);
            b.reg_count = reg_count;
            b.param_count = param_count;
            b.this_arg = this_arg;
            b.base = base;
            b.saved_frames_len = saved_frames_len;
            b.frame = frame;
            b.last_gc_runs = last_gc_runs;
            b.last_reg_stack_cap = last_reg_stack_cap;
            b.ctx = ctx;
            b
        } else {
            Box::new(FastJsComparator {
                proto_id,
                compiled: Some(compiled),
                reg_count,
                param_count,
                this_arg,
                base,
                saved_frames_len,
                frame,
                last_gc_runs,
                last_reg_stack_cap,
                ctx,
            })
        };
        Some(fast)
    }

    #[cfg(feature = "jit")]
    pub(crate) fn finish_fast_cmp(&mut self, mut fast: Box<FastJsComparator>) {
        while self.frames.len() > fast.saved_frames_len {
            self.frames.pop();
        }
        self.reg_top = fast.base;
        fast.compiled = None;
        fast.ctx.pending_error = None;
        FAST_CB_POOL.with(|pool| {
            let mut p = pool.borrow_mut();
            if p.len() < FAST_CB_POOL_CAP {
                p.push(fast);
            }
        });
    }

    #[cfg(feature = "jit")]
    pub(crate) fn finish_fast_callback(&mut self, fast: Box<FastJsComparator>) {
        self.finish_fast_cmp(fast);
    }

    /// Calls `cb_fn` through the general path while the fast callback's JIT frame is hidden.
    #[cfg(feature = "jit")]
    fn call_fast_callback_slow(
        &mut self,
        fast: &mut FastJsComparator,
        cb_fn: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let prev_top = self.reg_top;
        while self.frames.len() > fast.saved_frames_len {
            self.frames.pop();
        }
        self.reg_top = fast.base;
        let res = self.call_value(cb_fn, fast.this_arg, args);
        if let Err(err) = self.push_raw_frame(fast.frame) {
            self.reg_top = fast.base;
            fast.last_gc_runs = u64::MAX;
            return Err(err);
        }
        self.reg_top = prev_top;
        fast.last_gc_runs = u64::MAX;
        res
    }

    #[cfg(feature = "jit")]
    pub(crate) fn call_fast_cmp(
        &mut self,
        fast: &mut FastJsComparator,
        cmp_fn: JsValue,
        a: JsValue,
        b: JsValue,
    ) -> EcmaResult<JsValue> {
        self.call_fast_callback(fast, cmp_fn, &[a, b])
    }

    #[cfg(feature = "jit")]
    pub(crate) fn call_fast_callback(
        &mut self,
        fast: &mut FastJsComparator,
        cb_fn: JsValue,
        args: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let still_valid = fast.compiled.as_ref().is_some_and(|fc| {
            self.jit_table
                .get(fast.proto_id as usize)
                .and_then(Option::as_ref)
                .is_some_and(|entry| {
                    !entry.disabled
                        && entry
                            .compiled
                            .as_ref()
                            .is_some_and(|c| std::sync::Arc::ptr_eq(c, fc))
                })
        });
        if !still_valid {
            return self.call_fast_callback_slow(fast, cb_fn, args);
        }
        let base = fast.base;
        if let Some(regs) = self.reg_stack.get_mut(base..base + fast.reg_count) {
            let pc = fast.param_count;
            if args.len() >= pc {
                regs[..pc].copy_from_slice(&args[..pc]);
            } else {
                let n = args.len();
                regs[..n].copy_from_slice(args);
                regs[n..pc].fill(JsValue::undefined());
            }
        }
        let gc_runs = self.heap.gc_runs();
        let reg_stack_cap = self.reg_stack.capacity();
        if gc_runs != fast.last_gc_runs || reg_stack_cap != fast.last_reg_stack_cap {
            let (fast_meta_ptr, fast_meta_len) = self.heap.fast_meta_raw();
            let reg_stack_base_ptr = self.reg_stack.as_mut_ptr().cast::<u64>();
            let arena_base = self.heap.arena_base_mut();
            fast.ctx.vm = std::ptr::from_mut(self);
            fast.ctx.reg_base = base;
            fast.ctx.regs_ptr = reg_stack_base_ptr.wrapping_add(base);
            fast.ctx.reg_stack_base_ptr = reg_stack_base_ptr;
            fast.ctx.fast_meta_ptr = fast_meta_ptr;
            fast.ctx.fast_meta_len = fast_meta_len;
            fast.ctx.inline_slots_ptr = self.heap.inline_slots_raw();
            fast.ctx.slot_gen_ptr = self.heap.slot_gen_raw();
            fast.ctx.frame_stack = self.frames.prepare_jit(self.max_call_depth);
            fast.ctx.native_stack_limit = self.native_stack_limit;
            fast.ctx.reg_top_ptr = std::ptr::addr_of_mut!(self.reg_top);
            fast.ctx.arena_base = arena_base;
            fast.ctx.arena_mask = self.heap.arena_mask();
            fast.ctx.alloc = self
                .heap
                .jit_alloc_state(self.cur_realm.object_proto, self.cur_realm.array_proto);
            let (global_ics_ptr, global_ics_len) = self.global_ic_raw(fast.proto_id);
            fast.ctx.global_ics_ptr = global_ics_ptr;
            fast.ctx.global_ics_len = global_ics_len;
            fast.ctx.direct_targets_ptr = self.jit_direct_targets.as_ptr();
            fast.ctx.direct_targets_len = self.jit_direct_targets.len();
            fast.ctx.reg_stack_cap = self.reg_stack.len();
            fast.last_gc_runs = gc_runs;
            fast.last_reg_stack_cap = reg_stack_cap;
        }
        fast.ctx.fuel = self.fuel;
        fast.ctx.has_error = 0;
        fast.ctx.out_bits = JsValue::undefined().to_bits();
        fast.ctx.resume_pc = u32::MAX;
        fast.ctx.deopt_site_id = u32::MAX;
        fast.ctx.ic_hits = 0;
        fast.ctx.pending_error = None;
        fast.ctx.jit_fp = 0;
        fast.ctx.child_frame_exited = 0;
        fast.ctx.resume_pc_is_next = 0;
        fast.ctx.caller_call_pc = u32::MAX;
        fast.ctx.vm_frames_depth = self.frames.len() as u32;

        let Some(compiled) = fast.compiled.as_ref() else {
            return self.call_fast_callback_slow(fast, cb_fn, args);
        };
        let compiled_ptr = std::sync::Arc::as_ptr(compiled);
        let used_opt = compiled.used_opt();
        let omit_try_ops = compiled.omit_try_ops();
        let entry_tier = self
            .jit_table
            .get(fast.proto_id as usize)
            .and_then(Option::as_ref)
            .map_or(JitCodeTier::CraneliftSpeed, |e| e.tier);
        let stack_anchor = 0u64;
        let entry_sp = (&raw const stack_anchor) as usize;
        let prev_stack_top = self.jit_stack_top;
        if prev_stack_top == 0 {
            self.jit_stack_top = entry_sp;
        }
        let pushed_jit_seg = self.jit_stack_segments.last().is_none_or(|&(_, p)| p != 0);
        if pushed_jit_seg {
            self.jit_stack_segments.push((entry_sp, 0));
        }
        self.jit_ctx_depth += 1;
        self.active_fast_jit_ctxs.push(&raw const fast.ctx);
        let (outcome, effective_pc, check_pc, inlined_protos) =
            crate::jit::runtime::exec_compiled_raw(compiled_ptr, &mut fast.ctx);
        self.active_fast_jit_ctxs.pop();
        self.jit_ctx_depth = self.jit_ctx_depth.saturating_sub(1);
        if pushed_jit_seg {
            self.jit_stack_segments.pop();
        }
        self.jit_stack_top = prev_stack_top;
        self.fuel = fast.ctx.fuel;
        self.stats.ic_hits += fast.ctx.ic_hits;
        self.stats.native_jit_executions += 1;
        if used_opt {
            self.stats.opt_runs += 1;
        } else {
            self.stats.legacy_tier2_runs += 1;
        }

        match outcome {
            crate::jit::JitOutcome::Value(bits) => Ok(JsValue::from_bits(bits)),
            crate::jit::JitOutcome::FuelExhausted { .. } => {
                if self.is_stop_requested() {
                    Err(EcmaError::Timeout)
                } else {
                    Err(EcmaError::FuelExhausted)
                }
            }
            crate::jit::JitOutcome::Error { .. } => {
                let pending = fast.ctx.pending_error.take();
                let frame_idx = fast.saved_frames_len;
                let prev_top = self.reg_top;
                if let Some(f) = self.frames.get_mut(frame_idx) {
                    f.flags &= !crate::vm::FRAME_JIT;
                }
                let is_legacy_cranelift =
                    !used_opt && entry_tier != crate::vm::JitCodeTier::Baseline;
                if omit_try_ops {
                    let try_pc = if is_legacy_cranelift {
                        effective_pc.saturating_sub(1)
                    } else {
                        effective_pc
                    };
                    self.sync_omitted_try_stack(frame_idx, fast.proto_id, try_pc);
                }
                let res = self.handle_jit_error(
                    frame_idx,
                    effective_pc,
                    is_legacy_cranelift,
                    fast.this_arg,
                    inlined_protos,
                    pending,
                );
                while self.frames.len() > fast.saved_frames_len {
                    self.frames.pop();
                }
                if let Err(err) = self.push_raw_frame(fast.frame) {
                    self.reg_top = fast.base;
                    fast.last_gc_runs = u64::MAX;
                    return Err(err);
                }
                self.reg_top = prev_top;
                fast.last_gc_runs = u64::MAX;
                res
            }
            crate::jit::JitOutcome::Bailout { .. } => {
                let frame_idx = fast.saved_frames_len;
                let prev_top = self.reg_top;
                if omit_try_ops {
                    self.sync_omitted_try_stack(frame_idx, fast.proto_id, effective_pc);
                }
                let res = self.handle_jit_deopt(
                    frame_idx,
                    fast.proto_id,
                    entry_tier,
                    effective_pc,
                    check_pc,
                );
                while self.frames.len() > fast.saved_frames_len {
                    self.frames.pop();
                }
                if let Err(err) = self.push_raw_frame(fast.frame) {
                    self.reg_top = fast.base;
                    fast.last_gc_runs = u64::MAX;
                    return Err(err);
                }
                self.reg_top = prev_top;
                fast.last_gc_runs = u64::MAX;
                res
            }
        }
    }
}

/// Cached callback eligibility entry keyed by a `Weak` handle to a live
/// `CompiledNativeFn`. Holding the `Weak` keeps the `ArcInner` allocation
/// alive so no distinct compilation can reuse the same address while occupied.
#[cfg(feature = "jit")]
struct FastCbEligibilitySlot {
    weak: std::sync::Weak<crate::jit::CompiledNativeFn>,
    reg_count: usize,
    param_count: usize,
    is_strict: bool,
    is_arrow: bool,
    eligible: bool,
}

#[cfg(feature = "jit")]
const FAST_CB_CACHE_LEN: usize = 64;

#[cfg(feature = "jit")]
const FAST_CB_POOL_CAP: usize = 8;

#[cfg(feature = "jit")]
thread_local! {
    static FAST_CB_ELIGIBILITY_CACHE: std::cell::RefCell<
        Box<[Option<FastCbEligibilitySlot>; FAST_CB_CACHE_LEN]>,
    > = std::cell::RefCell::new(Box::new(std::array::from_fn(|_| None)));
    #[allow(clippy::vec_box)]
    static FAST_CB_POOL: std::cell::RefCell<Vec<Box<FastJsComparator>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Pre-bound native JIT callback state hoisted out of `Array.prototype` HOF loops.
#[cfg(feature = "jit")]
pub(crate) struct FastJsComparator {
    proto_id: u32,
    compiled: Option<std::sync::Arc<crate::jit::CompiledNativeFn>>,
    reg_count: usize,
    param_count: usize,
    this_arg: JsValue,
    base: usize,
    saved_frames_len: usize,
    frame: Frame,
    last_gc_runs: u64,
    last_reg_stack_cap: usize,
    ctx: crate::jit::JitContext,
}

/// Outcome returned by `Vm::try_exec_osr`.
#[cfg(feature = "jit")]
pub(super) enum OsrOutcome {
    /// OSR was skipped; interpreter should jump to the loop header normally.
    Skip,
    /// JIT executed and deoptimized; frame registers and `ip` are already restored.
    Deopt,
    /// JIT executed the frame through its `Return` instruction.
    Return(JsValue),
    /// JIT hit fuel exhaustion or a runtime error.
    Error(EcmaError),
}

#[cfg(all(test, feature = "jit"))]
mod jit_deopt_tests {
    fn sync_jit_cfg() -> VmConfig {
        VmConfig {
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            baseline_threshold: u32::MAX,
            ..VmConfig::default()
        }
    }
    use super::*;
    use crate::vm::VmConfig;

    fn run_script(vm: &mut Vm, src: &str) -> EcmaResult<JsValue> {
        vm.eval_source(src)
    }

    #[test]
    fn smi_osr_uses_unboxed_cache() -> EcmaResult<()> {
        let mut vm = Vm::new(sync_jit_cfg());
        if vm.jit_compiler.is_none() {
            return Ok(());
        }
        let val = run_script(
            &mut vm,
            "let s = 0; for (let i = 0; i < 5000; i++) { s = s + i; } s;",
        )?;
        assert_eq!(val.as_number(), Some(12_497_500.0));
        assert!(!vm.osr_unboxed_cache.is_empty());
        assert!(vm.osr_boxed_cache.is_empty());
        for entry in vm.osr_unboxed_cache.values() {
            assert_eq!(entry.deopt_count, 0);
            assert!(!entry.disabled);
        }
        Ok(())
    }

    #[test]
    fn jit_baseline_direct_call_child_bailout_does_not_reexecute_side_effects() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            hot_threshold: 8,
            baseline_threshold: 4,
            jit_loop_free_threshold: 8,
            ..VmConfig::default()
        })?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let val = realm.eval(
            "let calls = 0;
             function parseRow(n) {
                 calls = calls + 1;
                 if (typeof n.date === 'string') {
                     n.date = { raw: n.date };
                 } else {
                     throw new Error('double execution');
                 }
                 // Trigger a real mid-body bailout after n.date is mutated when
                 // n.extra changes from Smi to an object with valueOf.
                 const v = n.extra + 1;
                 return v > 0 ? n : null;
             }
             function run(rows) {
                 let out = 0;
                 for (let i = 0; i < rows.length; i++) {
                     const r = parseRow(rows[i]);
                     if (r && r.date && r.date.raw === 'd' + i) out++;
                 }
                 return out;
             }
             const rows = [];
             for (let i = 0; i < 40; i++) {
                 rows.push({
                     date: 'd' + i,
                     extra: i < 25 ? 1 : { valueOf() { return 2; } },
                 });
             }
             const ok = run(rows);
             calls * 1000 + ok;",
        )?;
        assert_eq!(val.as_number(), Some(40_040.0));
        Ok(())
    }

    #[test]
    fn jit_baseline_direct_call_child_bailout_preserves_callee_upvalues() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            hot_threshold: 8,
            baseline_threshold: 4,
            jit_loop_free_threshold: 8,
            ..VmConfig::default()
        })?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let val = realm.eval(
            "(function() {
                 const S = { cleanData(x) { return x + 10; } };
                 function removeInner(item) {
                     // Trigger a mid-body bailout before reading upvalue `S`.
                     const v = item.extra + 1;
                     return S.cleanData(v);
                 }
                 function run(items) {
                     let sum = 0;
                     for (let i = 0; i < items.length; i++) {
                         sum += removeInner(items[i]);
                     }
                     return sum;
                 }
                 const items = [];
                 for (let i = 0; i < 40; i++) {
                     items.push({
                         extra: i < 25 ? 1 : { valueOf() { return 2; } },
                     });
                 }
                 return run(items);
             })();",
        )?;
        // 25 * (1 + 1 + 10) + 15 * (2 + 1 + 10) = 300 + 195 = 495
        assert_eq!(val.as_number(), Some(495.0));
        Ok(())
    }

    #[test]
    fn jit_final_shape_object_literal_init_and_proto_setter_fallback() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..sync_jit_cfg()
        })?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let val = realm.eval(
            "function make(n) { \
                const out = []; \
                for (let i = 0; i < n; i++) { \
                    out.push({ a: i, b: i + 1 }); \
                } \
                let sum = 0; \
                for (let i = 0; i < out.length; i++) { \
                    sum += out[i].a + out[i].b; \
                } \
                return sum; \
            } \
            make(1500);",
        )?;
        assert_eq!(val.as_number(), Some(2_250_000.0));
        for entry in realm.vm().jit_table.iter().flatten() {
            assert_eq!(entry.deopt_count, 0);
        }

        let setter_hits = realm.eval(
            "let hits = 0; \
            Object.defineProperty(Object.prototype, 'b', { \
                set(v) { hits += v; }, \
                configurable: true \
            }); \
            const res = make(5); \
            delete Object.prototype.b; \
            res === 25 ? hits : -1;",
        )?;
        assert_eq!(setter_hits.as_number(), Some(0.0));

        // Self-mutating initializer (`x += 2`) must not be rewound twice on proto setter bailout.
        let x_after = realm.eval(
            "let x = 0; \
            function makeMut(n) { \
                let last = null; \
                for (let i = 0; i < n; i++) { \
                    last = { a: x + 1, b: (x += 2) }; \
                } \
                return last; \
            } \
            makeMut(1500); \
            const before = x; \
            Object.defineProperty(Object.prototype, 'b', { \
                set(_v) {}, \
                configurable: true \
            }); \
            makeMut(1); \
            delete Object.prototype.b; \
            x - before;",
        )?;
        assert_eq!(x_after.as_number(), Some(2.0));
        Ok(())
    }

    #[test]
    fn osr_deopt_loop_caps_and_disables() -> EcmaResult<()> {
        let mut vm = Vm::new(sync_jit_cfg());
        if vm.jit_compiler.is_none() {
            return Ok(());
        }
        let src = "function f(n, x) { let s = 0; for (let i = 0; i < n; i++) { s = s + (x | 0); } return s; } f(2000, 1);";
        let _ = run_script(&mut vm, src)?;
        for _ in 0..(MAX_JIT_DEOPTS + 2) {
            let _ = run_script(&mut vm, "f(2000, true);")?;
        }
        let disabled_entry = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .find(|e| e.disabled);
        assert!(
            disabled_entry.is_some(),
            "expected disabled OSR entry after repeated bailouts"
        );
        if let Some(entry) = disabled_entry {
            assert_eq!(entry.deopt_count, MAX_JIT_DEOPTS);
            assert!(entry.disabled);
            let execs_after_disable = vm.stats.native_jit_executions;
            let _ = run_script(&mut vm, "f(2000, true);")?;
            assert_eq!(vm.stats.native_jit_executions, execs_after_disable);
        }
        Ok(())
    }

    #[test]
    fn whole_function_deopt_caps_and_disables() -> EcmaResult<()> {
        // With Baseline enabled, repeated Tier-2 bailouts downgrade to Baseline rather than
        // stranding a hot function in the interpreter.
        let mut base_cfg = sync_jit_cfg();
        base_cfg.baseline_threshold = 8;
        base_cfg.jit_loop_free_threshold = 100;
        let mut vm_base = Vm::new(base_cfg);
        if vm_base.jit_compiler.is_none() {
            return Ok(());
        }
        let _ = run_script(
            &mut vm_base,
            "var sink = 0; function bit(x) { sink = 1; return x | 0; } for (let i = 0; i < 2500; i++) { bit(1); }",
        )?;
        for _ in 0..(MAX_JIT_DEOPTS + 4) {
            let _ = run_script(&mut vm_base, "bit(true);")?;
        }
        let still_compiled = vm_base
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .find(|e| e.compiled.is_some() && !e.disabled);
        assert!(
            still_compiled.is_some(),
            "expected hot function to remain compiled (Tier-2 or Baseline), not disabled into interpreter"
        );

        // With Baseline disabled, repeated Tier-2 bailouts still cap and disable.
        let mut no_base_cfg = sync_jit_cfg();
        no_base_cfg.baseline_threshold = u32::MAX;
        let mut vm = Vm::new(no_base_cfg);
        if vm.jit_compiler.is_none() {
            return Ok(());
        }
        let _ = run_script(
            &mut vm,
            "let sink = 0; function bit(x) { sink = 1; return x | 0; } for (let i = 0; i < 1000; i++) { bit(1); }",
        )?;
        let has_compiled = vm
            .jit_table
            .iter()
            .any(|slot| matches!(slot, Some(e) if e.compiled.is_some()));
        assert!(
            has_compiled,
            "expected function to compile before deopt test"
        );
        for _ in 0..(MAX_JIT_DEOPTS + 4) {
            let _ = run_script(&mut vm, "bit(true);")?;
        }
        let disabled_entry = vm
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .find(|e| e.disabled);
        assert!(
            disabled_entry.is_some(),
            "expected disabled JIT entry after repeated bailouts"
        );
        if let Some(entry) = disabled_entry {
            assert_eq!(entry.deopt_count, MAX_JIT_DEOPTS);
            assert!(entry.disabled);
            let execs_after_disable = vm.stats.native_jit_executions;
            let _ = run_script(&mut vm, "bit(true);")?;
            assert_eq!(vm.stats.native_jit_executions, execs_after_disable);
        }
        Ok(())
    }

    #[test]
    fn jit_bitwise_float_and_wraparound_no_deopt() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let src = r#"
            function checkBitwise() {
                let ok = 0;
                for (let i = 0; i < 2000; i++) {
                    if ((1.5 | 0) === 1 &&
                        (-1.9 | 0) === -1 &&
                        (4294967297.0 | 0) === 1 &&
                        (NaN | 0) === 0 &&
                        (Infinity | 0) === 0 &&
                        (~1.5) === -2) {
                        ok++;
                    }
                }
                return ok;
            }
            checkBitwise();
        "#;
        let val = realm.eval(src)?;
        assert_eq!(val.as_number(), Some(2000.0));
        assert!(
            realm.stats().native_jit_compilations > 0,
            "expected JIT compilation for float/wraparound bitwise ops"
        );
        let vm = realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts for float/wraparound bitwise ops"
        );
        Ok(())
    }

    #[test]
    fn jit_strict_eq_truthy_typeof_no_deopt() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let src = r#"
            function checkOps(zeroBigInt) {
                const obj = { a: 1 };
                const other = { a: 1 };
                let ok = 0;
                for (let i = 0; i < 2000; i++) {
                    if (obj === obj &&
                        !(obj === other) &&
                        "ab" === ("a" + "b") &&
                        !(NaN === NaN) &&
                        (-0.0 === +0.0) &&
                        (typeof 1 === "number") &&
                        (typeof 1.5 === "number") &&
                        (typeof true === "boolean") &&
                        (typeof undefined === "undefined") &&
                        (typeof null === "object") &&
                        (typeof obj === "object")) {
                        if (obj) {
                            if ("") {
                                ok -= 100;
                            } else if ("x") {
                                if (zeroBigInt) {
                                    ok -= 100;
                                } else {
                                    ok++;
                                }
                            }
                        }
                    }
                }
                return ok;
            }
            checkOps(0n);
        "#;
        let val = realm.eval(src)?;
        assert_eq!(val.as_number(), Some(2000.0));
        assert!(
            realm.stats().native_jit_compilations > 0,
            "expected JIT compilation for strict eq / truthy / typeof"
        );
        let vm = realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts for strict eq / truthy / typeof"
        );
        Ok(())
    }

    #[test]
    fn jit_dynamic_ic_recompiles_bounded_and_respects_disabled() -> EcmaResult<()> {
        let mut vm = Vm::new(sync_jit_cfg());
        if vm.jit_compiler.is_none() {
            return Ok(());
        }
        let _ = run_script(
            &mut vm,
            "let sink = 0; function getX(o) { sink = 1; return o.x; } function getY(o) { sink = 2; return o.y; } for (let i = 0; i < 1000; i++) { getX({ x: 1 }); getY({ y: 2 }); }",
        )?;
        let get_x_id = vm
            .protos
            .iter()
            .position(|p| p.name.as_deref() == Some("getX"))
            .unwrap_or(usize::MAX);
        assert!(
            get_x_id != usize::MAX,
            "expected compiled prototype for getX"
        );
        let get_x_u32 = get_x_id as u32;
        let initial_compiles = vm.stats.native_jit_compilations;
        let initial_epoch = vm.protos[get_x_id].ic_epoch;
        let entry = vm.jit_table[get_x_id].as_ref();
        assert!(entry.is_some_and(|e| e.compiled.is_some()
            && e.compiled_ic_epoch == initial_epoch
            && e.recompile_count == 0));
        let will_tier_up = entry.is_some_and(|e| {
            !e.optimized
                && e.fast_execs >= Vm::tier_up_threshold(vm.protos[get_x_id].has_loop, false)
        });

        // Bump ic_epoch past MAX_JIT_RECOMPILES and verify recompilation stops at the bound.
        for step in 1..=(u32::from(MAX_JIT_RECOMPILES) + 2) {
            vm.protos[get_x_id].ic_epoch = initial_epoch.wrapping_add(step);
            vm.maybe_compile_native_jit(get_x_u32);
        }
        let expected_recompiles = MAX_JIT_RECOMPILES;
        assert_eq!(
            vm.stats.native_jit_compilations,
            initial_compiles + u64::from(expected_recompiles) + u64::from(will_tier_up)
        );
        let entry = vm.jit_table[get_x_id].as_ref();
        assert!(entry.is_some_and(|e| e.recompile_count == expected_recompiles));

        // Disabled entry must never be recompiled even when ic_epoch advances.
        let get_y_id = vm
            .protos
            .iter()
            .position(|p| p.name.as_deref() == Some("getY"))
            .unwrap_or(usize::MAX);
        assert!(
            get_y_id != usize::MAX,
            "expected compiled prototype for getY"
        );
        if let Some(Some(e)) = vm.jit_table.get_mut(get_y_id) {
            e.disabled = true;
            e.deopt_count = MAX_JIT_DEOPTS;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while !vm.pending_bg_jobs.is_empty() && std::time::Instant::now() < deadline {
            vm.poll_bg_compilations();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        vm.poll_bg_compilations();
        let compiles_before_disabled = vm.stats.native_jit_compilations;
        vm.protos[get_y_id].ic_epoch = vm.protos[get_y_id].ic_epoch.wrapping_add(1);
        vm.maybe_compile_native_jit(get_y_id as u32);
        let _ = run_script(&mut vm, "getY({ y: 9 });")?;
        assert_eq!(vm.stats.native_jit_compilations, compiles_before_disabled);
        let y_entry = vm.jit_table[get_y_id].as_ref();
        assert!(y_entry.is_some_and(|e| e.disabled && e.recompile_count == 0));
        Ok(())
    }

    #[test]
    fn jit_proto_ic_object_array_string_and_invalidation() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        // Object prototype chain IC + proto mutation + Object.setPrototypeOf invalidation.
        let hits_before_obj = realm.vm().stats.ic_hits;
        let obj_val = realm.eval(
            r#"
                const p1 = { x: 10 };
                const p2 = { x: 99 };
                const o = Object.create(p1);
                function readObj(obj) {
                    let s = 0;
                    for (let i = 0; i < 1500; i++) s += obj.x;
                    return s;
                }
                const r1 = readObj(o);
                p1.x = 20;
                const r2 = readObj(o);
                Object.setPrototypeOf(o, p2);
                const r3 = readObj(o);
                r1 * 10000000 + r2 * 1000 + r3;
            "#,
        )?;
        let expected_obj = (15_000_i64 * 10_000_000) + (30_000_i64 * 1000) + (1500_i64 * 99);
        assert_eq!(obj_val.as_number(), Some(expected_obj as f64));
        assert!(
            realm.vm().stats.ic_hits > hits_before_obj,
            "expected Object prototype IC hits in hot JIT loop"
        );

        // Array prototype IC + invalidation on own named property (array_props_len > 0).
        let hits_before_arr = realm.vm().stats.ic_hits;
        let arr_r1 = realm.eval(
            r#"
                Array.prototype.__p34 = 7;
                const arr = [1, 2];
                function readArr(a) {
                    let s = 0;
                    for (let i = 0; i < 1500; i++) s += a.__p34;
                    return s;
                }
                readArr(arr);
            "#,
        )?;
        assert_eq!(arr_r1.as_number(), Some(10_500.0));
        assert!(
            realm.vm().stats.ic_hits > hits_before_arr,
            "expected Array prototype IC hits in hot JIT loop"
        );
        let arr_r2 = realm.eval(
            r#"
                arr.__p34 = 42;
                const res = readArr(arr);
                delete Array.prototype.__p34;
                res;
            "#,
        )?;
        assert_eq!(arr_r2.as_number(), Some(63_000.0));
        assert!(
            realm.vm().array_props_len > 0,
            "expected array_props_len > 0 after setting custom array property"
        );

        // String prototype IC + prototype mutation invalidation.
        let hits_before_str = realm.vm().stats.ic_hits;
        let str_val = realm.eval(
            r#"
                String.prototype.__p34s = 3;
                function readStr(str) {
                    let s = 0;
                    for (let i = 0; i < 1500; i++) s += str.__p34s;
                    return s;
                }
                const s1 = readStr("hello");
                String.prototype.__p34s = 5;
                const s2 = readStr("hello");
                delete String.prototype.__p34s;
                s1 * 10000 + s2;
            "#,
        )?;
        assert_eq!(str_val.as_number(), Some(45_007_500.0));
        assert!(
            realm.vm().stats.ic_hits > hits_before_str,
            "expected String prototype IC hits in hot JIT loop"
        );
        Ok(())
    }

    #[test]
    fn jit_direct_native_call_fast_path_and_strict_this() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;

        // 1. Hot leaf calls (B05/B09-style) exercise direct native-to-native call path.
        let sum_val = realm.eval(
            r#"
                let sink = 0;
                function addLeaf(a, b) {
                    sink = a;
                    return a + b;
                }
                function driveLeaf(n) {
                    let s = 0;
                    for (let i = 0; i < n; i++) {
                        s += addLeaf(i, 1);
                    }
                    return s;
                }
                driveLeaf(5000);
            "#,
        )?;
        assert_eq!(sum_val.as_number(), Some(12_502_500.0));
        assert!(
            realm
                .vm()
                .jit_direct_targets
                .iter()
                .any(|t| !t.fn_ptr.is_null()),
            "expected at least one populated direct native call target"
        );

        // 2. Strict vs sloppy `this` coercion across direct calls.
        let this_res = realm.eval(
            r#"
                function strictThis() {
                    "use strict";
                    return this === undefined ? 1 : 0;
                }
                function sloppyThis() {
                    return this === globalThis ? 1 : 0;
                }
                function callBoth() {
                    let s = 0;
                    for (let i = 0; i < 2000; i++) {
                        s += strictThis() * 10 + sloppyThis();
                    }
                    return s;
                }
                callBoth();
            "#,
        )?;
        assert_eq!(this_res.as_number(), Some(22_000.0));

        // 3. argc < param_count fills missing parameters with `undefined`.
        let arity_res = realm.eval(
            r#"
                function missingArgs(a, b, c) {
                    return (a === 7 ? 1 : 0) + (b === undefined ? 2 : 0) + (c === undefined ? 4 : 0);
                }
                function driveArity() {
                    let s = 0;
                    for (let i = 0; i < 2000; i++) {
                        s += missingArgs(7);
                    }
                    return s;
                }
                driveArity();
            "#,
        )?;
        assert_eq!(arity_res.as_number(), Some(14_000.0));

        // 4. Error().stack includes direct-called callee frame.
        let stack_res = realm.eval(
            r#"
                function deepLeaf(makeErr) {
                    if (makeErr) return new Error("boom").stack;
                    return 0;
                }
                function callerFrame(n) {
                    let out = "";
                    for (let i = 0; i < n; i++) {
                        out = deepLeaf(i === n - 1);
                    }
                    return out;
                }
                callerFrame(2000);
            "#,
        )?;
        let stack_str = stack_res
            .as_handle()
            .and_then(|h| realm.vm().heap.as_str(JsValue::from_handle(h)))
            .unwrap_or_default();
        assert!(
            stack_str.contains("deepLeaf"),
            "expected stack trace to contain direct-called callee frame 'deepLeaf', got: {stack_str}"
        );
        assert!(
            stack_str.contains("callerFrame"),
            "expected stack trace to contain caller frame 'callerFrame', got: {stack_str}"
        );

        // 5. Child bailout resumes cleanly without duplicating side effects.
        let bail_res = realm.eval(
            r#"
                let sideEffects = 0;
                function maybeBail(flag) {
                    sideEffects += 1;
                    if (flag) {
                        const o = {};
                        o.x = 1;
                        return sideEffects;
                    }
                    return 0;
                }
                function driveBail() {
                    for (let i = 0; i < 2000; i++) {
                        maybeBail(i === 1999);
                    }
                    return sideEffects;
                }
                driveBail();
            "#,
        )?;
        assert_eq!(bail_res.as_number(), Some(2000.0));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_builtin_intrinsics_array_string_math_and_guards() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let res = realm.eval(
            r#"
                function testArr(arr) {
                    let s = 0;
                    for (let i = 0; i < 200; i++) {
                        arr.push(i);
                        s += arr[0];
                        s += arr.pop();
                    }
                    return s;
                }
                const a = [];
                const arrSum = testArr(a);

                const patched = [1, 2];
                patched.push = function(x) { return 999; };
                const patchedRes = patched.push(3);

                const frozen = Object.freeze([10, 20]);
                let frozenThrew = false;
                try {
                    frozen.push(30);
                } catch (e) {
                    frozenThrew = true;
                }

                function testStr(s) {
                    let out = "";
                    for (let i = 0; i < 150; i++) {
                        out = s.charAt(i % 4) + s.slice(1, 3) + s.slice(-2, -1);
                    }
                    return out;
                }
                const strAscii = testStr("abcd");
                const strNonAsciiChar = "héllo".charAt(1);
                const strNonAsciiSlice = "héllo".slice(1, 3);

                function testCharCode(s) {
                    let sum = 0;
                    for (let i = 0; i < 150; i++) {
                        sum += s.charCodeAt(i % 4);
                    }
                    return sum;
                }
                const ccAscii = testCharCode("abcd");
                const ccOob = Number.isNaN("abcd".charCodeAt(10));
                const ccPair = "😀".charCodeAt(0);

                function testMath(x) {
                    let acc = 0;
                    for (let i = 0; i < 200; i++) {
                        acc = Math.floor(x) + Math.abs(-3.5) + Math.sqrt(9);
                    }
                    return acc;
                }
                const mathFloat = testMath(2.7);
                const mathNegZero = Object.is(Math.abs(-0.0), 0.0);
                const mathNaN = Number.isNaN(Math.sqrt(-1));
                const mathSmi = Math.floor(7);
                const mathAbsPos = Math.abs(42);
                const mathAbsNeg = Math.abs(-42);
                const mathAbsZero = Math.abs(0);
                const mathAbsMin = Math.abs(-2147483648);

                const ne = [1, 2];
                Object.preventExtensions(ne);
                const nePopOk = ne.pop() === 2 && ne.length === 1;

                [
                    arrSum, patchedRes, frozenThrew, strAscii, strNonAsciiSlice,
                    mathFloat, mathNegZero, mathNaN, mathSmi, strNonAsciiChar, nePopOk,
                    ccAscii, ccOob, ccPair, mathAbsPos, mathAbsNeg, mathAbsZero, mathAbsMin,
                ];
            "#,
        )?;
        let Some(arr) = res.as_handle() else {
            return Err(EcmaError::TypeError("expected array result".into()));
        };
        let get_idx = |i: usize| -> JsValue {
            realm
                .vm()
                .heap
                .array(arr)
                .and_then(|v| v.at(i))
                .unwrap_or_else(JsValue::undefined)
        };
        assert_eq!(get_idx(0).as_number(), Some(39_800.0));
        assert_eq!(get_idx(11).as_number(), Some(14_773.0));
        assert_eq!(get_idx(12).as_bool(), Some(true));
        assert_eq!(get_idx(13).as_number(), Some(0xD83D as f64));
        assert_eq!(get_idx(14).as_number(), Some(42.0));
        assert_eq!(get_idx(15).as_number(), Some(42.0));
        assert_eq!(get_idx(16).as_number(), Some(0.0));
        assert_eq!(get_idx(17).as_number(), Some(2_147_483_648.0));
        assert_eq!(get_idx(1).as_number(), Some(999.0));
        assert_eq!(get_idx(2).as_bool(), Some(true));
        assert_eq!(
            get_idx(3)
                .as_handle()
                .and_then(|h| realm.vm().heap.get_string(h))
                .as_deref(),
            Some("bbcc")
        );
        assert_eq!(
            get_idx(4)
                .as_handle()
                .and_then(|h| realm.vm().heap.get_string(h))
                .as_deref(),
            Some("él")
        );
        assert_eq!(get_idx(5).as_number(), Some(8.5));
        assert_eq!(get_idx(6).as_bool(), Some(true));
        assert_eq!(get_idx(7).as_bool(), Some(true));
        assert_eq!(get_idx(8).as_number(), Some(7.0));
        assert_eq!(
            get_idx(9)
                .as_handle()
                .and_then(|h| realm.vm().heap.get_string(h))
                .as_deref(),
            Some("é")
        );
        assert_eq!(get_idx(10).as_bool(), Some(true));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_math_sin_cos_min_max_imul_intrinsics() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let res = realm.eval(
            r#"
                function testTrig(x) {
                    let s = 0;
                    for (let i = 0; i < 200; i++) {
                        s = Math.sin(x) + Math.cos(x);
                    }
                    return s;
                }
                const trig0 = Math.sin(0) === 0 && Math.cos(0) === 1;
                const trig1 = testTrig(1.0);

                function testMinMax(a, b) {
                    let out = 0;
                    for (let i = 0; i < 200; i++) {
                        out = Math.min(a, b) + Math.max(a, b);
                    }
                    return out;
                }
                const mmSum = testMinMax(3, -5);
                const minVal = Math.min(3, -5);
                const maxVal = Math.max(3, -5);
                function testMin(a, b) {
                    let out = 0;
                    for (let i = 0; i < 200; i++) {
                        out = Math.min(a, b);
                    }
                    return out;
                }
                function testMax(a, b) {
                    let out = 0;
                    for (let i = 0; i < 200; i++) {
                        out = Math.max(a, b);
                    }
                    return out;
                }
                const minNegZero = Object.is(testMin(-0, 0), -0) && Object.is(testMin(0, -0), -0);
                const maxPosZero = Object.is(testMax(-0, 0), 0);
                const minNaN = Number.isNaN(testMin(1, NaN));
                const maxNaN = Number.isNaN(testMax(NaN, 1));

                function testImul(a, b) {
                    let out = 0;
                    for (let i = 0; i < 200; i++) {
                        out = Math.imul(a, b);
                    }
                    return out;
                }
                const imul1 = testImul(0xffffffff, 5);
                const imul2 = testImul(0xfffffffe, 5);
                const imul3 = testImul(2.9, 3.9);

                [
                    trig0, trig1, mmSum, minVal, maxVal,
                    minNegZero, maxPosZero, minNaN, maxNaN,
                    imul1, imul2, imul3,
                ];
            "#,
        )?;
        let Some(arr) = res.as_handle() else {
            return Err(EcmaError::TypeError("expected array result".into()));
        };
        let get_idx = |i: usize| -> JsValue {
            realm
                .vm()
                .heap
                .array(arr)
                .and_then(|v| v.at(i))
                .unwrap_or_else(JsValue::undefined)
        };
        assert_eq!(get_idx(0).as_bool(), Some(true));
        let expected_trig1 = 1.0_f64.sin() + 1.0_f64.cos();
        let actual_trig1 = get_idx(1).as_number().unwrap_or(f64::NAN);
        assert!((actual_trig1 - expected_trig1).abs() < 1e-12);
        assert_eq!(get_idx(2).as_number(), Some(-2.0));
        assert_eq!(get_idx(3).as_number(), Some(-5.0));
        assert_eq!(get_idx(4).as_number(), Some(3.0));
        assert_eq!(get_idx(5).as_bool(), Some(true));
        assert_eq!(get_idx(6).as_bool(), Some(true));
        assert_eq!(get_idx(7).as_bool(), Some(true));
        assert_eq!(get_idx(8).as_bool(), Some(true));
        assert_eq!(get_idx(9).as_number(), Some(-5.0));
        assert_eq!(get_idx(10).as_number(), Some(-10.0));
        assert_eq!(get_idx(11).as_number(), Some(6.0));
        Ok(())
    }

    #[test]
    fn jit_inline_pure_callee_and_getter_with_invalidation() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let src = r#"
            function leaf(x, y) { return (x + y) * 2; }
            function check(v) { return typeof v === "number" ? v : (typeof v).length; }
            function hot(n, fn, obj) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s += fn(i, 3);
                    s += check(i);
                    s += obj.val;
                }
                return s;
            }
            const proto = {};
            Object.defineProperty(proto, "val", {
                configurable: true,
                get() { return this.base + this.off; }
            });
            const obj = Object.create(proto);
            obj.base = 10;
            obj.off = 5;

            const r1 = hot(200, leaf, obj);
            const swapped = function(x, y) { return x - y; };
            const r2 = hot(10, swapped, obj);
            Object.defineProperty(proto, "val", {
                configurable: true,
                get() { return 100; }
            });
            const r3 = hot(10, leaf, obj);
            const altProto = { val: 7 };
            Object.setPrototypeOf(obj, altProto);
            const r4 = hot(10, leaf, obj);
            [r1, r2, r3, r4]
        "#;
        let result = realm.eval(src)?;
        let handle = result
            .as_handle()
            .ok_or_else(|| EcmaError::TypeError("expected array result".into()))?;
        let get_idx = |i: usize| -> JsValue {
            realm
                .vm()
                .heap
                .array(handle)
                .and_then(|a| a.at(i))
                .unwrap_or_else(JsValue::undefined)
        };
        // r1: sum_{i=0..200} ((i+3)*2 + i + 15) = 3 * 19900 + 200 * 21 = 63900
        assert_eq!(get_idx(0).as_number(), Some(63900.0));
        // r2: sum_{i=0..10} ((i-3) + i + 15) = 2 * 45 + 10 * 12 = 210
        assert_eq!(get_idx(1).as_number(), Some(210.0));
        // r3: sum_{i=0..10} ((i+3)*2 + i + 100) = 3 * 45 + 10 * 106 = 1195
        assert_eq!(get_idx(2).as_number(), Some(1195.0));
        // r4: sum_{i=0..10} ((i+3)*2 + i + 7) = 3 * 45 + 10 * 13 = 265
        assert_eq!(get_idx(3).as_number(), Some(265.0));
        Ok(())
    }

    #[test]
    fn jit_typed_loop_wrapping_add_and_f64_unboxing() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let src = r#"
            // (a) Wrapping (sum + i) | 0 crossing i32::MAX (B01 pattern).
            function wrapAdd(n) {
                let sum = 2147483000;
                for (let i = 0; i < n; i++) {
                    sum = (sum + i) | 0;
                }
                return sum;
            }
            // (b) Multi-use sum must NOT fuse (s | 0) + s: exact f64 preserved.
            function multiUseSum(a, b, n) {
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    let s = a + b;
                    acc = (s | 0) + s;
                }
                return acc;
            }
            // (c) Float64 loop-phi unboxing (B02 pattern).
            function floatLoop(n) {
                let x = 1.5;
                for (let i = 0; i < n; i++) {
                    x = x * 1.000001 + 0.5 - (x * 0.0000005);
                    if ((i & 15) === 0) x = (x | 0) + 0.25;
                }
                return x;
            }
            // (d) -0.0 preservation inside typed float loop & pre-header guard deopt on string.
            function negZeroLoop(init, n) {
                let x = init;
                for (let i = 0; i < n; i++) {
                    x = x + (-0.0);
                }
                return x;
            }
            let rWrap = wrapAdd(500);
            let rMulti = multiUseSum(2147483647, 10, 200);
            let rFloat = floatLoop(2000);
            let rNegZero = negZeroLoop(-0.0, 200);
            let rStr = negZeroLoop("ok", 3);
            [rWrap, rMulti, rFloat, Object.is(rNegZero, -0.0), rStr];
        "#;
        let result = realm.eval(src)?;
        let handle = result
            .as_handle()
            .ok_or_else(|| EcmaError::TypeError("expected array result".into()))?;
        let expected_wrap = {
            let mut sum: i32 = 2_147_483_000;
            for i in 0..500_i32 {
                sum = sum.wrapping_add(i);
            }
            f64::from(sum)
        };
        let expected_float = {
            let mut x = 1.5_f64;
            for i in 0..2000_i32 {
                x = x * 1.000001 + 0.5 - (x * 0.0000005);
                if (i & 15) == 0 {
                    x = (x as i32) as f64 + 0.25;
                }
            }
            x
        };
        let get_idx = |i: usize| -> JsValue {
            realm
                .vm()
                .heap
                .array(handle)
                .and_then(|a| a.at(i))
                .unwrap_or_else(JsValue::undefined)
        };
        assert_eq!(get_idx(0).as_number(), Some(expected_wrap));
        // (2147483647 + 10) | 0 = -2147483639; + 2147483657.0 = 18.0
        assert_eq!(get_idx(1).as_number(), Some(18.0));
        assert_eq!(get_idx(2).as_number(), Some(expected_float));
        assert_eq!(get_idx(3).as_bool(), Some(true));
        assert_eq!(realm.vm().heap.as_str(get_idx(4)).as_deref(), Some("ok000"));
        assert!(
            realm.stats().native_jit_compilations > 0,
            "expected JIT compilation for typed loops"
        );
        Ok(())
    }

    #[test]
    fn jit_typed_loop_move_keeps_f64_and_i32_unboxed() -> EcmaResult<()> {
        let mut interp_realm = crate::Realm::with_config(VmConfig {
            hot_threshold: u32::MAX,
            ..VmConfig::default()
        })?;
        let mut jit_realm = crate::Realm::with_config(sync_jit_cfg())?;
        if jit_realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let src = r#"
            function b02Move(n) {
                let x = 1.5;
                let prev = 0.0;
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    prev = x;
                    x = x * 1.000001 + 0.5 - (x * 0.0000005);
                    acc = (acc + (x | 0)) | 0;
                    let a = acc;
                    acc = a;
                }
                return acc + prev;
            }
            b02Move(500);
        "#;
        let expected = interp_realm.eval(src)?;
        let actual = jit_realm.eval(src)?;
        assert_eq!(actual.as_number(), expected.as_number());
        let vm = jit_realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts for typed-loop Move f64/i32 propagation"
        );
        assert!(
            jit_realm.stats().native_jit_compilations > 0,
            "expected JIT compilation for b02Move"
        );
        Ok(())
    }

    #[test]
    fn jit_escape_analysis_eliminates_local_object_and_array() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            fuel: 100_000_000,
            ..sync_jit_cfg()
        })?;

        // 1. Non-escaping local object + array inside hot loop: zero GC runs under 2 MiB heap.
        let sum_val = realm.eval(
            r#"
                function b07(n) {
                    let acc = 0;
                    for (let i = 0; i < n; i++) {
                        let o = { a: i, b: i + 1 };
                        let arr = [o.a, o.b];
                        acc = (acc + arr[0] + arr[1]) | 0;
                    }
                    return acc;
                }
                b07(100000);
            "#,
        )?;
        let expected_sum = {
            let mut acc: i32 = 0;
            for i in 0..100_000_i32 {
                acc = acc.wrapping_add(i).wrapping_add(i.wrapping_add(1));
            }
            f64::from(acc)
        };
        assert_eq!(sum_val.as_number(), Some(expected_sum));
        assert_eq!(
            realm.stats().gc_runs,
            0,
            "expected zero GC collections when local object & array are scalar-replaced"
        );

        // 2. Escaping object (`return o`) is NOT eliminated.
        let esc_val = realm.eval(
            r#"
                function makeObj(x) {
                    let o = { a: x, b: x + 1 };
                    return o;
                }
                let last = null;
                for (let i = 0; i < 1500; i++) {
                    last = makeObj(i);
                }
                last.a + last.b;
            "#,
        )?;
        assert_eq!(esc_val.as_number(), Some(2999.0));

        // 3. Defining a setter on Object.prototype invalidates the proto_epoch guard and fires.
        let setter_val = realm.eval(
            r#"
                let setterCalls = 0;
                function writeLocal(n) {
                    let acc = 0;
                    for (let i = 0; i < n; i++) {
                        let o = { a: i };
                        acc = (acc + o.a) | 0;
                    }
                    return acc;
                }
                function assignLocal(n) {
                    let acc = 0;
                    for (let i = 0; i < n; i++) {
                        let o = {};
                        o.a = i;
                        acc = (acc + o.a) | 0;
                    }
                    return acc;
                }
                writeLocal(2000);
                assignLocal(2000);
                Object.defineProperty(Object.prototype, "a", {
                    configurable: true,
                    set(v) { setterCalls++; },
                    get() { return 1; }
                });
                // A literal defines own properties; only assignment reaches the setter.
                const after = writeLocal(10);
                const literalCalls = setterCalls;
                const assigned = assignLocal(10);
                delete Object.prototype.a;
                [literalCalls, after, setterCalls, assigned].join();
            "#,
        )?;
        assert_eq!(realm.format_value(setter_val), "0,45,10,10");
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_write_barrier_keeps_young_object_alive_across_minor_gc() -> crate::EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let val = realm.eval(
            r#"
                const holder = { ref: null };
                const arr = [null];
                function store(h, a, v) {
                    h.ref = v;
                    a[0] = v;
                }
                // Warm up so `store` compiles with JIT and promotes `holder`/`arr`.
                for (let i = 0; i < 600; i++) {
                    store(holder, arr, { x: i });
                }
                // Allocate fresh young objects stored via JIT write-barrier paths,
                // then churn young allocations to trigger Minor GC cycles.
                const propTarget = { tag: 111 };
                const elemTarget = { tag: 222 };
                function storeProp(h, v) { h.ref = v; }
                function storeElem(a, v) { a[0] = v; }
                for (let i = 0; i < 300; i++) {
                    storeProp(holder, i === 299 ? propTarget : { tag: i });
                    storeElem(arr, i === 299 ? elemTarget : { tag: i });
                }
                // Churn young allocations without touching holder/arr.
                let sink = 0;
                for (let i = 0; i < 4000; i++) {
                    const tmp = { a: i, b: i + 1, c: i + 2 };
                    sink = (sink + tmp.a) | 0;
                }
                holder.ref.tag * 1000 + arr[0].tag + (sink === 0 ? 1 : 0);
            "#,
        )?;
        assert_eq!(val.as_number(), Some(111_222.0));
        Ok(())
    }

    #[test]
    fn jit_wrapping_fusion_overflow_and_mul_no_deopt() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..sync_jit_cfg()
        })?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let b14_val = realm.eval(
            r#"
                function run() {
                    var acc = 0;
                    for (var i = 0; i < 100000; i++) {
                        var pt = { x: i, y: (i * 3) | 0, z: (i ^ 7) | 0 };
                        var pair = [pt.x, pt.y];
                        acc = (acc + pair[0] + pair[1] + pt.z) | 0;
                    }
                    return acc;
                }
                run();
            "#,
        )?;
        assert_eq!(b14_val.as_number(), Some(-770_053_776.0));
        assert_eq!(realm.stats().gc_runs, 0);
        let vm = realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts for B14 wrapping fusion under 2 MiB heap"
        );

        realm.eval(
            r#"
                function testMul(a, b) {
                    let s = 0;
                    for (let i = 0; i < 2000; i++) {
                        s = (a * b) | 0;
                    }
                    return s;
                }
            "#,
        )?;
        let r1 = realm.eval("testMul(1000000003, 1000000007)")?;
        let r2 = realm.eval("testMul(1000000000, 1000000000)")?;
        assert_eq!(r1.as_number(), Some(-76_553_216.0));
        assert_eq!(r2.as_number(), Some(-1_486_618_624.0));
        let vm = realm.vm();
        let any_mul_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(
            !any_mul_deopt,
            "expected zero deopts for overflowing WrappingOp::Mul"
        );
        Ok(())
    }

    #[test]
    fn jit_direct_call_excludes_make_closure_capturing_local() -> EcmaResult<()> {
        let mut vm = Vm::new(sync_jit_cfg());
        if vm.jit_compiler.is_none() {
            return Ok(());
        }
        let val = run_script(
            &mut vm,
            r#"
            function getElementById(id) {
                var key = "" + id;
                var getter = function() { return key; };
                return getter();
            }
            function caller(n) {
                var last = "";
                for (var i = 0; i < n; i++) {
                    var res = getElementById(i);
                    if (res !== "" + i) {
                        return "BAD:" + i + ":" + res;
                    }
                    last = res;
                }
                return last;
            }
            caller(300);
            "#,
        )?;
        assert_eq!(vm.heap.as_str(val).as_deref(), Some("299"));
        let callee_proto_id = vm
            .protos
            .iter()
            .position(|p| {
                p.code
                    .iter()
                    .any(|op| matches!(op, crate::bytecode::OpCode::MakeClosure { .. }))
            })
            .ok_or_else(|| EcmaError::TypeError("missing MakeClosure proto".into()))?;
        let target = vm
            .jit_direct_targets
            .get(callee_proto_id)
            .ok_or_else(|| EcmaError::TypeError("missing jit_direct_targets slot".into()))?;
        assert!(
            !target.fn_ptr.is_null(),
            "callee with MakeClosure runs on a real frame and stays a direct target"
        );
        Ok(())
    }

    #[test]
    fn jit_fused_cmp_branch_handles_smi_f64_and_nan() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        realm.eval(
            r#"
            function sumSmi(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = s + i;
                }
                return s;
            }
            function sumFloatAndNan(n, x) {
                let s = 0.0;
                let taken = 0;
                for (let i = 0; i < n; i++) {
                    let v = x + i * 0.5;
                    if (v < 10.0) {
                        taken = taken + 1;
                    }
                    if (!(v >= 10.0)) {
                        s = s + 1.0;
                    }
                }
                return taken * 100000 + s;
            }
            function jumpIfTrueCheck(n) {
                let c = 0;
                let i = 0;
                while (i < n) {
                    if (!(i < 5)) {
                        c = c + 1;
                    }
                    i = i + 1;
                }
                return c;
            }
            "#,
        )?;
        let smi_res = realm.eval("sumSmi(10000)")?;
        assert_eq!(smi_res.as_number(), Some(49_995_000.0));

        let float_res = realm.eval("sumFloatAndNan(200, 0.0)")?;
        assert_eq!(float_res.as_number(), Some(20.0 * 100_000.0 + 20.0));

        let nan_res = realm.eval("sumFloatAndNan(200, NaN)")?;
        // NaN < 10.0 is false (taken == 0); !(NaN >= 10.0) is !(false) == true (s == 200).
        assert_eq!(nan_res.as_number(), Some(200.0));

        let jit_true_res = realm.eval("jumpIfTrueCheck(200)")?;
        assert_eq!(jit_true_res.as_number(), Some(195.0));

        let vm = realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts for fused numeric cmp+branch loops"
        );
        Ok(())
    }

    #[test]
    fn jit_typed_array_inline_get_set_and_dirty_guard() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        realm.eval(
            r#"
            const buf = new ArrayBuffer(32);
            const f32 = new Float32Array(buf, 8, 4);
            const f64 = new Float64Array(4);
            const i32 = new Int32Array(4);
            const u32 = new Uint32Array(4);
            const u8 = new Uint8Array(4);
            const u8c = new Uint8ClampedArray(4);
            const i16 = new Int16Array(4);
            const u16 = new Uint16Array(4);

            function readF32(arr, n) {
                let s = 0.0;
                for (let iter = 0; iter < n; iter++) {
                    for (let i = 0; i < arr.length; i++) {
                        s = s + arr[i];
                    }
                }
                return s;
            }
            function writeF32(arr, n) {
                for (let iter = 0; iter < n; iter++) {
                    for (let i = 0; i < arr.length; i++) {
                        arr[i] = i + 0.5;
                    }
                }
                return arr[2];
            }
            function exerciseAll(n) {
                for (let iter = 0; iter < n; iter++) {
                    for (let i = 0; i < 4; i++) {
                        f64[i] = i * 1.25;
                        i32[i] = i - 2;
                        u32[i] = i === 0 ? 3000000000 : i;
                        u8[i] = i * 50;
                        i16[i] = i * -1000;
                        u16[i] = 60000 + i;
                    }
                    u8c[0] = -10;
                    u8c[1] = 123;
                    u8c[2] = 300;
                    u8c[3] = 255;
                }
                return (
                    f64[3] === 3.75 &&
                    i32[0] === -2 &&
                    u32[0] === 3000000000 &&
                    u8[3] === 150 &&
                    u8c[0] === 0 &&
                    u8c[1] === 123 &&
                    u8c[2] === 255 &&
                    u8c[3] === 255 &&
                    i16[2] === -2000 &&
                    u16[3] === 60003
                );
            }
            "#,
        )?;

        let buf_handle = realm
            .eval("buf")?
            .as_handle()
            .ok_or_else(|| EcmaError::TypeError("expected buffer handle".into()))?;
        assert!(!realm.vm().heap.is_buffer_dirty(buf_handle));

        // Hot JIT reads must leave the ArrayBuffer clean.
        let read_res = realm.eval("readF32(f32, 200)")?;
        assert_eq!(read_res.as_number(), Some(0.0));
        assert!(!realm.vm().heap.is_buffer_dirty(buf_handle));

        // First JIT write goes slow to mark dirty; subsequent writes stay inline.
        let write_res = realm.eval("writeF32(f32, 200)")?;
        assert_eq!(write_res.as_number(), Some(2.5));
        assert!(realm.vm().heap.is_buffer_dirty(buf_handle));

        // Clearing dirty resets proto_index = 0 so the next JIT write marks dirty again.
        realm.vm_mut().heap.clear_buffer_dirty(buf_handle);
        assert!(!realm.vm().heap.is_buffer_dirty(buf_handle));
        let write_res2 = realm.eval("writeF32(f32, 50)")?;
        assert_eq!(write_res2.as_number(), Some(2.5));
        assert!(realm.vm().heap.is_buffer_dirty(buf_handle));

        let read_after = realm.eval("readF32(f32, 100)")?;
        // sum(0.5, 1.5, 2.5, 3.5) = 8.0 * 100 = 800.0
        assert_eq!(read_after.as_number(), Some(800.0));

        let all_ok = realm.eval("exerciseAll(200)")?;
        assert_eq!(all_ok.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_object_assign_fast_path_and_regexp_no_proto_epoch_thrash() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        realm.eval(
            r#"
            const re = /ab(c)/;
            const input = "zzabc";
            function execLoop(n) {
                let count = 0;
                for (let i = 0; i < n; i++) {
                    const m = re.exec(input);
                    if (m && m[1] === "c") {
                        count++;
                    }
                }
                return count;
            }
            function assignLoop(src, n) {
                let out = null;
                for (let i = 0; i < n; i++) {
                    out = Object.assign({}, src);
                }
                return out;
            }
            "#,
        )?;

        let warm = realm.eval("execLoop(10)")?;
        assert_eq!(warm.as_number(), Some(10.0));
        let epoch_before = realm.vm().cur_realm.for_in_proto_ver;

        let res = realm.eval("execLoop(500)")?;
        assert_eq!(res.as_number(), Some(500.0));
        assert_eq!(realm.vm().cur_realm.for_in_proto_ver, epoch_before);

        let assign_ok = realm.eval(
            r#"
            const src = { a: 1, b: 2, c: 3 };
            const out = assignLoop(src, 500);
            out.a === 1 && out.b === 2 && out.c === 3 && Object.keys(out).length === 3
            "#,
        )?;
        assert_eq!(assign_ok.as_bool(), Some(true));

        let fallback_ok = realm.eval(
            r#"
            let observed = -1;
            Object.defineProperty(Object.prototype, "a", {
                set(v) { observed = v; },
                configurable: true,
            });
            // `out` exists in the realm already: a second `const out` is a SyntaxError.
            const assigned = assignLoop({ a: 7, b: 2, c: 3 }, 10);
            delete Object.prototype.a;
            observed === 7 && assigned.b === 2 && assigned.c === 3
            "#,
        )?;
        assert_eq!(fallback_ok.as_bool(), Some(true));

        realm.eval(
            r#"
            const p = {};
            const c = Object.create(p);
            function readX(obj, n) {
                let last;
                for (let i = 0; i < n; i++) {
                    last = obj.x;
                }
                return last;
            }
            function assignProtoLoop(target, src, n) {
                for (let i = 0; i < n; i++) {
                    Object.assign(target, src);
                }
            }
            "#,
        )?;
        let before_x = realm.eval("readX(c, 500)")?;
        assert!(before_x.is_undefined());
        let proto_epoch_before = realm.vm().cur_realm.for_in_proto_ver;

        realm.eval("assignProtoLoop(p, { x: 99 }, 500)")?;
        let after_x = realm.eval("readX(c, 500)")?;
        assert_eq!(after_x.as_number(), Some(99.0));
        assert!(realm.vm().cur_realm.for_in_proto_ver > proto_epoch_before);
        Ok(())
    }

    #[test]
    fn jit_set_prop_transition_ic_fast_path_and_guards() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        realm.eval(
            r#"
            function makePairs(n) {
                const out = [];
                for (let i = 0; i < n; i++) {
                    out.push({ a: i, b: i + 1 });
                }
                return out;
            }
            "#,
        )?;
        let ok = realm.eval(
            r#"
            const arr = makePairs(500);
            arr.length === 500 && arr[0].a === 0 && arr[0].b === 1 && arr[499].a === 499 && arr[499].b === 500
            "#,
        )?;
        assert_eq!(ok.as_bool(), Some(true));
        assert!(realm.vm().stats.ic_hits > 0);

        let guard_ok = realm.eval(
            r#"
            let observed = -1;
            Object.defineProperty(Object.prototype, "a", {
                set(v) { observed = v; },
                configurable: true,
            });
            // A literal defines `a` without calling the setter; assignment calls it.
            const p = { a: 7, b: 8 };
            const literalSkipped = observed === -1 && p.a === 7;
            const q = {};
            q.a = 5;
            delete Object.prototype.a;
            const frozen = {};
            Object.preventExtensions(frozen);
            frozen.a = 99;
            literalSkipped && observed === 5 && p.b === 8 && frozen.a === undefined
            "#,
        )?;
        assert_eq!(guard_ok.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_direct_call_closure_with_upvalue_and_deopt() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let sum = realm.eval(
            r#"
            function make(x) {
                return function(y) {
                    return (x + y) | 0;
                };
            }
            let acc = 0;
            for (let i = 0; i < 600; i++) {
                const fn = make(i & 15);
                acc += fn(2);
            }
            acc
            "#,
        )?;
        let expected: i32 = (0..600).map(|i| (i & 15) + 2).sum();
        assert_eq!(sum.as_number(), Some(f64::from(expected)));
        assert!(
            realm
                .vm()
                .jit_direct_targets
                .iter()
                .any(|t| !t.fn_ptr.is_null()),
            "expected at least one closure proto to be registered in jit_direct_targets"
        );

        let deopt = realm.eval(
            r#"
            const add5 = make(5);
            for (let i = 0; i < 200; i++) {
                add5(1);
            }
            add5("x")
            "#,
        )?;
        assert_eq!(deopt.as_number(), Some(0.0));
        Ok(())
    }

    #[test]
    fn jit_hoisted_typed_array_f32_i32_loop_and_oob_fallback() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let ok = realm.eval(
            r#"
            function saxpy(a, outF, outI, n) {
                let sum = 0;
                for (let i = 0; i < n; i++) {
                    const v = a[i];
                    outF[i] = v * 2;
                    outI[i] = i + 1;
                    sum = sum + v;
                }
                return sum;
            }
            const a = new Float32Array(64);
            const outF = new Float32Array(64);
            const outI = new Int32Array(64);
            for (let i = 0; i < 64; i++) a[i] = i + 0.5;
            let last = 0;
            for (let iter = 0; iter < 500; iter++) {
                last = saxpy(a, outF, outI, 64);
            }
            last === 2048 && outF[0] === 1 && outF[63] === 127 && outI[0] === 1 && outI[63] === 64
            "#,
        )?;
        assert_eq!(ok.as_bool(), Some(true));
        let vm = realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts in hot TA loop");

        let fallback = realm.eval(
            r#"
            const oob = saxpy(a, outF, outI, 66);
            const nonTa = saxpy([1, 2, 3], [0, 0, 0], [0, 0, 0], 3);
            Number.isNaN(oob) && nonTa === 6
            "#,
        )?;
        assert_eq!(fallback.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_typed_loop_math_intrinsics_with_hoisted_float32_array() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let ok = realm.eval(
            r#"
            function mathLoop(a, b, out, n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    const x = a[i];
                    const y = b[i];
                    const lo = Math.min(x, y);
                    const hi = Math.max(x, y);
                    const v = Math.sqrt(Math.abs(hi - lo));
                    out[i] = v;
                    s += v;
                }
                return s;
            }
            const a = new Float32Array(64);
            const b = new Float32Array(64);
            const out = new Float32Array(64);
            for (let i = 0; i < 64; i++) {
                a[i] = i - 16;
                b[i] = i - 12;
            }
            let last = 0;
            for (let iter = 0; iter < 500; iter++) {
                last = mathLoop(a, b, out, 64);
            }
            last === 128 && out[0] === 2 && out[63] === 2
            "#,
        )?;
        assert_eq!(ok.as_bool(), Some(true));

        let edge_ok = realm.eval(
            r#"
            function minMaxNegZeroNan(a, b, out, n) {
                for (let i = 0; i < n; i++) {
                    out[i] = Math.min(a[i], b[i]) + Math.max(a[i], b[i]);
                }
            }
            const ea = new Float32Array([-0.0, NaN, 1.0, 2.0]);
            const eb = new Float32Array([+0.0, 3.0, NaN, 2.0]);
            const eo = new Float32Array(4);
            for (let iter = 0; iter < 500; iter++) {
                minMaxNegZeroNan(ea, eb, eo, 4);
            }
            Object.is(eo[0], 0) && Number.isNaN(eo[1]) && Number.isNaN(eo[2]) && eo[3] === 4
            "#,
        )?;
        assert_eq!(edge_ok.as_bool(), Some(true));

        let patch_ok = realm.eval(
            r#"
            const origAbs = Math.abs;
            let hit = 0;
            Math.abs = function(x) { hit++; return origAbs(x) + 1; };
            const res = mathLoop(a, b, out, 4);
            Math.abs = origAbs;
            hit === 4 && res === 4 * Math.sqrt(5)
            "#,
        )?;
        assert_eq!(patch_ok.as_bool(), Some(true));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_string_slice_length_fusion_and_inlined_smi_getter() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let ok = realm.eval(
            r#"
            function sliceLen(s, a, b) {
                return s.slice(a, b).length;
            }
            const ascii = "abcdefghij";
            const emoji = "a😀b😀c";
            let sum = 0;
            for (let i = 0; i < 600; i++) {
                sum += sliceLen(ascii, 2, 7);
                sum += sliceLen(ascii, -4, -1);
                sum += sliceLen(ascii, 7, 2);
                sum += sliceLen(ascii, -100, 100);
                sum += sliceLen(emoji, 1, 6);
            }
            const expected = 600 * (5 + 3 + 0 + 10 + 5);
            const origSlice = String.prototype.slice;
            String.prototype.slice = function(a, b) {
                return { length: 42 };
            };
            const patched = sliceLen(ascii, 0, 1);
            String.prototype.slice = origSlice;

            function Base(b, o) {
                this.base = b;
                this.off = o;
            }
            Object.defineProperty(Base.prototype, "val", {
                get() {
                    return (this.base + this.off) | 0;
                },
            });
            const obj = new Base(100, 23);
            let gsum = 0;
            for (let i = 0; i < 600; i++) {
                gsum += obj.val;
            }
            const ovf = new Base(0x7fffffff, 1);
            const ovfVal = ovf.val;
            (sum === expected ? 1 : 0)
                | (patched === 42 ? 2 : 0)
                | (gsum === 600 * 123 ? 4 : 0)
                | (ovfVal === -2147483648 ? 8 : 0)
            "#,
        )?;
        assert_eq!(ok.as_int(), Some(15));
        Ok(())
    }

    #[test]
    fn jit_regexp_test_exec_and_string_replace_intrinsics_and_fallbacks() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let ok = realm.eval(
            r#"
            function run(re, s, repRe) {
                let hits = 0;
                let last = "";
                for (let i = 0; i < 600; i++) {
                    if (re.test(s)) hits++;
                    const m = re.exec(s);
                    if (m && m[1] === "foo") hits++;
                    const r1 = s.replace("foo", "bar");
                    if (r1 === "bar:123") hits++;
                    last = s.replace(repRe, "$2:$1");
                }
                return last === "123:foo" ? hits : -1;
            }
            const re = /^([a-z]+):(\d+)$/;
            const hits = run(re, "foo:123", re);

            // Fallback: custom Symbol.replace on RegExp.prototype.
            RegExp.prototype[Symbol.replace] = function(str, repl) {
                return "custom:" + repl;
            };
            function doReplace(s, search, repl) {
                let out = "";
                for (let i = 0; i < 600; i++) {
                    out = s.replace(search, repl);
                }
                return out;
            }
            const customOut = doReplace("foo", /foo/, "ok");
            delete RegExp.prototype[Symbol.replace];

            // Fallback: callable replacer function.
            const fnOut = doReplace("foo:123", /^([a-z]+):(\d+)$/, function(_, a, b) {
                return b + "-" + a;
            });

            (hits === 1800 ? 1 : 0)
                | (customOut === "custom:ok" ? 2 : 0)
                | (fnOut === "123-foo" ? 4 : 0)
            "#,
        )?;
        assert_eq!(ok.as_int(), Some(7));
        let vm = realm.vm();
        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts in hot regexp loop");
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_compiles_large_function_over_64_regs_and_512_ops() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let mut src = String::from("function largeFn(n) {\n");
        let mut expected_obj_sum: i64 = 0;
        for i in 0..80_i64 {
            src.push_str(&format!("  var v{i} = {{ x: {i} }};\n"));
            expected_obj_sum += i;
        }
        src.push_str(
            "  var acc = 0;\n\
             for (var i = 0; i < n; i++) {\n\
               var tmp = { a: i, b: i + 1 };\n\
               acc = acc + tmp.a + v70.x + v75.x + v79.x;\n\
             }\n\
             return acc",
        );
        for i in 0..80_i64 {
            src.push_str(&format!(" + v{i}.x"));
        }
        src.push_str(";\n}\nlargeFn(1500);\n");

        let res = realm.eval(&src)?;
        let n: i64 = 1500;
        let expected = n * (n - 1) / 2 + n * (70 + 75 + 79) + expected_obj_sum;
        assert_eq!(res.as_number(), Some(expected as f64));

        let vm = realm.vm();
        let has_large_proto = vm
            .protos
            .iter()
            .any(|p| p.reg_count > 64 && p.code.len() > 512 && p.code.len() <= 2048);
        assert!(
            has_large_proto,
            "expected proto with reg_count > 64 and code_len > 512"
        );

        let compiled = vm.jit_table.iter().any(Option::is_some) || !vm.osr_unboxed_cache.is_empty();
        assert!(
            compiled,
            "expected large function to be compiled by JIT or OSR"
        );

        let any_deopt = vm
            .osr_unboxed_cache
            .values()
            .chain(vm.osr_boxed_cache.values())
            .any(|e| e.deopt_count > 0)
            || vm
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts in large function");
        Ok(())
    }

    #[test]
    fn jit_array_sort_fast_comparator_and_error_fallback() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let ok = realm.eval(
            "let arr = []; \
             for (let i = 0; i < 200; i++) { arr.push({ id: i, z: (i * 37) % 100 }); } \
             arr.sort((a, b) => b.z - a.z || a.id - b.id); \
             let valid = arr.length === 200; \
             for (let i = 1; i < arr.length; i++) { \
               if (arr[i - 1].z < arr[i].z) valid = false; \
               if (arr[i - 1].z === arr[i].z && arr[i - 1].id > arr[i].id) valid = false; \
             } \
             valid;",
        )?;
        assert_eq!(ok.as_bool(), Some(true));
        let any_deopt = realm
            .vm()
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts in fast comparator sort");

        let thrown = realm.eval(
            "let caught = ''; \
             let a = []; for (let i = 0; i < 40; i++) a.push(40 - i); \
             try { a.sort((x, y) => { if (x === 10 || y === 10) throw new Error('boom'); return x - y; }); } \
             catch (e) { caught = e.message; } \
             caught;",
        )?;
        assert_eq!(realm.vm().format_value(thrown), "boom");

        let gc_ok = realm.eval(
            "let b = []; for (let i = 0; i < 120; i++) b.push({ id: i, z: (120 - i) }); \
             b.sort((x, y) => { let tmp = { v: x.z + y.z }; return (x.z + tmp.v * 0) - y.z; }); \
             let good = b.length === 120; \
             for (let i = 1; i < b.length; i++) { if (b[i - 1].z > b[i].z) good = false; } \
             good;",
        )?;
        assert_eq!(gc_ok.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_host_method_direct_ic_fast_path_and_polymorphic_fallback() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let acc = std::rc::Rc::new(std::cell::Cell::new(0.0_f64));
        let acc_clone = std::rc::Rc::clone(&acc);
        let obj = realm.vm_mut().heap.alloc_object(None)?;
        let method = realm
            .vm_mut()
            .alloc_host_method(Box::new(move |_vm, _this, args| {
                let x = args
                    .first()
                    .copied()
                    .and_then(JsValue::as_number)
                    .unwrap_or(0.0);
                let y = args
                    .get(1)
                    .copied()
                    .and_then(JsValue::as_number)
                    .unwrap_or(0.0);
                acc_clone.set(acc_clone.get() + x + y);
                Ok(JsValue::undefined())
            }))?;
        realm
            .vm_mut()
            .set_property(JsValue::from_handle(obj), "moveTo", method)?;
        realm.vm_mut().set_global("ctx", JsValue::from_handle(obj));

        realm.eval(
            "function draw(n) { for (let i = 0; i < n; i++) { ctx.moveTo(i, i * 2); } } \
             draw(1000);",
        )?;
        let expected: f64 = (0..1000).map(|i| (i + i * 2) as f64).sum();
        assert_eq!(acc.get(), expected);

        let has_host_method_ic = realm.vm().protos.iter().any(|p| {
            p.call_ics
                .iter()
                .any(|ic| matches!(ic.target, crate::ic::CallTarget::HostMethod { .. }))
        });
        assert!(
            has_host_method_ic,
            "expected CallTarget::HostMethod to be recorded"
        );

        let any_deopt = realm
            .vm()
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts on monomorphic HostMethod loop"
        );

        // Swap `ctx.moveTo` to a JS function and verify polymorphic fallback.
        let poly_sum = realm.eval(
            "let jsSum = 0; \
             ctx.moveTo = function(x, y) { jsSum += x + y; }; \
             draw(10); \
             jsSum;",
        )?;
        assert_eq!(
            poly_sum.as_number(),
            Some((0..10).map(|i| (i + i * 2) as f64).sum())
        );
        assert_eq!(acc.get(), expected);
        Ok(())
    }

    #[test]
    fn jit_straight_line_local_f64_mat4_and_oob_bailout() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let res = realm.eval(
            "function step(a, b, out) { \
               const a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3]; \
               const b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3]; \
               const t0 = a0 * b0 + a1 * b2; \
               const t1 = a0 * b1 + a1 * b3; \
               const t2 = a2 * b0 - a3 * b2; \
               const t3 = (a2 * b1 + a3 * b3) / 2.0; \
               out[0] = t0; out[1] = t1; out[2] = t2; out[3] = t3; \
             } \
             const a = new Float32Array([1.5, 2.5, 3.5, 4.5]); \
             const b = new Float32Array([2.0, 4.0, 6.0, 8.0]); \
             const out = new Float32Array(4); \
             for (let i = 0; i < 400; i++) step(a, b, out); \
             out[0] + out[1] + out[2] + out[3];",
        )?;
        let expected = (1.5 * 2.0 + 2.5 * 6.0)
            + (1.5 * 4.0 + 2.5 * 8.0)
            + (3.5 * 2.0 - 4.5 * 6.0)
            + ((3.5 * 4.0 + 4.5 * 8.0) / 2.0);
        assert_eq!(res.as_number(), Some(expected));
        assert!(
            realm
                .vm()
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.compiled.is_some()),
            "expected straight-line Float32Array function to compile into jit_table"
        );
        let any_deopt = realm
            .vm()
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts on straight-line F32 math");

        let oob = realm.eval(
            "function readOob(arr, idx) { \
               const x = arr[idx]; \
               return x + 1.0; \
             } \
             const f = new Float32Array([1.0, 2.0, 3.0]); \
             for (let i = 0; i < 400; i++) readOob(f, 1); \
             readOob(f, 10);",
        )?;
        assert!(oob.as_number().is_some_and(f64::is_nan));
        Ok(())
    }

    #[test]
    fn jit_inline_ascii_char_code_at_and_fused_char_at_char_code_at() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let res = realm.eval(
            "function sumCodes(s) { \
               let acc = 0; \
               for (let i = 0; i < s.length; i++) acc += s.charCodeAt(i); \
               return acc; \
             } \
             function sumFused(s) { \
               let acc = 0; \
               for (let i = 0; i < s.length; i++) acc += s.charAt(i).charCodeAt(0); \
               return acc; \
             } \
             const ascii = 'Hello, JIT!'; \
             let a = 0, b = 0; \
             for (let k = 0; k < 400; k++) { a = sumCodes(ascii); b = sumFused(ascii); } \
             a === b ? a : -1;",
        )?;
        let expected: i32 = "Hello, JIT!".bytes().map(i32::from).sum();
        assert_eq!(res.as_int(), Some(expected));
        assert!(
            realm
                .vm()
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.compiled.is_some()),
            "expected charCodeAt / charAt().charCodeAt(0) functions to compile"
        );
        let any_deopt = realm
            .vm()
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts on ASCII fast path");

        // OOB must return NaN.
        let oob = realm.eval(
            "function ccOob(s, i) { return s.charCodeAt(i); } \
             function fusedOob(s, i) { return s.charAt(i).charCodeAt(0); } \
             const s = 'abc'; \
             for (let k = 0; k < 400; k++) { ccOob(s, 0); fusedOob(s, 0); } \
             Number.isNaN(ccOob(s, 10)) && Number.isNaN(ccOob(s, -1)) && Number.isNaN(fusedOob(s, 10)) && Number.isNaN(fusedOob(s, -1));",
        )?;
        assert_eq!(oob.as_bool(), Some(true));

        // Non-ASCII UTF-16 surrogate and Cons/rope strings.
        let non_ascii = realm.eval(
            "function getFused(s, i) { return s.charAt(i).charCodeAt(0); } \
             const emoji = 'a😀b'; \
             const rope = ('hello_' + 'world_') + ('foo_' + 'bar'); \
             for (let k = 0; k < 400; k++) { getFused('xyz', 1); } \
             getFused(emoji, 1) === 0xD83D && getFused(rope, 6) === 119;",
        )?;
        assert_eq!(non_ascii.as_bool(), Some(true));

        // Slicing a flat ASCII string (>= 32 bytes, Flat -> Shared promotion) then reading in JIT.
        let sliced = realm.eval(
            "function readCode(s, i) { return s.charCodeAt(i); } \
             function readFused(s, i) { return s.charAt(i).charCodeAt(0); } \
             const big = 'abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGH'; \
             const sub = big.slice(0, 32); \
             let c = 0, d = 0; \
             for (let k = 0; k < 400; k++) { c = readCode(big, 5); d = readFused(big, 5); } \
             sub.length === 32 && c === 102 && d === 102;",
        )?;
        assert_eq!(sliced.as_bool(), Some(true));

        // Monkey-patched String.prototype.charCodeAt fallback via warmed JIT SetPropIc.
        let patched = realm.eval(
            "function f(s, i) { return s.charAt(i).charCodeAt(0); } \
             function patch(o, v) { o.charCodeAt = v; } \
             const dummy = { charCodeAt: null }; \
             for (let k = 0; k < 400; k++) { f('abc', 1); patch(dummy, k); } \
             const orig = String.prototype.charCodeAt; \
             patch(String.prototype, function() { return 777; }); \
             const out = f('abc', 1); \
             patch(String.prototype, orig); \
             out;",
        )?;
        assert_eq!(patched.as_int(), Some(777));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_preheader_typed_array_bce_and_oob_bound_fallback() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        // (a) n === a.length (BCE active, 0 deopts)
        let in_bounds = realm.eval(
            "function vecAdd(out, a, b, n) { \
                for (var i = 0; i < n; i++) { out[i] = a[i] + b[i]; } \
                return out[n - 1]; \
             } \
             const a = new Float64Array(8); \
             const b = new Float64Array(8); \
             const out = new Float64Array(8); \
             for (var k = 0; k < 8; k++) { a[k] = k + 1; b[k] = (k + 1) * 10; } \
             let last = 0; \
             for (var r = 0; r < 500; r++) { last = vecAdd(out, a, b, 8); } \
             last;",
        )?;
        assert_eq!(in_bounds.as_number(), Some(88.0));
        assert!(
            realm
                .vm()
                .jit_table
                .iter()
                .filter_map(Option::as_ref)
                .any(|e| e.compiled.is_some()),
            "expected vecAdd to JIT-compile"
        );
        let any_deopt = realm
            .vm()
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .any(|e| e.deopt_count > 0);
        assert!(!any_deopt, "expected zero deopts on in-bounds BCE path");

        // (b) n > a.length (preheader bound <= ta_len fails cleanly, slow path writes NaN for OOB)
        let oob_bound = realm.eval(
            "const a2 = new Float64Array(4); \
             const b2 = new Float64Array(4); \
             const out2 = new Float64Array(6); \
             for (var k = 0; k < 4; k++) { a2[k] = k + 1; b2[k] = 100; } \
             vecAdd(out2, a2, b2, 6); \
             out2[0] === 101 && out2[3] === 104 && Number.isNaN(out2[4]) && Number.isNaN(out2[5]);",
        )?;
        assert_eq!(oob_bound.as_bool(), Some(true));

        // (c) negative initial index i = -1 (preheader idx_init >= 0 fails cleanly, no OOB read)
        let neg_init = realm.eval(
            "function vecNeg(a, start, n) { \
                let sum = 0; \
                for (var i = start; i < n; i++) { sum = sum + a[i]; } \
                return sum; \
             } \
             const a3 = new Float64Array([1, 2, 3, 4]); \
             for (var r = 0; r < 500; r++) { vecNeg(a3, 0, 4); } \
             Number.isNaN(vecNeg(a3, -1, 4));",
        )?;
        assert_eq!(neg_init.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_local_ta_cse_straight_line_and_invalidation() -> Result<(), Box<dyn std::error::Error>> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let ok = realm.eval(
            "function add8(out, a, b) { \
                out[0] = a[0] + b[0]; \
                out[1] = a[1] + b[1]; \
                out[2] = a[2] + b[2]; \
                out[3] = a[3] + b[3]; \
                out[4] = a[4] + b[4]; \
                out[5] = a[5] + b[5]; \
                out[6] = a[6] + b[6]; \
                out[7] = a[7] + b[7]; \
                return out[0] + out[7]; \
             } \
             const a = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]); \
             const b = new Float32Array([10, 20, 30, 40, 50, 60, 70, 80]); \
             const out = new Float32Array(8); \
             let last = 0; \
             for (var i = 0; i < 200; i++) { last = add8(out, a, b); } \
             last === 99 && out[3] === 44 && out[7] === 88;",
        )?;
        assert_eq!(ok.as_bool(), Some(true));
        let any_deopt = realm
            .vm()
            .jit_table
            .iter()
            .filter_map(Option::as_ref)
            .any(|e| e.deopt_count > 0);
        assert!(
            !any_deopt,
            "expected zero deopts on straight-line TA CSE path"
        );

        // Regular array fallback
        let arr_ok = realm.eval(
            "const arr = [1, 2, 3, 4, 5, 6, 7, 8]; \
             const out2 = new Float32Array(8); \
             add8(out2, arr, b) === 99 && out2[4] === 55;",
        )?;
        assert_eq!(arr_ok.as_bool(), Some(true));

        // Shorter Float32Array fallback (OOB reads undefined -> NaN)
        let short_ok = realm.eval(
            "const shortA = new Float32Array([1, 2, 3, 4]); \
             const out3 = new Float32Array(8); \
             Number.isNaN(add8(out3, shortA, b)) && out3[0] === 11 && out3[3] === 44 && Number.isNaN(out3[4]);",
        )?;
        assert_eq!(short_ok.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_live_proto_ic_fresh_object_create_hits_without_recompile() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        realm.eval(
            "function run(proto) { \
                 var obj = Object.create(proto); \
                 obj.off = 3; \
                 var s = 0; \
                 for (var i = 0; i < 500; i++) s += obj.val; \
                 return s; \
             } \
             var p1 = { base: 7 }; \
             Object.defineProperty(p1, 'val', { get: function() { return (this.base + this.off) | 0; } });",
        )?;
        for _ in 0..6 {
            let v = realm.eval("run(p1)")?;
            assert_eq!(v.as_number(), Some(5000.0));
        }
        for entry in realm.vm().jit_table.iter().flatten() {
            assert_eq!(
                entry.recompile_count, 0,
                "fresh Object.create(proto) should not trigger Tier-2 recompiles"
            );
        }
        let v2 = realm.eval(
            "var p2 = { base: 7 }; \
             Object.defineProperty(p2, 'val', { get: function() { return 99; } }); \
             run(p2)",
        )?;
        assert_eq!(v2.as_number(), Some(49500.0));
        realm.eval(
            "function runData(proto) { \
                 var obj = Object.create(proto); \
                 var s = 0; \
                 for (var i = 0; i < 500; i++) s += obj.x; \
                 return s; \
             } \
             var pData = { x: 10 }; \
             let k = 7; \
             var pClosure = {}; \
             Object.defineProperty(pClosure, 'x', { get() { return k + 100; } });",
        )?;
        for _ in 0..5 {
            let v = realm.eval("runData(pData)")?;
            assert_eq!(v.as_number(), Some(5000.0));
        }
        let v3 = realm.eval("runData(pClosure)")?;
        assert_eq!(v3.as_number(), Some(107.0 * 500.0));
        Ok(())
    }

    #[test]
    fn lazy_function_prototype_semantics_and_minor_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        let res = realm.eval(
            "function Foo(x) { this.x = x; }
             var arrow = () => 1;
             var before = ('prototype' in Foo) && (typeof arrow.prototype === 'undefined');
             var p = Foo.prototype;
             var ctorOk = p.constructor === Foo;
             var inst = new Foo(42);
             // `instanceof` throws a TypeError for a target without a `prototype` object.
             var arrowThrows = false;
             try { inst instanceof arrow; } catch (e) { arrowThrows = e instanceof TypeError; }
             var instOk = inst.x === 42 && (inst instanceof Foo) && arrowThrows;
             var names = Object.getOwnPropertyNames(Foo);
             var namesOk = names.indexOf('prototype') >= 0;
             var custom = { tag: 99 };
             Foo.prototype = custom;
             var customOk = Foo.prototype === custom && (new Foo(1)).tag === 99;
             before && ctorOk && instOk && namesOk && customOk",
        )?;
        assert_eq!(res.as_bool(), Some(true));
        Ok(())
    }

    #[test]
    fn jit_inline_pure_arrow_and_reject_lexical_this_arrow() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(sync_jit_cfg())?;
        realm.eval(
            "const f = (a, b) => ((a * 3) + b) | 0;
             function hot(n) {
                 let acc = 0;
                 for (let i = 0; i < n; i++) {
                     acc = (acc + f(i, 7)) | 0;
                 }
                 return acc;
             }
             const obj = { k: 10, make() { return (x) => this.k + x; } };
             const g = obj.make();",
        )?;
        let mut expected = 0i32;
        for i in 0..5000i32 {
            expected = expected.wrapping_add(i.wrapping_mul(3).wrapping_add(7));
        }
        let v = realm.eval("hot(5000)")?;
        assert_eq!(v.as_number(), Some(expected as f64));
        let lex = realm.eval("g.call({ k: 999 }, 5)")?;
        assert_eq!(lex.as_number(), Some(15.0));
        Ok(())
    }

    #[test]
    fn jit_large_fn_adaptive_tier2_selective_ssa_and_bounded_recompiles() -> EcmaResult<()> {
        let mut src = String::from("function largeHot(n) {\n");
        for i in 0..70 {
            src.push_str(&format!("  let v{i} = {i};\n"));
        }
        src.push_str(
            "  let acc = 0;\n\
               for (let i = 0; i < n; i++) {\n\
                 acc = (acc + i + v0 + v1 + v2 + v69) | 0;\n\
                 v0 = (v0 + 1) | 0;\n\
               }\n\
               return acc;\n\
             }\n\
             function runLarge() {\n\
               let total = 0;\n\
               for (let k = 0; k < 80; k++) {\n\
                 total = (total + largeHot(120)) | 0;\n\
               }\n\
               return total;\n\
             }\n\
             runLarge()",
        );

        let mut interp = crate::Realm::with_config(sync_jit_cfg())?;
        interp.vm_mut().hot_threshold = u32::MAX;
        let expected = interp.eval(&src)?;

        let mut jit = crate::Realm::with_config(sync_jit_cfg())?;
        let got = jit.eval(&src)?;
        assert_eq!(got.as_number(), expected.as_number());

        #[cfg(feature = "jit")]
        {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !jit.vm().pending_bg_jobs.is_empty() && std::time::Instant::now() < deadline {
                jit.vm_mut().poll_bg_compilations();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            jit.vm_mut().poll_bg_compilations();
            let vm = jit.vm();
            let large_entry = vm.jit_table.iter().enumerate().find_map(|(idx, slot)| {
                let proto = vm.protos.get(idx)?;
                if proto.reg_count > 64 || proto.code.len() > 512 {
                    slot.as_ref()
                } else {
                    None
                }
            });
            if let Some(entry) = large_entry {
                assert!(entry.optimized, "large hot fn should promote to Tier-2");
                assert!(
                    entry.recompile_count <= 2,
                    "large hot fn recompile_count exceeded bound: {}",
                    entry.recompile_count
                );
            }
        }
        Ok(())
    }

    #[test]
    fn jit_arrow_inliner_differential_arguments_exceptions_and_proto() -> EcmaResult<()> {
        let script = "
            const thrower = (x) => {
                if (x === 37) throw new Error('boom');
                return (x * 2 + 1) | 0;
            };
            function testExc() {
                let sum = 0;
                for (let i = 0; i < 60; i++) {
                    try {
                        sum = (sum + thrower(i)) | 0;
                    } catch (e) {
                        sum = (sum + 1000) | 0;
                    }
                }
                return sum;
            }
            function testArgs(a, b) {
                const arrow = (x) => arguments.length + arguments[0] + x;
                let acc = 0;
                for (let i = 0; i < 60; i++) {
                    acc = (acc + arrow(i)) | 0;
                }
                return acc;
            }
            function testProtoSetter() {
                const o = {};
                let side = 0;
                Object.defineProperty(Object.prototype, '__w13_prop', {
                    configurable: true,
                    set(v) { side = (side + v) | 0; }
                });
                const setter = (x) => { o.__w13_prop = x; return x; };
                let acc = 0;
                for (let i = 0; i < 60; i++) {
                    acc = (acc + setter(i)) | 0;
                }
                delete Object.prototype.__w13_prop;
                return (acc + side) | 0;
            }
            let r1 = testExc();
            let r2 = testArgs(10, 20);
            let r3 = testProtoSetter();
            [r1, r2, r3].join(',')
        ";

        let mut interp = crate::Realm::with_config(sync_jit_cfg())?;
        interp.vm_mut().hot_threshold = u32::MAX;
        let expected = interp.eval(script)?;

        let mut jit = crate::Realm::with_config(sync_jit_cfg())?;
        let got = jit.eval(script)?;
        assert_eq!(jit.format_value(got), interp.format_value(expected));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn jit_background_tier2_installs_and_drop_is_safe() -> EcmaResult<()> {
        let script = "
            const proto = { base: 7 };
            const obj = Object.create(proto);
            function hot(o, n) {
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    acc = (acc + o.base + i) | 0;
                }
                return acc;
            }
            let sum = 0;
            for (let k = 0; k < 250; k++) {
                sum = (sum + hot(obj, 10)) | 0;
            }
            sum
        ";
        let mut interp = crate::Realm::new()?;
        interp.vm_mut().hot_threshold = u32::MAX;
        let expected = interp.eval(script)?;

        let mut jit = crate::Realm::new()?;
        let got = jit.eval(script)?;
        assert_eq!(jit.format_value(got), interp.format_value(expected));

        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
        while !jit.vm_mut().pending_bg_jobs.is_empty() && std::time::Instant::now() < deadline {
            jit.vm_mut().poll_bg_compilations();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        jit.vm_mut().poll_bg_compilations();
        assert!(
            jit.vm_mut()
                .jit_table
                .iter()
                .flatten()
                .any(|e| e.optimized && e.compiled.is_some()),
            "expected at least one background Tier-2 entry to be installed"
        );

        let mut short_lived = crate::Realm::new()?;
        let _ = short_lived.eval(script)?;
        drop(short_lived);
        Ok(())
    }

    #[test]
    fn jit_background_tier2_cancellation_generation_and_ic_invalidation_stress() -> EcmaResult<()> {
        let script = "
            var proto = { base: 3 };
            var obj = Object.create(proto);
            function hot(o, n) {
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    acc = (acc + o.base + i) | 0;
                }
                return acc;
            }
            var sum = 0;
            for (let k = 0; k < 250; k++) {
                sum = (sum + hot(obj, 10)) | 0;
            }
            sum
        ";
        // `var` lets this script run after `script` in one realm; `const` would be a SyntaxError.
        let mutate_script = "
            var proto = { base: 3 };
            var obj = Object.create(proto);
            function hot(o, n) {
                let acc = 0;
                for (let i = 0; i < n; i++) {
                    acc = (acc + o.base + i) | 0;
                }
                return acc;
            }
            var sum = 0;
            for (let k = 0; k < 250; k++) {
                sum = (sum + hot(obj, 10)) | 0;
            }
            proto.base = 17;
            Object.prototype.extra = 5;
            for (let k = 0; k < 250; k++) {
                sum = (sum + hot(obj, 10) + (obj.extra | 0)) | 0;
            }
            sum
        ";

        for _ in 0..12 {
            let mut r = crate::Realm::new()?;
            let _ = r.eval(script)?;
            drop(r);
        }

        let mut interp = crate::Realm::new()?;
        interp.vm_mut().hot_threshold = u32::MAX;
        let expected = interp.eval(mutate_script)?;

        let mut jit = crate::Realm::new()?;
        let _ = jit.eval(script)?;
        jit.vm_mut().set_jit_enabled(false);
        jit.vm_mut().set_jit_enabled(true);
        std::thread::sleep(std::time::Duration::from_millis(20));
        jit.vm_mut().poll_bg_compilations();
        let got = jit.eval(mutate_script)?;
        assert_eq!(jit.format_value(got), interp.format_value(expected));
        Ok(())
    }

    #[test]
    fn jit_baseline_profitability_threshold_scaling_and_no_infinite_tier_up() -> EcmaResult<()> {
        // 1. `hot_threshold = u32::MAX` disables Baseline as well; otherwise
        //    `baseline_threshold` stays independent of `hot_threshold` (default 8,
        //    or whatever the caller configures), while `jit_loop_free_threshold` scales.
        let disabled_vm = Vm::new(crate::vm::VmConfig {
            hot_threshold: u32::MAX,
            ..crate::vm::VmConfig::default()
        });
        assert_eq!(disabled_vm.baseline_threshold, u32::MAX);

        let scaled_vm = Vm::new(crate::vm::VmConfig {
            hot_threshold: 4096,
            ..crate::vm::VmConfig::default()
        });
        assert_eq!(
            scaled_vm.baseline_threshold,
            crate::vm::state::DEFAULT_BASELINE_THRESHOLD
        );
        assert_eq!(scaled_vm.jit_loop_free_threshold, 4096 * 16);

        let custom_base_vm = Vm::new(crate::vm::VmConfig {
            hot_threshold: 4096,
            baseline_threshold: 32,
            ..crate::vm::VmConfig::default()
        });
        assert_eq!(custom_base_vm.baseline_threshold, 32);

        // 2. Trivial 2-op function is rejected by Baseline profitability gate;
        //    non-trivial loop-free function compiles to Baseline and does not
        //    re-enqueue infinitely once `optimized` is set.
        let mut realm = crate::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            ..crate::vm::VmConfig::default()
        })?;
        let res = realm.eval(
            "
            function empty() {}
            function factory(x) { return () => x; }
            function nontrivial(a, b, c) { return ((a + b) * c) | 0; }
            let s = 0;
            for (let i = 0; i < 40; i++) {
                empty();
                let fn = factory(i);
                s = (s + fn() + nontrivial(i, i + 1, 3)) | 0;
            }
            s
            ",
        )?;
        assert_eq!(res, JsValue::from_int(5580));
        assert!(
            realm.stats().jit_baseline_rejected >= 1,
            "expected trivial/fallback-heavy functions to be rejected by Baseline profitability gate"
        );
        assert!(realm.stats().jit_baseline_compiles >= 1);

        // Simulate a Baseline entry whose Tier-2 attempt already completed with `optimized = true`
        // (e.g. Cranelift declined it): calling it past `baseline_tier_up_threshold` must NOT
        // enqueue any further background jobs.
        let Some(nt_pid) = realm.vm().jit_table.iter().enumerate().find_map(|(i, e)| {
            e.as_ref()
                .filter(|e| e.tier == JitCodeTier::Baseline && e.compiled.is_some())
                .map(|_| i)
        }) else {
            return Err(EcmaError::TypeError(
                "expected a Baseline-compiled function".into(),
            ));
        };
        if let Some(Some(entry)) = realm.vm_mut().jit_table.get_mut(nt_pid) {
            entry.optimized = true;
            entry.fast_execs = 10_000;
        }
        realm.vm_mut().pending_bg_jobs.clear();
        let _ = realm.eval("for (let i = 0; i < 10; i++) nontrivial(i, 2, 3);")?;
        assert!(
            !realm.vm().pending_bg_jobs.iter().any(|(k, _, _)| matches!(
                k,
                crate::jit::bg::BgJobKind::WholeFn { proto_id } if *proto_id as usize == nt_pid
            )),
            "Baseline entry with optimized=true must not re-enqueue Tier-2 jobs"
        );
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_baseline_osr_float_and_typed_array() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            hot_threshold: 8,
            baseline_threshold: 4,
            ..crate::vm::VmConfig::default()
        })?;
        let res = realm.eval(
            "
            let a = new Float32Array(64);
            let b = new Float32Array(64);
            let c = new Float32Array(64);
            for (let i = 0; i < 64; i++) {
                a[i] = i * 0.5 + 1.0;
                b[i] = i * 0.25 + 2.0;
            }
            let sum = 0.0;
            let lt_nan = false;
            let div_nan = 0 / 0;
            for (let iter = 0; iter < 50; iter++) {
                for (let i = 0; i < 64; i++) {
                    let x = a[i];
                    let y = b[i];
                    let z = ((x + y) - (x - y)) * 0.5 / 2.0;
                    c[i] = z;
                    if (z < 10.0) {
                        sum = sum + c[i];
                    }
                    if (div_nan < z) {
                        lt_nan = true;
                    }
                }
            }
            let ok = (div_nan !== div_nan) && !lt_nan && (sum > 0);
            ok ? Math.round(sum * 100) : -1
            ",
        )?;
        assert!(realm.stats().jit_baseline_compiles >= 1);
        let mut expected = 0.0f64;
        for _ in 0..50 {
            for i in 0..64 {
                let x = ((i as f64) * 0.5 + 1.0) as f32 as f64;
                let y = ((i as f64) * 0.25 + 2.0) as f32 as f64;
                let z = (((x + y) - (x - y)) * 0.5 / 2.0) as f32 as f64;
                if z < 10.0 {
                    expected += z;
                }
            }
        }
        assert_eq!(res.as_number(), Some((expected * 100.0).round()));
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_baseline_osr_tier_up_slice_and_fuel() -> EcmaResult<()> {
        let cfg = |fuel| crate::vm::VmConfig {
            sync_jit: false,
            hot_threshold: 8,
            baseline_threshold: 4,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            fuel,
            ..crate::vm::VmConfig::default()
        };

        // Short loop finishes inside Baseline OSR without triggering Tier-2.
        let mut short_realm = crate::Realm::with_config(cfg(u64::MAX))?;
        if short_realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let short_val =
            short_realm.eval("let s = 0; for (let i = 0; i < 500; i++) { s = s + i; } s;")?;
        assert_eq!(short_val.as_number(), Some(124_750.0));
        assert!(short_realm.stats().jit_baseline_compiles >= 1);
        assert_eq!(short_realm.stats().jit_tier2_compiles, 0);

        // Long single-call loop exits Baseline OSR at the slice and promotes to Tier-2.
        let mut long_realm = crate::Realm::with_config(cfg(u64::MAX))?;
        let wait_bg_tier2 = |realm: &mut crate::Realm| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while realm.stats().jit_tier2_compiles == 0
                && !realm.vm().pending_bg_jobs.is_empty()
                && std::time::Instant::now() < deadline
            {
                realm.vm_mut().poll_bg_compilations();
                if realm.stats().jit_tier2_compiles == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        };

        let long_val =
            long_realm.eval("let s = 0; for (let i = 0; i < 30000; i++) { s = s + i; } s;")?;
        assert_eq!(long_val.as_number(), Some(449_985_000.0));
        assert!(long_realm.stats().jit_baseline_compiles >= 1);
        wait_bg_tier2(&mut long_realm);
        assert!(long_realm.stats().jit_tier2_compiles >= 1);
        for entry in long_realm.vm().osr_unboxed_cache.values() {
            assert_eq!(entry.deopt_count, 0);
        }

        // Finite fuel below and above the slice still exhausts fuel accurately.
        for fuel in [500_u64, 26_000_u64] {
            let mut fuel_realm = crate::Realm::with_config(cfg(fuel))?;
            let err =
                fuel_realm.eval("let s = 0; for (let i = 0; i < 30000; i++) { s = s + i; } s;");
            assert!(
                matches!(err, Err(EcmaError::FuelExhausted)),
                "expected FuelExhausted for fuel={fuel}, got {err:?}"
            );
        }

        // Long single-call loop calling a helper JS function inside the loop body
        // completes without FuelExhausted and promotes to Tier-2.
        let mut call_realm = crate::Realm::with_config(cfg(u64::MAX))?;
        let call_val = call_realm.eval(
            "function addOne(x) { return x + 1; } \
             let s = 0; for (let i = 0; i < 30000; i++) { s = s + addOne(i); } s;",
        )?;
        assert_eq!(call_val.as_number(), Some(450_015_000.0));
        assert!(call_realm.stats().jit_baseline_compiles >= 1);
        wait_bg_tier2(&mut call_realm);
        assert!(call_realm.stats().jit_tier2_compiles >= 1);
        for entry in call_realm.vm().osr_unboxed_cache.values() {
            assert_eq!(entry.deopt_count, 0);
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_baseline_runs_tier1_before_compile() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            hot_threshold: 100,
            baseline_threshold: 7,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            ..crate::vm::VmConfig::default()
        })?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let res = realm.eval(
            "function loopy(n) { \
                let s = 0; \
                for (let i = 0; i < n; i++) { s = s + i; } \
                return s; \
             } \
             let total = 0; \
             for (let k = 0; k < 20; k++) { total = total + loopy(2); } \
             total;",
        )?;
        assert_eq!(res.as_number(), Some(20.0));
        let loopy = realm
            .vm()
            .protos
            .iter()
            .find(|p| p.name.as_deref() == Some("loopy"));
        let Some(proto) = loopy else {
            return Err(EcmaError::TypeError("expected loopy proto".into()));
        };
        assert_eq!(proto.tier, crate::bytecode::Tier::Tier1);
        assert!(proto.has_loop);
        assert!(realm.stats().tier1_compilations >= 1);
        assert!(realm.stats().jit_baseline_compiles >= 1);
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_work_based_tier2_gate_skips_tiny_callback_and_promotes_loopy_fn() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            ..crate::vm::VmConfig::default()
        })?;
        if realm.vm().jit_compiler.is_none() {
            return Ok(());
        }
        let cb_res = realm.eval(
            "function cb(x) { return x + 1; } \
             let s = 0; for (let i = 0; i < 300; i++) { s = s + cb(i); } s;",
        )?;
        assert_eq!(cb_res.as_number(), Some(45_150.0));
        realm.vm_mut().poll_bg_compilations();
        assert_eq!(realm.stats().jit_tier2_compiles, 0);

        let scene_res = realm.eval(
            "function projectScene(n) { \
                let acc = 0; \
                for (let i = 0; i < n; i++) { acc = acc + i; } \
                return acc; \
             } \
             let total = 0; \
             for (let k = 0; k < 64; k++) { total = total + projectScene(200); } \
             total;",
        )?;
        assert_eq!(scene_res.as_number(), Some(64.0 * 19_900.0));
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while realm.stats().jit_tier2_compiles == 0 && std::time::Instant::now() < deadline {
            realm.vm_mut().poll_bg_compilations();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(realm.stats().jit_tier2_compiles >= 1);
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn jit_baseline_direct_call_sets_frame_idx_sentinel_and_preserves_caller_regs() -> EcmaResult<()>
    {
        // Reproduces TodoMVC-JavaScript-ES5 `view.js` `showEntries`:
        // Baseline-compiled caller evaluates `self._replaceContentWithHtml` and `self.$todoList`
        // into live registers, then direct-calls `self.template.show(param)` which executes
        // slow-path string/property ops via `jit_exec_single_op`. Without `frame_idx = usize::MAX`,
        // callee trampolines clobber the caller's live `vm.frames[frame_idx]` registers.
        let mut realm = crate::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            hot_threshold: 16,
            baseline_threshold: 4,
            ..crate::vm::VmConfig::default()
        })?;
        let res = realm.eval(
            r#"
            function Template() {
                this.prefix = "<li>";
            }
            Template.prototype.show = function(items) {
                let out = "";
                for (let i = 0; i < items.length; i++) {
                    const obj = { title: items[i].title, idx: i };
                    out += this.prefix + obj.title + ":" + obj.idx + "</li>";
                }
                return out;
            };
            function View() {
                this.$todoList = { html: "" };
                this.template = new Template();
            }
            View.prototype._replaceContentWithHtml = function(el, html) {
                el.html = html;
                return html.length;
            };
            View.prototype.showEntries = function(parameter) {
                const self = this;
                return self._replaceContentWithHtml(self.$todoList, self.template.show(parameter));
            };
            const v = new View();
            const items = [{ title: "a" }, { title: "bb" }];
            let total = 0;
            for (let k = 0; k < 60; k++) {
                total += v.showEntries(items);
            }
            total;
            "#,
        )?;
        assert_eq!(res.as_number(), Some(60.0 * 25.0));
        Ok(())
    }

    #[test]
    fn jit_baseline_loop_tier_up_gating() {
        // Promotion needs a minimum call count and enough combined work: background mode
        // accepts one completed call, `sync_jit` needs two.
        assert!(!Vm::is_baseline_loop_tier_up_ready(false, 0, 10_000));
        assert!(Vm::is_baseline_loop_tier_up_ready(false, 1, 10_000));
        assert!(!Vm::is_baseline_loop_tier_up_ready(true, 0, 10_000));
        assert!(!Vm::is_baseline_loop_tier_up_ready(true, 1, 10_000));

        // Cold loopy functions stay on Baseline until combined work reaches threshold.
        assert!(!Vm::is_baseline_loop_tier_up_ready(false, 4, 10));
        assert!(!Vm::is_baseline_loop_tier_up_ready(false, 1, 100));
        assert!(!Vm::is_baseline_loop_tier_up_ready(false, 100, 155));

        // Warmed-up loopy functions promote once both call floor and combined work pass.
        assert!(Vm::is_baseline_loop_tier_up_ready(false, 1, 255));
        assert!(Vm::is_baseline_loop_tier_up_ready(false, 4, 252));
        assert!(Vm::is_baseline_loop_tier_up_ready(false, 176, 80));
        assert!(Vm::is_baseline_loop_tier_up_ready(false, 256, 0));

        // `sync_jit` allows promotion after warm-up calls or combined work >= threshold.
        assert!(!Vm::is_baseline_loop_tier_up_ready(true, 2, 100));
        assert!(Vm::is_baseline_loop_tier_up_ready(true, 2, 254));
        assert!(Vm::is_baseline_loop_tier_up_ready(true, 4, 0));
    }

    #[test]
    fn jit_bg_budget_in_flight_cap_and_cancel_on_drop() -> EcmaResult<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        let mut realm = crate::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            ..crate::vm::VmConfig::default()
        })?;
        let _ = realm.eval("function f(x) { return x + 1; } f(1);")?;
        let proto = realm.vm().protos[0].clone();
        let cancel_flag = Arc::clone(&realm.vm().bg_cancel);
        assert!(!cancel_flag.load(Ordering::Acquire));

        // Enqueue is capped at `MAX_BG_IN_FLIGHT_PER_REALM`.
        let cap = crate::jit::bg::MAX_BG_IN_FLIGHT_PER_REALM;
        realm.vm_mut().bg_in_flight = cap;
        let kind = crate::jit::bg::BgJobKind::WholeFn { proto_id: 0 };
        let proto_gen = realm.vm().proto_gen(0);
        realm
            .vm_mut()
            .enqueue_bg_compile(kind.clone(), 0, true, Vec::new());
        assert_eq!(realm.vm().bg_in_flight, cap);
        assert!(
            !realm
                .vm()
                .pending_bg_jobs
                .contains(&(kind.clone(), true, proto_gen))
        );

        // Draining a completed result decrements `bg_in_flight`.
        let res = crate::jit::bg::BgCompileResult {
            kind: kind.clone(),
            optimize: true,
            proto_gen,
            ic_epoch: 0,
            object_proto_clean: realm.vm().is_virtual_alloc_proto_clean(),
            main_live_proto_ics_base: 0,
            callee_live_bases: Vec::new(),
            compiled: None,
            fast_code_bytes: None,
            embedded_proto_ids: Vec::new(),
            validity_cells: Vec::new(),
            compile_ns: 0,
            evicted: true,
            requeued: false,
            job_id: 0,
            inline_stats: crate::jit::cranelift::InlineCompileStats::default(),
            call_sites: Vec::new(),
            fast_call_sites: Vec::new(),
            inline_call_chains: Vec::new(),
            panicked: false,
        };
        realm
            .vm()
            .bg_completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(res);
        realm.vm().bg_has_completed.store(true, Ordering::Release);
        realm.vm_mut().poll_bg_compilations();
        assert_eq!(realm.vm().bg_in_flight, cap - 1);

        // Cancelled jobs are rejected by `enqueue` and pruned by `pop_highest_priority`.
        let make_job =
            |realm_id: u64, cancel: Arc<AtomicBool>, priority: u8| crate::jit::bg::BgCompileJob {
                realm_id,
                cancel,
                job_cancel: Arc::new(AtomicBool::new(false)),
                has_completed: Arc::new(AtomicBool::new(false)),
                completed_tx: Arc::new(Mutex::new(Vec::new())),
                kind: crate::jit::bg::BgJobKind::WholeFn { proto_id: 0 },
                priority,
                optimize: false,
                allow_opt: true,
                proto_gen: 0,
                main: proto.snapshot_for_bg_jit(),
                main_live_proto_ics_base: 0,
                main_live_proto_ics_len: 0,
                callees: crate::fxhash::FxHashMap::default(),
                extra_boxed: Box::new([]),
                deopted_pcs: crate::fxhash::FxHashSet::default(),
                index_feedback: crate::fxhash::FxHashMap::default(),
                scalar_repl_guard: realm.vm().scalar_repl_guard(),
                string_proto_guard: None,
                ic_epoch: 0,
                object_proto_clean: true,
                has_fuel_limit: false,
                requeued: false,
                job_id: 0,
            };
        let cancelled = Arc::new(AtomicBool::new(true));
        assert!(!crate::jit::bg::enqueue(make_job(
            999,
            Arc::clone(&cancelled),
            1
        )));

        let live = Arc::new(AtomicBool::new(false));
        let mut queue = vec![
            make_job(1, Arc::clone(&cancelled), 2),
            make_job(2, Arc::clone(&live), 0),
        ];
        let popped = crate::jit::bg::pop_highest_priority(&mut queue);
        assert!(popped.is_some_and(|j| j.realm_id == 2));
        assert!(queue.is_empty());

        // Per-job cancellation (`job_cancel`) is also pruned before worker compilation starts.
        let job_cancelled = make_job(3, Arc::clone(&live), 2);
        job_cancelled.job_cancel.store(true, Ordering::Release);
        let job_live = make_job(4, Arc::clone(&live), 0);
        assert!(!crate::jit::bg::enqueue(make_job(
            998,
            Arc::clone(&cancelled),
            1
        )));
        let mut queue2 = vec![job_cancelled, job_live];
        let popped2 = crate::jit::bg::pop_highest_priority(&mut queue2);
        assert!(popped2.is_some_and(|j| j.realm_id == 4));
        assert!(queue2.is_empty());

        // Dropping the realm flips its `bg_cancel` flag so workers drop its jobs immediately.
        drop(realm);
        assert!(cancel_flag.load(Ordering::Acquire));
        Ok(())
    }
}

#[cfg(all(test, feature = "jit"))]
mod code_cache_limit_tests {
    use super::*;
    use crate::vm::VmConfig;
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::atomic::Ordering;

    fn find_proto_id(vm: &Vm, name: &str) -> Option<usize> {
        vm.protos
            .iter()
            .position(|p| p.name.as_deref() == Some(name))
    }

    fn compiled_fn_count(vm: &Vm) -> usize {
        vm.jit_table
            .iter()
            .filter(|slot| slot.as_ref().is_some_and(|e| e.compiled.is_some()))
            .count()
    }

    fn small_cache_cfg(max_jit_code_bytes: usize) -> VmConfig {
        VmConfig {
            sync_jit: true,
            max_jit_code_bytes,
            baseline_threshold: 1,
            hot_threshold: 4,
            jit_loop_free_threshold: 4,
            ..VmConfig::default()
        }
    }

    fn define_hot_fn_src(name: &str, seed: usize) -> String {
        format!(
            "function {name}(x) {{ \
                let s = x + {seed}; \
                for (let i = 0; i < 4; i++) {{ \
                    s = (s + i * 3 + {seed}) | 0; \
                    s = (s ^ (i + 1)) | 0; \
                    s = (s + (x & 7)) | 0; \
                }} \
                return s; \
            }}"
        )
    }

    fn fill_until_full(vm: &mut Vm, prefix: &str, limit: usize) -> EcmaResult<()> {
        for i in 0..limit {
            if vm.code_cache_full {
                break;
            }
            let src = format!(
                "{}\nfor (let r = 0; r < 5; r++) {{ {prefix}_{i}(r); }}",
                define_hot_fn_src(&format!("{prefix}_{i}"), i)
            );
            let _ = vm.eval_source(&src)?;
        }
        Ok(())
    }

    #[test]
    fn full_cache_starts_no_compiles() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(256 * 1024))?;
        fill_until_full(realm.vm_mut(), "fill", 400)?;
        assert!(
            realm.vm().code_cache_full,
            "code cache should reach full with 256 KiB cap"
        );

        let baseline_before = realm.vm().stats.jit_baseline_compiles;
        let tier1_before = realm.vm().stats.jit_tier1_compiles;
        let tier2_before = realm.vm().stats.jit_tier2_compiles;
        let failed_before = realm.vm().stats.jit_compiles_failed_no_room;
        let skipped_before = realm.vm().stats.jit_compiles_skipped_no_room;

        let extra_src = r#"
            let total = 0;
            for (let i = 0; i < 1000; i++) {
                let fnObj = new Function("x", "let s = x; for (let j = 0; j < 4; j++) s += j; return s;");
                for (let r = 0; r < 6; r++) {
                    total += fnObj(i);
                }
            }
            total;
        "#;
        let res = realm.eval(extra_src)?;
        let expected = (0_i64..1000).map(|i| (i + 6) * 6).sum::<i64>() as f64;
        assert_eq!(res.as_number(), Some(expected));

        assert_eq!(realm.vm().stats.jit_baseline_compiles, baseline_before);
        assert_eq!(realm.vm().stats.jit_tier1_compiles, tier1_before);
        assert_eq!(realm.vm().stats.jit_tier2_compiles, tier2_before);
        assert_eq!(realm.vm().stats.jit_compiles_failed_no_room, failed_before);
        assert!(
            realm.vm().stats.jit_compiles_skipped_no_room > skipped_before,
            "expected skipped_no_room to increase while code_cache_full is true"
        );
        Ok(())
    }

    #[test]
    fn phase_change_evicts_cold_set_a_for_set_b() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;

        // Warm up set A and keep all A closures live so only code eviction removes them.
        realm.eval("globalThis.__setA = []; globalThis.__setB = [];")?;
        for i in 0..300 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) >= max_bytes.saturating_mul(3)
            {
                break;
            }
            let name = format!("setA_{i}");
            let src = format!(
                "{}\nglobalThis.__setA.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, i)
            );
            let _ = realm.eval(&src)?;
        }

        let a_pids: Vec<usize> = realm
            .vm()
            .jit_table
            .iter()
            .enumerate()
            .filter_map(|(pid, slot)| slot.as_ref().and_then(|e| e.compiled.as_ref()).map(|_| pid))
            .collect();
        assert!(!a_pids.is_empty(), "set A should have compiled functions");

        // First clean-up clears `used = false` and withdraws direct call targets.
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        // Now run only set B and trigger clean-ups so cold set A gets evicted for B.
        for i in 0..160 {
            let name = format!("setB_{i}");
            let src = format!(
                "{}\nglobalThis.__setB.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, 10_000 + i)
            );
            let _ = realm.eval(&src)?;
            if i % 16 == 0 {
                realm.vm_mut().code_reclaim_ran_for_full_gc = None;
                realm.vm_mut().reclaim_code();
            }
        }
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        let evicted_a = a_pids
            .iter()
            .filter(|&&pid| {
                realm
                    .vm()
                    .jit_table
                    .get(pid)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| e.compiled.is_none())
            })
            .count();
        let compiled_b = realm
            .vm()
            .jit_table
            .iter()
            .enumerate()
            .filter(|(pid, slot)| {
                !a_pids.contains(pid) && slot.as_ref().is_some_and(|e| e.compiled.is_some())
            })
            .count();

        assert!(
            realm.vm().stats.jit_code_evicted_fns > 0,
            "expected cold set A functions to be evicted"
        );
        assert!(
            evicted_a > 0,
            "expected set A entries to lose compiled code"
        );
        assert!(
            compiled_b > 0,
            "expected set B entries to gain compiled code"
        );
        Ok(())
    }

    #[test]
    fn hot_function_keeps_code_through_cleanup() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;

        realm.eval("globalThis.__cold = [];")?;
        let hot_src = format!(
            "{}\nfor (let r = 0; r < 8; r++) {{ hotFn(r); }}",
            define_hot_fn_src("hotFn", 7)
        );
        let _ = realm.eval(&hot_src)?;
        let Some(hot_pid) = find_proto_id(realm.vm(), "hotFn") else {
            return Err(EcmaError::TypeError("missing hotFn proto".into()));
        };
        assert!(
            realm
                .vm()
                .jit_table
                .get(hot_pid)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.compiled.is_some()),
            "hotFn should be compiled before cold filler"
        );

        // Push the cache past 3/4 with cold live functions.
        for i in 0..300 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) > max_bytes.saturating_mul(3) {
                break;
            }
            let name = format!("coldFn_{i}");
            let src = format!(
                "{}\nglobalThis.__cold.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}\nhotFn(1);",
                define_hot_fn_src(&name, 100 + i)
            );
            let _ = realm.eval(&src)?;
        }
        assert!(compiled_fn_count(realm.vm()) > 1);

        // First clean-up clears `used = false` and withdraws direct call targets.
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        // Call only hotFn so its `used` bit becomes `true` while coldFn_* stay cold.
        let _ = realm.eval("hotFn(3);")?;
        assert!(
            realm
                .vm()
                .jit_table
                .get(hot_pid)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.used),
            "hotFn call should mark used = true after cleanup"
        );

        // Trigger a second clean-up with the cache flagged full / over 3/4.
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        assert!(
            realm
                .vm()
                .jit_table
                .get(hot_pid)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.compiled.is_some()),
            "hotFn must keep its compiled code through cleanup"
        );
        Ok(())
    }

    #[test]
    fn cleanup_while_native_frames_active_with_gc_stress() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;
        realm.vm_mut().heap.set_gc_stress(true);

        let reclaim_calls = Rc::new(Cell::new(0_usize));
        let saw_active = Rc::new(Cell::new(0_usize));
        let calls_ref = Rc::clone(&reclaim_calls);
        let active_ref = Rc::clone(&saw_active);

        realm.register_host_fn(
            "__reclaimNow",
            Box::new(move |vm, _args| {
                calls_ref.set(calls_ref.get().saturating_add(1));
                if vm.jit_code_active() {
                    active_ref.set(active_ref.get().saturating_add(1));
                }
                vm.code_cache_full = true;
                vm.code_reclaim_ran_for_full_gc = None;
                vm.reclaim_code();
                Ok(JsValue::undefined())
            }),
        )?;

        let src = r#"
            // (a) recursion through direct calls
            function rec(n, fire) {
                if (n === 0) {
                    if (fire) __reclaimNow();
                    return 1;
                }
                return rec(n - 1, fire) + 1;
            }
            for (let i = 0; i < 8; i++) rec(4, false);
            let a = rec(6, true);

            // (b) constructor
            function Ctor(x, fire) {
                this.x = x * 2;
                if (fire) __reclaimNow();
            }
            for (let i = 0; i < 8; i++) new Ctor(i, false);
            let b = new Ctor(21, true).x;

            // (c) OSR loop
            function osrLoop(n, fire) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s += i;
                    if (fire && i === n - 1) __reclaimNow();
                }
                return s;
            }
            let c = osrLoop(500, true);

            // (d) callback from a builtin (Array.prototype.map)
            let fireCb = false;
            function cb(v) {
                if (fireCb && v === 3) __reclaimNow();
                return v + 10;
            }
            let arr = [1, 2, 3, 4];
            for (let i = 0; i < 8; i++) arr.map(cb);
            fireCb = true;
            let mapped = arr.map(cb);
            let d = mapped[0] + mapped[1] + mapped[2] + mapped[3];

            a * 1000000 + b * 10000 + c + d;
        "#;

        let res = realm.eval(src)?;
        let expected_c = (0_i64..500).sum::<i64>();
        let expected_d = 11_i64 + 12 + 13 + 14;
        let expected = 7_i64 * 1_000_000 + 42 * 10_000 + expected_c + expected_d;
        assert_eq!(res.as_number(), Some(expected as f64));
        assert!(reclaim_calls.get() >= 4);
        assert!(
            saw_active.get() > 0,
            "expected at least one reclaim_code while jit_code_active() was true"
        );

        realm.vm_mut().heap.set_gc_stress(false);
        assert!(!realm.vm().jit_code_active());
        realm.vm_mut().clear_retired_jit_if_idle();
        assert!(realm.vm().jit_retired_code.is_empty());
        Ok(())
    }

    #[test]
    fn removed_function_keeps_deopt_and_recompile_limits() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            sync_jit: true,
            max_jit_code_bytes: 512 * 1024,
            baseline_threshold: u32::MAX,
            hot_threshold: 4,
            jit_loop_free_threshold: 4,
            ..VmConfig::default()
        })?;

        let src = r#"
            function poly(x, y) {
                let s = x + y;
                for (let i = 0; i < 4; i++) {
                    s = s + i;
                }
                return s;
            }
            for (let i = 0; i < 12; i++) {
                poly(i, 1);
            }
        "#;
        let _ = realm.eval(src)?;
        let Some(pid) = find_proto_id(realm.vm(), "poly") else {
            return Err(EcmaError::TypeError("missing poly proto".into()));
        };

        // Trigger a type-change deopt on `poly`.
        let _ = realm.eval("poly('a', 'b');")?;

        // Push cache above 3/4 so `reclaim_code` actually runs cold eviction.
        realm.eval("globalThis.__filler = [];")?;
        for i in 0..240 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) > max_bytes.saturating_mul(3) {
                break;
            }
            let name = format!("filler_{i}");
            let filler_src = format!(
                "{}\nglobalThis.__filler.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, 500 + i)
            );
            let _ = realm.eval(&filler_src)?;
        }

        // Snapshot non-zero deopt/recompile state right before eviction (seeding deterministic
        // limits only if the IC generalized before native entry).
        let (deopt_before, recompile_before, disabled_before) = realm
            .vm()
            .jit_table
            .get(pid)
            .and_then(Option::as_ref)
            .map_or((0, 0, false), |e| {
                (e.deopt_count, e.recompile_count, e.disabled)
            });
        let (expect_deopt, expect_recompile, expect_disabled) =
            if deopt_before > 0 || recompile_before > 0 {
                (deopt_before, recompile_before, disabled_before)
            } else {
                if let Some(Some(entry)) = realm.vm_mut().jit_table.get_mut(pid) {
                    entry.deopt_count = MAX_JIT_DEOPTS - 1;
                    entry.recompile_count = MAX_JIT_RECOMPILES;
                }
                (MAX_JIT_DEOPTS - 1, MAX_JIT_RECOMPILES, false)
            };

        // First clean-up clears `used`, second evicts cold `poly` while keeping limits intact.
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        let (deopt_after, recompile_after, disabled_after) = realm
            .vm()
            .jit_table
            .get(pid)
            .and_then(Option::as_ref)
            .map_or((0, 0, false), |e| {
                (e.deopt_count, e.recompile_count, e.disabled)
            });
        assert_eq!(deopt_after, expect_deopt);
        assert_eq!(recompile_after, expect_recompile);
        assert_eq!(disabled_after, expect_disabled);

        // Once disabled at MAX_JIT_DEOPTS, eviction and subsequent calls (even with room in the
        // cache) do not re-enable or recompile it.
        if let Some(Some(entry)) = realm.vm_mut().jit_table.get_mut(pid) {
            entry.deopt_count = MAX_JIT_DEOPTS;
            entry.disabled = true;
            entry.compiled = None;
        }
        realm.vm_mut().code_cache_full = false;
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();
        let _ = realm.eval("for (let i = 0; i < 20; i++) poly(i, 2);")?;
        let still_disabled = realm
            .vm()
            .jit_table
            .get(pid)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.disabled && e.deopt_count == MAX_JIT_DEOPTS && e.compiled.is_none());
        assert!(still_disabled);
        Ok(())
    }

    #[test]
    fn bg_job_finishing_after_cache_full_does_not_install_or_repeat() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            sync_jit: false,
            max_jit_code_bytes: 512 * 1024,
            baseline_threshold: u32::MAX,
            hot_threshold: 4,
            jit_loop_free_threshold: 4,
            ..VmConfig::default()
        })?;
        let _ = realm.eval(
            "function bgTarget(x) { let s = 0; for (let i = 0; i < 4; i++) s += x + i; return s; }",
        )?;
        let Some(pid) = find_proto_id(realm.vm(), "bgTarget") else {
            return Err(EcmaError::TypeError("missing bgTarget proto".into()));
        };
        let kind = crate::jit::bg::BgJobKind::WholeFn {
            proto_id: pid as u32,
        };
        let proto_gen = realm.vm().proto_gen(pid as u32);
        let key = (kind.clone(), true, proto_gen);

        if realm.vm().jit_table.len() <= pid {
            realm.vm_mut().jit_table.resize_with(pid + 1, || None);
        }
        let slot = &mut realm.vm_mut().jit_table[pid];
        let entry = slot.get_or_insert_with(|| JitTableEntry {
            compiled: None,
            tier: JitCodeTier::CraneliftFast,
            deopt_count: 0,
            disabled: false,
            compiled_ic_epoch: 0,
            recompile_count: 0,
            optimized: false,
            fast_execs: 0,
            bg_pending: false,
            bg_cancel: None,
            eviction_count: 0,
            used: false,
            last_used_epoch: 0,
            evicted_in_cleanup_epoch: None,
            no_room_cleanup_epoch: None,
            baseline_unsupported: false,
            deopted_pcs: crate::fxhash::FxHashSet::default(),
            index_feedback: crate::fxhash::FxHashMap::default(),
            opt_disabled: false,
            opt_deopt_count: 0,
        });
        entry.bg_pending = true;
        realm.vm_mut().pending_bg_jobs.insert(key.clone());
        realm.vm_mut().bg_pending_estimates.insert(key, 1024);
        realm.vm_mut().bg_pending_estimated_bytes = 1024;
        realm.vm_mut().bg_in_flight = 1;

        let res = crate::jit::bg::BgCompileResult {
            kind,
            optimize: true,
            proto_gen,
            ic_epoch: 0,
            object_proto_clean: realm.vm().is_virtual_alloc_proto_clean(),
            main_live_proto_ics_base: 0,
            callee_live_bases: Vec::new(),
            compiled: Some((vec![0xC3; 64], Vec::new(), Vec::new())),
            fast_code_bytes: None,
            embedded_proto_ids: Vec::new(),
            validity_cells: Vec::new(),
            compile_ns: 0,
            evicted: false,
            requeued: false,
            job_id: 0,
            inline_stats: crate::jit::cranelift::InlineCompileStats::default(),
            call_sites: Vec::new(),
            fast_call_sites: Vec::new(),
            inline_call_chains: Vec::new(),
            panicked: false,
        };
        realm
            .vm()
            .bg_completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(res);
        realm.vm().bg_has_completed.store(true, Ordering::Release);

        // Cache fills before the background result drains.
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().drain_bg_compilations();

        let entry_ok = realm
            .vm()
            .jit_table
            .get(pid)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.compiled.is_none() && !e.bg_pending && e.recompile_count == 0);
        assert!(
            entry_ok,
            "bg job must not install, keep bg_pending, or bump recompile_count"
        );
        assert!(realm.vm().stats.jit_compiles_failed_no_room >= 1);
        assert_eq!(realm.vm().bg_in_flight, 0);
        assert!(realm.vm().pending_bg_jobs.is_empty());

        // Calling the function repeatedly while full must return exact results and not re-queue.
        let r = realm.eval("let acc = 0; for (let i = 0; i < 50; i++) acc += bgTarget(2); acc;")?;
        assert_eq!(r.as_number(), Some(50.0 * 14.0));
        assert!(realm.vm().pending_bg_jobs.is_empty());
        assert_eq!(realm.vm().bg_in_flight, 0);
        assert!(
            realm
                .vm()
                .jit_table
                .get(pid)
                .and_then(Option::as_ref)
                .is_some_and(|e| !e.bg_pending && e.compiled.is_none())
        );
        Ok(())
    }

    #[test]
    fn two_realms_share_process_limit() -> EcmaResult<()> {
        let budget = crate::jit::exec_mem::TestJitBudget::new(512 * 1024);

        let mut realm1 = crate::Realm::with_config(small_cache_cfg(16 * 1024 * 1024))?;
        let mut realm2 = crate::Realm::with_config(small_cache_cfg(16 * 1024 * 1024))?;
        realm1
            .vm_mut()
            .code_arena
            .set_test_budget(std::sync::Arc::clone(&budget));
        realm2.vm_mut().code_arena.set_test_budget(budget);

        fill_until_full(realm1.vm_mut(), "r1", 500)?;
        assert!(
            realm1.vm().code_cache_full,
            "realm 1 should hit process-wide MAX_TOTAL_JIT_CODE_BYTES"
        );

        let r2_res = realm2.eval(
            r#"
            let sum = 0;
            for (let i = 0; i < 120; i++) {
                let fnObj = new Function("x", "let s = x; for (let j = 0; j < 4; j++) s += j; return s;");
                for (let r = 0; r < 6; r++) {
                    sum += fnObj(i);
                }
            }
            sum;
            "#,
        )?;
        let expected = (0_i64..120).map(|i| (i + 6) * 6).sum::<i64>() as f64;
        assert_eq!(r2_res.as_number(), Some(expected));
        assert!(
            realm2.vm().code_cache_full
                || realm2.vm().stats.jit_compiles_skipped_no_room > 0
                || realm2.vm().stats.jit_compiles_failed_no_room > 0,
            "realm 2 should observe the exhausted process-wide JIT limit"
        );
        Ok(())
    }

    thread_local! {
        static FAKE_CLOCK_MS: Cell<u64> = const { Cell::new(0) };
        static FAKE_CLOCK_READS: Cell<u64> = const { Cell::new(0) };
    }

    fn fake_clock_now_ms() -> u64 {
        FAKE_CLOCK_READS.with(|r| r.set(r.get().saturating_add(1)));
        FAKE_CLOCK_MS.with(Cell::get)
    }

    fn reset_fake_clock(ms: u64) {
        FAKE_CLOCK_MS.with(|t| t.set(ms));
        FAKE_CLOCK_READS.with(|r| r.set(0));
    }

    fn set_fake_clock(ms: u64) {
        FAKE_CLOCK_MS.with(|t| t.set(ms));
    }

    fn fake_clock_reads() -> u64 {
        FAKE_CLOCK_READS.with(Cell::get)
    }

    #[test]
    fn timer_reclaim_evicts_cold_code_without_full_gc_and_compiles_new_hot_fn() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;
        reset_fake_clock(0);
        realm.vm_mut().jit_clock_fn = fake_clock_now_ms;

        realm.eval("globalThis.__coldA = [];")?;
        for i in 0..300 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) > max_bytes.saturating_mul(3) {
                break;
            }
            let name = format!("coldA_{i}");
            let src = format!(
                "{}\nglobalThis.__coldA.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, i)
            );
            let _ = realm.eval(&src)?;
        }
        assert!(compiled_fn_count(realm.vm()) > 0);

        // Mark compiled entries used so the initial clean-up clears `used = false`
        // rather than evicting entries already marked unused during setup.
        for entry in realm.vm_mut().jit_table.iter_mut().flatten() {
            entry.used = true;
        }
        // Initial clean-up clears `used = false` and records current full_gc_runs.
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        // Keep cache marked full with no full GC pending.
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_due = false;
        realm.vm_mut().code_reclaim_wait_ms = crate::vm::state::CODE_RECLAIM_INITIAL_WAIT_MS;
        let full_gc_before = realm.vm().heap.full_gc_runs();
        let cleanups_before = realm.vm().stats.jit_code_cleanups;
        let evicted_before = realm.vm().stats.jit_code_evicted_fns;
        realm.vm_mut().stats.jit_compiles_skipped_no_room = 0;
        realm.vm_mut().code_full_poll_ticks = 0;

        // Advance fake clock past 500 ms and issue exactly 4,096 refusals.
        set_fake_clock(realm.vm().last_code_reclaim_ms + 500);
        for _ in 0..4_095 {
            assert!(!realm.vm_mut().check_jit_code_room(1024));
            assert!(!realm.vm().code_reclaim_due);
        }
        assert!(!realm.vm_mut().check_jit_code_room(1024));
        assert!(realm.vm().code_reclaim_due);

        realm.vm_mut().gc_safepoint()?;

        assert_eq!(realm.vm().stats.jit_code_cleanups, cleanups_before + 1);
        assert_eq!(realm.vm().heap.full_gc_runs(), full_gc_before);
        assert!(
            realm.vm().stats.jit_code_evicted_fns > evicted_before,
            "timer clean-up should evict cold functions"
        );
        assert!(!realm.vm().code_reclaim_due);

        let new_hot_src = format!(
            "{}\nfor (let r = 0; r < 8; r++) {{ timerNewHot(r); }}",
            define_hot_fn_src("timerNewHot", 9999)
        );
        let _ = realm.eval(&new_hot_src)?;
        let Some(new_pid) = find_proto_id(realm.vm(), "timerNewHot") else {
            return Err(EcmaError::TypeError("missing timerNewHot proto".into()));
        };
        assert!(
            realm
                .vm()
                .jit_table
                .get(new_pid)
                .and_then(Option::as_ref)
                .is_some_and(|e| e.compiled.is_some()),
            "new hot function should compile after timer clean-up frees room"
        );
        Ok(())
    }

    #[test]
    fn timer_reclaim_all_hot_backs_off_to_8s_cap() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;
        reset_fake_clock(0);
        realm.vm_mut().jit_clock_fn = fake_clock_now_ms;

        realm.eval("globalThis.__allHot = [];")?;
        for i in 0..300 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) > max_bytes.saturating_mul(3) {
                break;
            }
            let name = format!("allHot_{i}");
            let src = format!(
                "{}\nglobalThis.__allHot.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, i)
            );
            let _ = realm.eval(&src)?;
        }
        assert!(compiled_fn_count(realm.vm()) > 0);

        let full_gc_before = realm.vm().heap.full_gc_runs();
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_ran_for_full_gc = Some(full_gc_before);
        realm.vm_mut().code_reclaim_due = false;
        realm.vm_mut().last_code_reclaim_ms = 0;
        realm.vm_mut().code_reclaim_wait_ms = crate::vm::state::CODE_RECLAIM_INITIAL_WAIT_MS;
        realm.vm_mut().stats.jit_compiles_skipped_no_room = 0;
        realm.vm_mut().code_full_poll_ticks = 0;
        let evicted_before = realm.vm().stats.jit_code_evicted_fns;

        let expected_waits = [500_u64, 1_000, 2_000, 4_000, 8_000, 8_000];
        for &wait_ms in &expected_waits {
            // Mark every compiled entry hot so nothing is evicted.
            for entry in realm.vm_mut().jit_table.iter_mut().flatten() {
                if entry.compiled.is_some() {
                    entry.used = true;
                }
            }
            for entry in realm.vm_mut().osr_unboxed_cache.values_mut() {
                if entry.compiled.is_some() {
                    entry.used = true;
                }
            }
            for entry in realm.vm_mut().osr_boxed_cache.values_mut() {
                if entry.compiled.is_some() {
                    entry.used = true;
                }
            }

            assert_eq!(realm.vm().code_reclaim_wait_ms, wait_ms);
            let base_ms = realm.vm().last_code_reclaim_ms;

            // Just before wait expires, 4,096 refusals must not schedule a clean-up.
            set_fake_clock(base_ms + wait_ms - 1);
            for _ in 0..4_096 {
                assert!(!realm.vm_mut().check_jit_code_room(1024));
            }
            assert!(!realm.vm().code_reclaim_due);

            // At the wait boundary, 4,096 refusals schedule a timer clean-up.
            set_fake_clock(base_ms + wait_ms);
            for _ in 0..4_096 {
                assert!(!realm.vm_mut().check_jit_code_room(1024));
            }
            assert!(realm.vm().code_reclaim_due);

            realm.vm_mut().gc_safepoint()?;
            assert!(!realm.vm().code_reclaim_due);
            assert!(realm.vm().code_cache_full);
        }

        assert_eq!(realm.vm().code_reclaim_wait_ms, 8_000);
        assert_eq!(realm.vm().stats.jit_code_evicted_fns, evicted_before);
        assert_eq!(realm.vm().heap.full_gc_runs(), full_gc_before);
        Ok(())
    }

    #[test]
    fn timer_reclaim_does_not_change_full_gc_runs() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;
        reset_fake_clock(0);
        realm.vm_mut().jit_clock_fn = fake_clock_now_ms;

        fill_until_full(realm.vm_mut(), "noGcFill", 400)?;
        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        let full_gc_before = realm.vm().heap.full_gc_runs();
        let cleanups_before = realm.vm().stats.jit_code_cleanups;

        realm.vm_mut().code_cache_full = true;
        realm.vm_mut().code_reclaim_due = false;
        realm.vm_mut().stats.jit_compiles_skipped_no_room = 0;
        realm.vm_mut().code_full_poll_ticks = 0;
        set_fake_clock(realm.vm().last_code_reclaim_ms + 1_000);
        for _ in 0..4_096 {
            assert!(!realm.vm_mut().check_jit_code_room(1024));
        }
        assert!(realm.vm().code_reclaim_due);

        realm.vm_mut().gc_safepoint()?;

        assert_eq!(realm.vm().stats.jit_code_cleanups, cleanups_before + 1);
        assert_eq!(realm.vm().heap.full_gc_runs(), full_gc_before);
        Ok(())
    }

    #[test]
    fn timer_reclaim_while_jit_on_stack_defers_release() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;
        reset_fake_clock(0);
        realm.vm_mut().jit_clock_fn = fake_clock_now_ms;

        let saw_active = Rc::new(Cell::new(false));
        let full_gc_delta = Rc::new(Cell::new(0_u64));
        let active_ref = Rc::clone(&saw_active);
        let gc_ref = Rc::clone(&full_gc_delta);

        realm.register_host_fn(
            "__timerReclaimNow",
            Box::new(move |vm, _args| {
                if vm.jit_code_active() {
                    active_ref.set(true);
                }
                let gc_before = vm.heap.full_gc_runs();
                vm.code_cache_full = true;
                vm.code_reclaim_ran_for_full_gc = Some(gc_before);
                vm.code_reclaim_due = true;
                vm.gc_safepoint()?;
                gc_ref.set(vm.heap.full_gc_runs().saturating_sub(gc_before));
                Ok(JsValue::undefined())
            }),
        )?;

        let src = r#"
            function activeTarget(n, fire) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    s = (s + i) | 0;
                    if (fire && i === n - 1) __timerReclaimNow();
                }
                return s;
            }
            for (let i = 0; i < 8; i++) activeTarget(10, false);
            activeTarget(500, true);
        "#;
        // Fill enough cold code above 3/4 so the timer clean-up retires compiled code while active.
        realm.eval("globalThis.__deferCold = [];")?;
        for i in 0..300 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) > max_bytes.saturating_mul(3) {
                break;
            }
            let name = format!("deferCold_{i}");
            let fill_src = format!(
                "{}\nglobalThis.__deferCold.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, 2000 + i)
            );
            let _ = realm.eval(&fill_src)?;
        }

        // First clean-up clears `used = false` so cold entries are eligible for timer eviction.
        realm.vm_mut().code_reclaim_ran_for_full_gc = None;
        realm.vm_mut().reclaim_code();

        let res = realm.eval(src)?;
        let expected = (0_i64..500).sum::<i64>() as f64;
        assert_eq!(res.as_number(), Some(expected));
        assert!(
            saw_active.get(),
            "expected timer clean-up to run while jit_code_active() was true"
        );
        assert_eq!(full_gc_delta.get(), 0);
        assert!(!realm.vm().jit_code_active());

        realm.vm_mut().clear_retired_jit_if_idle();
        assert!(realm.vm().jit_retired_code.is_empty());
        if !realm.vm().code_cache_full {
            assert_eq!(
                realm.vm().code_reclaim_wait_ms,
                crate::vm::state::CODE_RECLAIM_INITIAL_WAIT_MS
            );
        }
        Ok(())
    }

    #[test]
    fn no_refused_compile_never_reads_clock() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(16 * 1024 * 1024))?;
        reset_fake_clock(1_234);
        realm.vm_mut().jit_clock_fn = fake_clock_now_ms;

        let src = r#"
            function roomy(x) {
                let s = x;
                for (let i = 0; i < 8; i++) s = (s + i * 3) | 0;
                return s;
            }
            let total = 0;
            for (let i = 0; i < 50; i++) total += roomy(i);
            total;
        "#;
        let _ = realm.eval(src)?;

        assert_eq!(realm.vm().stats.jit_compiles_skipped_no_room, 0);
        assert_eq!(
            fake_clock_reads(),
            0,
            "clock must never be read when no compile is refused"
        );
        Ok(())
    }

    #[test]
    fn post_gc_reclaim_above_three_quarters_does_not_run_second_full_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(small_cache_cfg(512 * 1024))?;
        realm.eval("globalThis.__hotKeep = [];")?;
        for i in 0..300 {
            let max_bytes = realm.vm().code_arena.max_bytes();
            let alloc = realm.vm().code_arena.allocated_bytes();
            if realm.vm().code_cache_full || alloc.saturating_mul(4) >= max_bytes.saturating_mul(3)
            {
                break;
            }
            let name = format!("hotKeep_{i}");
            let src = format!(
                "{}\nglobalThis.__hotKeep.push({name});\nfor (let r = 0; r < 6; r++) {{ {name}(r); }}",
                define_hot_fn_src(&name, 3000 + i)
            );
            let _ = realm.eval(&src)?;
        }
        let max_bytes = realm.vm().code_arena.max_bytes();
        let alloc = realm.vm().code_arena.allocated_bytes();
        assert!(
            alloc.saturating_mul(4) >= max_bytes.saturating_mul(3),
            "expected cache at or above 3/4 before test GC"
        );

        // Mark all compiled entries hot so clean-up releases nothing.
        for entry in realm.vm_mut().jit_table.iter_mut().flatten() {
            if entry.compiled.is_some() {
                entry.used = true;
            }
        }
        realm.vm_mut().code_cache_full = false;
        realm.vm_mut().code_reclaim_first_full_pending = false;
        realm.vm_mut().code_reclaim_due = false;
        realm.vm_mut().code_reclaim_ran_for_full_gc = Some(realm.vm().heap.full_gc_runs());

        let full_gc_before = realm.vm().heap.full_gc_runs();
        let cleanups_before = realm.vm().stats.jit_code_cleanups;

        // One normal full GC followed by a safepoint should trigger exactly one clean-up
        // without causing a second full GC.
        realm.vm_mut().collect_garbage();
        realm.vm_mut().gc_safepoint()?;

        assert_eq!(realm.vm().heap.full_gc_runs(), full_gc_before + 1);
        assert_eq!(realm.vm().stats.jit_code_cleanups, cleanups_before + 1);
        assert_eq!(
            realm.vm().code_reclaim_ran_for_full_gc,
            Some(full_gc_before + 1)
        );
        Ok(())
    }

    #[test]
    fn largest_optimized_fns_reports_sorted_cranelift_entries() -> EcmaResult<()> {
        let cfg = VmConfig {
            sync_jit: true,
            baseline_threshold: u32::MAX,
            hot_threshold: 4,
            jit_loop_free_threshold: 4,
            ..VmConfig::default()
        };
        let mut realm = crate::Realm::with_config(cfg)?;
        let src = r#"
            function small(x) {
                let s = x;
                for (let i = 0; i < 4; i++) s = (s + i) | 0;
                return s;
            }
            function bigger(x) {
                let s = x;
                for (let i = 0; i < 8; i++) {
                    s = (s + i * 3) | 0;
                    s = (s ^ (i + 1)) | 0;
                    s = (s + (x & 7)) | 0;
                    s = (s - (i & 3)) | 0;
                }
                return s;
            }
            let acc = 0;
            for (let i = 0; i < 40; i++) {
                acc += small(i);
                acc += bigger(i);
            }
            acc;
        "#;
        let _ = realm.eval(src)?;

        let top = realm.largest_optimized_fns(5);
        assert!(
            !top.is_empty(),
            "expected at least one Cranelift-compiled function"
        );
        for info in &top {
            assert!(info.code_bytes > 0, "expected code_bytes > 0 for {info:?}");
            assert!(info.ops > 0, "expected ops > 0 for {info:?}");
            assert!(info.bytes_per_op() > 0.0);
        }
        for pair in top.windows(2) {
            assert!(
                pair[0].code_bytes >= pair[1].code_bytes,
                "expected descending code_bytes order: {top:?}"
            );
        }
        assert!(realm.stats().jit_cranelift_compile_ns > 0);
        Ok(())
    }

    #[test]
    fn sync_jit_unsupported_function_fails_at_most_once() -> EcmaResult<()> {
        let cfg = VmConfig {
            sync_jit: true,
            baseline_threshold: u32::MAX,
            hot_threshold: 4,
            jit_loop_free_threshold: 4,
            ..VmConfig::default()
        };
        let mut realm = crate::Realm::with_config(cfg)?;
        let src = r#"
            function g(x) { return x; }
            function unsupported(x) {
                let s = x;
                for (let i = 0; i < 4; i++) {
                    s = g(s);
                }
                with ({ a: 1 }) {
                    s += a;
                }
                return s;
            }
            let acc = 0;
            for (let i = 0; i < 1000; i++) {
                acc += unsupported(i);
            }
            acc;
        "#;
        let _ = realm.eval(src)?;
        let failures_after_first = realm.stats().jit_compile_failures;
        assert!(
            failures_after_first <= 2,
            "expected at most 2 compile failures (whole-fn + OSR) for unsupported fn, got {failures_after_first}"
        );
        let _ = realm.eval("for (let i = 0; i < 1000; i++) { acc += unsupported(i); } acc;")?;
        assert_eq!(
            realm.stats().jit_compile_failures,
            failures_after_first,
            "unsupported fn must not retry compilation on subsequent calls"
        );

        // Also verify that a tier-up failure on an existing JitTableEntry with
        // compiled.is_some() sets optimized = true and max_recompiles so
        // repeated maybe_compile_native_jit calls never retry.
        let Some(pid) = realm
            .vm()
            .protos
            .iter()
            .position(|p| p.name.as_deref() == Some("unsupported"))
        else {
            return Err(EcmaError::TypeError("missing unsupported proto".into()));
        };
        let existing = realm.vm().jit_table.get(pid).and_then(Option::as_ref);
        let baseline_fn = {
            let mut realm2 = crate::Realm::with_config(VmConfig {
                sync_jit: true,
                baseline_threshold: u32::MAX,
                hot_threshold: 4,
                jit_loop_free_threshold: 4,
                ..VmConfig::default()
            })?;
            let _ = realm2.eval(
                "function ok(x) { let s = x; for (let i = 0; i < 2; i++) s += i; return s; } for (let i = 0; i < 20; i++) ok(i);",
            )?;
            let Some(ok_pid) = realm2
                .vm()
                .protos
                .iter()
                .position(|p| p.name.as_deref() == Some("ok"))
            else {
                return Err(EcmaError::TypeError("missing ok proto".into()));
            };
            realm2.vm().jit_table[ok_pid]
                .as_ref()
                .and_then(|e| e.compiled.clone())
        };
        assert!(existing.is_none_or(|e| e.compiled.is_none() && e.disabled));
        if let Some(dummy_fn) = baseline_fn {
            let vm = realm.vm_mut();
            if vm.jit_table.len() <= pid {
                vm.jit_table.resize_with(pid + 1, || None);
            }
            vm.jit_table[pid] = Some(JitTableEntry {
                compiled: Some(dummy_fn),
                tier: JitCodeTier::CraneliftFast,
                deopt_count: 0,
                disabled: false,
                compiled_ic_epoch: vm.protos[pid].ic_epoch,
                recompile_count: 0,
                optimized: false,
                fast_execs: 1_000_000,
                bg_pending: false,
                bg_cancel: None,
                eviction_count: 0,
                used: true,
                last_used_epoch: vm.code_age_epoch,
                evicted_in_cleanup_epoch: None,
                no_room_cleanup_epoch: None,
                baseline_unsupported: false,
                deopted_pcs: crate::fxhash::FxHashSet::default(),
                index_feedback: crate::fxhash::FxHashMap::default(),
                opt_disabled: false,
                opt_deopt_count: 0,
            });
            let before = vm.stats.jit_compile_failures;
            for _ in 0..1000 {
                vm.maybe_compile_native_jit(pid as u32);
            }
            assert_eq!(
                vm.stats.jit_compile_failures,
                before + 1,
                "tier-up failure must not retry on subsequent calls"
            );
            let Some(entry) = vm.jit_table[pid].as_ref() else {
                return Err(EcmaError::TypeError("missing jit_table entry".into()));
            };
            assert!(entry.optimized);
            assert!(entry.recompile_count >= MAX_JIT_RECOMPILES);
        }
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn bg_compile_cell_changed_requeues_once_without_marking_optimized() -> EcmaResult<()> {
        let mut realm = crate::runtime::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            hot_threshold: 16,
            ..Default::default()
        })?;
        realm.eval(
            "function target(x) { let s = 0; for (let i = 0; i < 4; i++) s += x + i; return s; }",
        )?;
        let pid = realm
            .vm()
            .protos
            .iter()
            .position(|p| p.name.as_deref() == Some("target"))
            .ok_or_else(|| EcmaError::TypeError("missing target proto".into()))?;
        let proto_gen = realm.vm().proto_gen(pid as u32);
        let kind = crate::jit::bg::BgJobKind::WholeFn {
            proto_id: pid as u32,
        };
        let key = (kind.clone(), true, proto_gen);
        let vm = realm.vm_mut();
        if vm.jit_table.len() <= pid {
            vm.jit_table.resize_with(pid + 1, || None);
        }
        vm.jit_table[pid] = Some(JitTableEntry {
            compiled: None,
            tier: JitCodeTier::Baseline,
            deopt_count: 0,
            disabled: false,
            compiled_ic_epoch: 0,
            recompile_count: 0,
            optimized: false,
            fast_execs: 0,
            bg_pending: true,
            bg_cancel: None,
            eviction_count: 0,
            used: true,
            last_used_epoch: 0,
            evicted_in_cleanup_epoch: None,
            no_room_cleanup_epoch: None,
            baseline_unsupported: false,
            deopted_pcs: crate::fxhash::FxHashSet::default(),
            index_feedback: crate::fxhash::FxHashMap::default(),
            opt_disabled: false,
            opt_deopt_count: 0,
        });
        vm.pending_bg_jobs.insert(key.clone());
        vm.bg_pending_estimates.insert(key.clone(), 1024);
        vm.bg_pending_estimated_bytes = 1024;
        vm.bg_in_flight = 1;

        let cell = std::sync::Arc::new(crate::vm::ValidityCell::new(std::sync::Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        )));
        let guard = crate::vm::ValidityCellGuard::capture(std::sync::Arc::clone(&cell));
        cell.bump();

        // First stale-cell result must discard, NOT mark optimized, and requeue once.
        let res1 = crate::jit::bg::BgCompileResult {
            kind: kind.clone(),
            optimize: true,
            proto_gen,
            ic_epoch: 0,
            object_proto_clean: vm.is_virtual_alloc_proto_clean(),
            main_live_proto_ics_base: 0,
            callee_live_bases: Vec::new(),
            compiled: None,
            fast_code_bytes: None,
            embedded_proto_ids: Vec::new(),
            validity_cells: vec![guard.clone()],
            compile_ns: 0,
            evicted: false,
            requeued: false,
            job_id: 0,
            inline_stats: crate::jit::cranelift::InlineCompileStats::default(),
            call_sites: Vec::new(),
            fast_call_sites: Vec::new(),
            inline_call_chains: Vec::new(),
            panicked: false,
        };
        vm.bg_completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(res1);
        vm.bg_has_completed.store(true, Ordering::Release);
        vm.drain_bg_compilations();

        assert_eq!(vm.stats.jit_bg_discard_cell_changed, 1);
        assert_eq!(vm.stats.jit_bg_discarded, 1);
        assert!(
            vm.jit_table[pid].as_ref().is_some_and(|e| !e.optimized),
            "cell_changed discard must not mark function optimized"
        );
        assert!(
            vm.pending_bg_jobs.contains(&key),
            "first cell_changed discard must requeue once"
        );

        // Lower-tier enqueue while Tier-2 is pending must be skipped.
        vm.enqueue_bg_compile(kind.clone(), 0, false, Vec::new());
        assert!(
            !vm.pending_bg_jobs
                .contains(&(kind.clone(), false, proto_gen)),
            "must not enqueue Tier-1 while Tier-2 is pending"
        );

        // Second stale-cell result (already requeued) must discard without requeueing again.
        let res2 = crate::jit::bg::BgCompileResult {
            kind: kind.clone(),
            optimize: true,
            proto_gen,
            ic_epoch: 0,
            object_proto_clean: vm.is_virtual_alloc_proto_clean(),
            main_live_proto_ics_base: 0,
            callee_live_bases: Vec::new(),
            compiled: None,
            fast_code_bytes: None,
            embedded_proto_ids: Vec::new(),
            validity_cells: vec![guard],
            compile_ns: 0,
            evicted: false,
            requeued: true,
            job_id: 0,
            inline_stats: crate::jit::cranelift::InlineCompileStats::default(),
            call_sites: Vec::new(),
            fast_call_sites: Vec::new(),
            inline_call_chains: Vec::new(),
            panicked: false,
        };
        // The requeued job runs on a real worker. Detach its queue so only `res2` is drained.
        vm.bg_completed = std::sync::Arc::default();
        vm.bg_completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(res2);
        vm.bg_has_completed.store(true, Ordering::Release);
        vm.drain_bg_compilations();

        assert_eq!(vm.stats.jit_bg_discard_cell_changed, 2);
        assert_eq!(vm.stats.jit_bg_discarded, 2);
        assert!(
            vm.jit_table[pid].as_ref().is_some_and(|e| !e.optimized),
            "repeated cell_changed discard must still not mark function optimized"
        );
        assert!(
            !vm.pending_bg_jobs.contains(&key),
            "requeued cell_changed discard must not requeue a second time"
        );
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn bg_compile_object_proto_dirty_discards_stale_result() -> EcmaResult<()> {
        let mut realm = crate::runtime::Realm::with_config(crate::vm::VmConfig {
            sync_jit: false,
            hot_threshold: 16,
            ..Default::default()
        })?;
        realm.eval(
            "function target(x) { let s = 0; for (let i = 0; i < 4; i++) s += x + i; return s; }",
        )?;
        assert!(
            realm.vm().is_virtual_alloc_proto_clean(),
            "Object.prototype must start clean for virtual allocation"
        );
        let pid = realm
            .vm()
            .protos
            .iter()
            .position(|p| p.name.as_deref() == Some("target"))
            .ok_or_else(|| EcmaError::TypeError("missing target proto".into()))?;
        let proto_gen = realm.vm().proto_gen(pid as u32);
        let kind = crate::jit::bg::BgJobKind::WholeFn {
            proto_id: pid as u32,
        };
        let key = (kind.clone(), true, proto_gen);

        // Mutate Object.prototype with an accessor after snapshotting `object_proto_clean: true`.
        realm.eval(
            "Object.defineProperty(Object.prototype, '__plan35_dirty', { get() { return 1; }, configurable: true });",
        )?;
        assert!(
            !realm.vm().is_virtual_alloc_proto_clean(),
            "defining an accessor on Object.prototype must mark it dirty"
        );

        let vm = realm.vm_mut();
        if vm.jit_table.len() <= pid {
            vm.jit_table.resize_with(pid + 1, || None);
        }
        vm.jit_table[pid] = Some(JitTableEntry {
            compiled: None,
            tier: JitCodeTier::Baseline,
            deopt_count: 0,
            disabled: false,
            compiled_ic_epoch: 0,
            recompile_count: 0,
            optimized: false,
            fast_execs: 0,
            bg_pending: true,
            bg_cancel: None,
            eviction_count: 0,
            used: true,
            last_used_epoch: 0,
            evicted_in_cleanup_epoch: None,
            no_room_cleanup_epoch: None,
            baseline_unsupported: false,
            deopted_pcs: crate::fxhash::FxHashSet::default(),
            index_feedback: crate::fxhash::FxHashMap::default(),
            opt_disabled: false,
            opt_deopt_count: 0,
        });
        vm.pending_bg_jobs.insert(key.clone());
        vm.bg_pending_estimates.insert(key.clone(), 1024);
        vm.bg_pending_estimated_bytes = 1024;
        vm.bg_in_flight = 1;

        let stale = crate::jit::bg::BgCompileResult {
            kind,
            optimize: true,
            proto_gen,
            ic_epoch: 0,
            object_proto_clean: true,
            main_live_proto_ics_base: 0,
            callee_live_bases: Vec::new(),
            compiled: None,
            fast_code_bytes: None,
            embedded_proto_ids: Vec::new(),
            validity_cells: Vec::new(),
            compile_ns: 0,
            evicted: false,
            requeued: true,
            job_id: 0,
            inline_stats: crate::jit::cranelift::InlineCompileStats::default(),
            call_sites: Vec::new(),
            fast_call_sites: Vec::new(),
            inline_call_chains: Vec::new(),
            panicked: false,
        };
        vm.bg_completed = std::sync::Arc::default();
        vm.bg_completed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(stale);
        vm.bg_has_completed.store(true, Ordering::Release);
        vm.drain_bg_compilations();

        assert_eq!(vm.stats.jit_bg_discard_cell_changed, 1);
        assert_eq!(vm.stats.jit_bg_discarded, 1);
        assert!(
            vm.jit_table[pid]
                .as_ref()
                .is_some_and(|e| !e.optimized && e.compiled.is_none()),
            "stale object_proto_clean result must not be installed or mark optimized"
        );
        assert!(
            !vm.pending_bg_jobs.contains(&key),
            "requeued stale result must not requeue again"
        );
        Ok(())
    }
}
