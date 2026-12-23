//! [`GcHost`] implementation bridging [`crate::gc::Gc`] to [`SideTables`] and VM roots.
//!
//! Zero `unsafe`.

use super::arena_store::{
    CTX_SLOTS_OFFSET, KIND_SLOTS, OBJ_INLINE_OFFSET, OBJ_SLOT_LEN_OFFSET, PAYLOAD_INDEX_OFFSET,
    SLOTS_DATA_OFFSET, SLOTS_LEN_OFFSET, SideTables, heap_kind_from_u8,
};
use super::fn_cell;
use super::{
    INLINE_PROP_SLOTS, IteratorSource, JsString, NativeGcTables, PromiseReaction, PromiseState,
    WEAK_MAP_ENTRY_BYTES, WEAK_SET_ENTRY_BYTES,
};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::gc::header::{word0_shape, word1_proto, word1_storage};
use crate::gc::{Arena, CellFlags, Collection, GcHost, Tracer, WeakSweep, WeakView};
use crate::property::PropertyKind;
use crate::value::{Handle, HeapKind, JsValue};

/// Estimated byte footprint charged per `FinalizationRegistry` entry.
const FINALIZATION_ENTRY_BYTES: usize = 24;

/// Host adapter passed to [`crate::gc::Gc::collect_minor`] and
/// [`crate::gc::Gc::collect_full`].
pub struct HeapGcHost<'a> {
    /// Side-table payloads and sparse per-handle metadata.
    pub tables: &'a mut SideTables,
    /// Explicit VM root values (globals, frames, saved roots, microtasks, cached protos).
    pub roots: &'a [JsValue],
    /// VM-owned own-property bags attached to arrays and built-in instances.
    pub array_props: &'a FxHashMap<Handle, crate::vm::ArrayPropBag>,
    /// Borrowed VM-owned native callable and async continuation tables.
    pub native_tables: &'a NativeGcTables<'a>,
    /// Set of `PromiseReaction::Await` continuation IDs discovered live during this GC.
    pub live_continuations: &'a mut FxHashSet<u64>,
    /// `(callback, held_value)` jobs collected during [`GcHost::sweep_weak`].
    pub pending_finalizations: Vec<(JsValue, JsValue)>,
    /// Estimated bytes reclaimed from dead weak entries during [`GcHost::sweep_weak`].
    pub weak_reclaimed_bytes: usize,
    extra_roots: Option<&'a mut dyn FnMut(&[u32], &[u32], &mut Vec<Handle>, &FxHashSet<u64>)>,
    extra_roots_started: bool,
    live_fn_protos: Vec<u32>,
    live_native_ids: Vec<u32>,
    weak_maps: Vec<u32>,
    weak_sets: Vec<u32>,
    weak_refs: Vec<u32>,
    finalizers: Vec<u32>,
    processed_wms: usize,
    pending_ephemerons: FxHashMap<u32, Vec<u32>>,
}

impl<'a> HeapGcHost<'a> {
    /// Creates a new GC host adapter for one collection cycle.
    pub fn new(
        tables: &'a mut SideTables,
        roots: &'a [JsValue],
        array_props: &'a FxHashMap<Handle, crate::vm::ArrayPropBag>,
        native_tables: &'a NativeGcTables<'a>,
        live_continuations: &'a mut FxHashSet<u64>,
    ) -> Self {
        Self {
            tables,
            roots,
            array_props,
            native_tables,
            live_continuations,
            pending_finalizations: Vec::new(),
            weak_reclaimed_bytes: 0,
            extra_roots: None,
            extra_roots_started: false,
            live_fn_protos: Vec::new(),
            live_native_ids: Vec::new(),
            weak_maps: Vec::new(),
            weak_sets: Vec::new(),
            weak_refs: Vec::new(),
            finalizers: Vec::new(),
            processed_wms: 0,
            pending_ephemerons: FxHashMap::default(),
        }
    }

    /// Attaches a post-mark callback invoked before ephemeron convergence and weak sweeping.
    pub fn with_extra_roots(
        mut self,
        hook: &'a mut dyn FnMut(&[u32], &[u32], &mut Vec<Handle>, &FxHashSet<u64>),
    ) -> Self {
        self.extra_roots = Some(hook);
        self
    }

    #[inline]
    fn supports_array_props(kind: HeapKind) -> bool {
        matches!(
            kind,
            HeapKind::Array
                | HeapKind::Promise
                | HeapKind::RegExp
                | HeapKind::TypedArray
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::WeakMap
                | HeapKind::WeakSet
                | HeapKind::ArrayBuffer
                | HeapKind::SharedArrayBuffer
                | HeapKind::DataView
                | HeapKind::WeakRef
                | HeapKind::FinalizationRegistry
                | HeapKind::Generator
                | HeapKind::Iterator
        )
    }

    #[inline]
    fn trace_js_value(tracer: &mut Tracer<'_>, val: JsValue) {
        if let Some(h) = val.as_handle() {
            tracer.edge(h.index());
        }
    }

    #[inline]
    fn trace_handle(tracer: &mut Tracer<'_>, handle: Handle) {
        tracer.edge(handle.index());
    }

    fn trace_array_props(&self, kind: HeapKind, cell: u32, tracer: &mut Tracer<'_>) {
        if !self.array_props.is_empty()
            && Self::supports_array_props(kind)
            && let Some(&crate::vm::ArrayPropBag::Obj(bag)) =
                self.array_props.get(&Handle::new(kind, cell))
        {
            tracer.edge(bag.index());
        }
    }

    fn trace_native_fn(&mut self, cell: u32, payload_idx: u32, tracer: &mut Tracer<'_>) {
        if !self.tables.native_fn_roots.is_empty()
            && let Some(roots) = self.tables.native_fn_roots.get(&cell)
        {
            for &v in roots {
                Self::trace_js_value(tracer, v);
            }
        }
        let Some(&id) = self.tables.native_fns.get(payload_idx) else {
            return;
        };
        if self.extra_roots.is_some() {
            self.live_native_ids.push(id.0);
        }
        match self.native_tables.natives.get(id.0 as usize) {
            Some(
                crate::vm::NativeCallable::HostCtor { prototype, .. }
                | crate::vm::NativeCallable::BuiltinCtor { prototype, .. },
            ) => {
                Self::trace_handle(tracer, *prototype);
            }
            Some(crate::vm::NativeCallable::Bound {
                target,
                this_arg,
                bound_args,
            }) => {
                Self::trace_js_value(tracer, *target);
                Self::trace_js_value(tracer, *this_arg);
                for &v in bound_args {
                    Self::trace_js_value(tracer, v);
                }
            }
            Some(
                crate::vm::NativeCallable::PromiseResolve { promise, .. }
                | crate::vm::NativeCallable::PromiseReject { promise, .. },
            ) => {
                Self::trace_handle(tracer, *promise);
            }
            Some(crate::vm::NativeCallable::PromiseAllFulfill {
                cap_promise,
                results_arr,
                ..
            }) => {
                Self::trace_handle(tracer, *cap_promise);
                Self::trace_handle(tracer, *results_arr);
            }
            Some(crate::vm::NativeCallable::PromiseAllReject { cap_promise }) => {
                Self::trace_handle(tracer, *cap_promise);
            }
            _ => {}
        }
        if let Some(&bag) = self.native_tables.native_props.get(&id.0) {
            Self::trace_handle(tracer, bag);
        }
        if let Some(&proto) = self.native_tables.native_protos.get(&id.0) {
            Self::trace_handle(tracer, proto);
        }
    }

    fn trace_promise(&mut self, payload_idx: u32, tracer: &mut Tracer<'_>) {
        let Some(p) = self.tables.promises.get(payload_idx) else {
            return;
        };
        match p.state {
            PromiseState::Pending => {}
            PromiseState::Fulfilled(v) | PromiseState::Rejected(v) => {
                Self::trace_js_value(tracer, v);
            }
        }
        for r in &p.reactions {
            match r {
                PromiseReaction::Then {
                    result_promise,
                    on_fulfilled,
                    on_rejected,
                } => {
                    Self::trace_handle(tracer, *result_promise);
                    if let Some(v) = on_fulfilled {
                        Self::trace_js_value(tracer, *v);
                    }
                    if let Some(v) = on_rejected {
                        Self::trace_js_value(tracer, *v);
                    }
                }
                PromiseReaction::AsyncGen {
                    result,
                    generator,
                    job,
                } => {
                    if let Some(result) = result {
                        Self::trace_handle(tracer, *result);
                    }
                    Self::trace_handle(tracer, *generator);
                    if let Some(target) = job.target() {
                        Self::trace_handle(tracer, target);
                    }
                }
                PromiseReaction::Forward { promise } => {
                    Self::trace_handle(tracer, *promise);
                }
                PromiseReaction::AllElement {
                    cap_promise,
                    results,
                    ..
                } => {
                    Self::trace_handle(tracer, *cap_promise);
                    Self::trace_handle(tracer, *results);
                }
                PromiseReaction::Await { continuation_id } => {
                    if self.live_continuations.insert(*continuation_id)
                        && let Some(cont) =
                            self.native_tables.async_continuations.get(continuation_id)
                    {
                        Self::trace_handle(tracer, cont.result_promise);
                        if let Some(gen_h) = cont.generator {
                            Self::trace_handle(tracer, gen_h);
                        }
                        let extras = cont.frame.extras_or_default();
                        for &v in cont.regs.iter().chain(extras.with_stack.iter()).chain([
                            &cont.frame.frame.this_val,
                            &cont.frame.frame.callee,
                            &extras.new_target,
                        ]) {
                            Self::trace_js_value(tracer, v);
                        }
                        for (_, _, exc) in &extras.pending_throws {
                            if let Some(v) = exc {
                                Self::trace_js_value(tracer, *v);
                            }
                        }
                        if let Some(ctx) = cont.frame.frame.context() {
                            Self::trace_handle(tracer, ctx);
                        }
                        for h in &extras.try_stack {
                            if let Some(ctx) = h.context {
                                Self::trace_handle(tracer, ctx);
                            }
                        }
                    }
                }
            }
        }
    }

    fn trace_object_sparse(&self, cell: u32, tracer: &mut Tracer<'_>) {
        if !self.tables.accessors.is_empty()
            && let Some(pairs) = self.tables.accessors.get(&cell)
        {
            for pair in pairs.values() {
                if let Some(g) = pair.getter {
                    Self::trace_js_value(tracer, g);
                }
                if let Some(s) = pair.setter {
                    Self::trace_js_value(tracer, s);
                }
            }
        }
        if !self.tables.dict_props.is_empty()
            && let Some(dict) = self.tables.dict_props.get(&cell)
        {
            for (_, val, desc_opt) in &dict.entries {
                Self::trace_js_value(tracer, *val);
                if let Some(desc) = desc_opt
                    && let PropertyKind::Accessor { getter, setter } = desc.kind
                {
                    if let Some(g) = getter {
                        Self::trace_js_value(tracer, g);
                    }
                    if let Some(s) = setter {
                        Self::trace_js_value(tracer, s);
                    }
                }
            }
        }
        if !self.tables.host_data.is_empty()
            && let Some(host_data) = self.tables.host_data.get(&cell)
        {
            host_data.trace(&mut |val| Self::trace_js_value(tracer, val));
        }
    }
}

impl GcHost for HeapGcHost<'_> {
    fn trace_roots(&mut self, _arena: &Arena, tracer: &mut Tracer<'_>) {
        for &root in self.roots {
            Self::trace_js_value(tracer, root);
        }
    }

    fn trace_cell(&mut self, arena: &Arena, cell: u32, kind: u8, tracer: &mut Tracer<'_>) {
        if kind == KIND_SLOTS {
            let len = arena.read(cell, SLOTS_LEN_OFFSET) as u32;
            tracer.values(arena, cell, SLOTS_DATA_OFFSET, len);
            return;
        }

        let Some(hk) = heap_kind_from_u8(kind) else {
            return;
        };

        let word1 = arena.read(cell, 1);
        let proto = word1_proto(word1);
        let storage = word1_storage(word1);

        match hk {
            HeapKind::Object => {
                tracer.edge(proto);
                tracer.edge(storage);
                let slot_len = arena.read(cell, OBJ_SLOT_LEN_OFFSET) as u32;
                let inline_count = slot_len.min(INLINE_PROP_SLOTS as u32);
                tracer.values(arena, cell, OBJ_INLINE_OFFSET, inline_count);
                self.trace_object_sparse(cell, tracer);
            }
            HeapKind::Context => {
                // Header `proto` holds the parent context handle; `storage` holds slot count.
                tracer.edge(proto);
                tracer.values(arena, cell, CTX_SLOTS_OFFSET, storage);
            }
            HeapKind::Array => {
                // Header `storage` holds the inline array length (not a cell handle).
                tracer.edge(proto);
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(elems) = self.tables.arrays.get(payload_idx) {
                    for &v in elems {
                        Self::trace_js_value(tracer, v);
                    }
                }
                if let Some(m) = self.native_tables.regexp_match_slots.get(&cell).copied() {
                    Self::trace_js_value(tracer, m.input);
                    Self::trace_js_value(tracer, m.groups);
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::Function => {
                if self.extra_roots.is_some() && tracer.collection() == Collection::Full {
                    self.live_fn_protos.push(word0_shape(arena.read(cell, 0)));
                }
                fn_cell::trace(arena, self.tables, cell, tracer);
            }
            HeapKind::String => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(JsString::Cons { left, right, .. }) =
                    self.tables.strings.get(payload_idx)
                {
                    Self::trace_handle(tracer, *left);
                    Self::trace_handle(tracer, *right);
                }
            }
            HeapKind::Symbol
            | HeapKind::BigInt
            | HeapKind::RegExp
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer => {
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::NativeFn => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                self.trace_native_fn(cell, payload_idx, tracer);
            }
            HeapKind::Promise => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                self.trace_promise(payload_idx, tracer);
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::Map => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(m) = self.tables.maps.get(payload_idx) {
                    for &(k, v) in m.entries.iter() {
                        Self::trace_js_value(tracer, k);
                        Self::trace_js_value(tracer, v);
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::Set => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(s) = self.tables.sets.get(payload_idx) {
                    for &v in s.entries.iter() {
                        Self::trace_js_value(tracer, v);
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::TypedArray => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(ta) = self.tables.typed_arrays.get(payload_idx) {
                    Self::trace_handle(tracer, ta.buffer);
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::DataView => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(dv) = self.tables.data_views.get(payload_idx) {
                    Self::trace_handle(tracer, dv.buffer);
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::Generator => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(g) = self.tables.generators.get(payload_idx) {
                    if self.extra_roots.is_some() && tracer.collection() == Collection::Full {
                        self.live_fn_protos.push(g.proto_id);
                    }
                    for &v in &g.regs {
                        Self::trace_js_value(tracer, v);
                    }
                    for (_, _, exc) in &g.pending_throws {
                        if let Some(v) = exc {
                            Self::trace_js_value(tracer, *v);
                        }
                    }
                    Self::trace_js_value(tracer, g.this_val);
                    if let Some(ctx) = g.context {
                        Self::trace_handle(tracer, ctx);
                    }
                    for (_, _, _, ctx) in &g.try_stack {
                        if let Some(ctx) = ctx {
                            Self::trace_handle(tracer, *ctx);
                        }
                    }
                    for (_, arg, out) in &g.requests {
                        Self::trace_js_value(tracer, *arg);
                        Self::trace_handle(tracer, *out);
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::Proxy => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(px) = self.tables.proxies.get(payload_idx) {
                    Self::trace_js_value(tracer, px.target);
                    Self::trace_js_value(tracer, px.handler);
                }
            }
            HeapKind::Iterator => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(it) = self.tables.iterators.get(payload_idx) {
                    match &it.source {
                        IteratorSource::Wrapped(v) => Self::trace_js_value(tracer, *v),
                        IteratorSource::Array { array, .. }
                        | IteratorSource::TypedArray { array, .. } => {
                            Self::trace_handle(tracer, *array);
                        }
                        IteratorSource::ArrayLike {
                            target, exhausted, ..
                        } => {
                            if !*exhausted {
                                Self::trace_js_value(tracer, *target);
                            }
                        }
                        IteratorSource::String { .. } => {}
                        IteratorSource::AsyncFromSync { sync, next } => {
                            Self::trace_js_value(tracer, *sync);
                            Self::trace_js_value(tracer, *next);
                        }
                        IteratorSource::Map { map, .. } => Self::trace_handle(tracer, *map),
                        IteratorSource::Set { set, .. } => Self::trace_handle(tracer, *set),
                        IteratorSource::MapOp {
                            source, callback, ..
                        }
                        | IteratorSource::FilterOp {
                            source, callback, ..
                        } => {
                            Self::trace_handle(tracer, *source);
                            Self::trace_js_value(tracer, *callback);
                        }
                        IteratorSource::TakeOp { source, .. }
                        | IteratorSource::DropOp { source, .. } => {
                            Self::trace_handle(tracer, *source);
                        }
                        IteratorSource::FlatMapOp {
                            source,
                            callback,
                            inner,
                            ..
                        } => {
                            Self::trace_handle(tracer, *source);
                            Self::trace_js_value(tracer, *callback);
                            if let Some(v) = inner {
                                Self::trace_js_value(tracer, *v);
                            }
                        }
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::WeakMap => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                match tracer.collection() {
                    Collection::Minor => {
                        if let Some(wm) = self.tables.weak_maps.get(payload_idx) {
                            for (&k, &v) in &wm.entries {
                                Self::trace_handle(tracer, k);
                                Self::trace_js_value(tracer, v);
                            }
                        }
                    }
                    Collection::Full => {
                        self.weak_maps.push(cell);
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::WeakSet => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                match tracer.collection() {
                    Collection::Minor => {
                        if let Some(ws) = self.tables.weak_sets.get(payload_idx) {
                            for &k in &ws.entries {
                                Self::trace_handle(tracer, k);
                            }
                        }
                    }
                    Collection::Full => {
                        self.weak_sets.push(cell);
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::WeakRef => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                match tracer.collection() {
                    Collection::Minor => {
                        if let Some(wr) = self.tables.weak_refs.get(payload_idx)
                            && let Some(target) = wr.target
                        {
                            Self::trace_handle(tracer, target);
                        }
                    }
                    Collection::Full => {
                        self.weak_refs.push(cell);
                    }
                }
                self.trace_array_props(hk, cell, tracer);
            }
            HeapKind::FinalizationRegistry => {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(fr) = self.tables.finalization_registries.get(payload_idx) {
                    Self::trace_js_value(tracer, fr.callback);
                    for entry in &fr.entries {
                        Self::trace_js_value(tracer, entry.held_value);
                        if tracer.collection() == Collection::Minor {
                            Self::trace_handle(tracer, entry.target);
                        }
                    }
                }
                if tracer.collection() == Collection::Full {
                    self.finalizers.push(cell);
                }
                self.trace_array_props(hk, cell, tracer);
            }
        }
    }

    fn trace_ephemerons(&mut self, weak: &WeakView<'_>, tracer: &mut Tracer<'_>) {
        if let Some(hook) = self.extra_roots.as_deref_mut()
            && (!self.extra_roots_started
                || !self.live_fn_protos.is_empty()
                || !self.live_native_ids.is_empty())
        {
            self.extra_roots_started = true;
            let mut extra = Vec::new();
            hook(
                &self.live_fn_protos,
                &self.live_native_ids,
                &mut extra,
                self.live_continuations,
            );
            self.live_fn_protos.clear();
            self.live_native_ids.clear();
            for h in extra {
                tracer.edge(h.index());
            }
        }
        // Scan newly discovered WeakMaps once and register unmarked-key values
        // in `pending_ephemerons`.
        while let Some(&wm_cell) = self.weak_maps.get(self.processed_wms) {
            self.processed_wms += 1;
            let payload_idx = weak.arena().read(wm_cell, PAYLOAD_INDEX_OFFSET) as u32;
            let Some(wm) = self.tables.weak_maps.get(payload_idx) else {
                continue;
            };
            for (&key_h, &val) in &wm.entries {
                let Some(val_h) = val.as_handle() else {
                    continue;
                };
                if weak.is_live(val_h.index()) {
                    continue;
                }
                if weak.is_live(key_h.index()) {
                    tracer.edge(val_h.index());
                } else {
                    self.pending_ephemerons
                        .entry(key_h.index())
                        .or_default()
                        .push(val_h.index());
                }
            }
        }

        // Flush any previously pending ephemerons whose keys are now live.
        let ready_keys: Vec<u32> = self
            .pending_ephemerons
            .keys()
            .copied()
            .filter(|&k| weak.is_live(k))
            .collect();
        for key in ready_keys {
            if let Some(vals) = self.pending_ephemerons.remove(&key) {
                for val_cell in vals {
                    if !weak.is_live(val_cell) {
                        tracer.edge(val_cell);
                    }
                }
            }
        }
    }

    fn sweep_weak(&mut self, weak: &mut WeakSweep<'_>) {
        for wr_cell in self.weak_refs.drain(..) {
            let payload_idx = weak.arena().read(wr_cell, PAYLOAD_INDEX_OFFSET) as u32;
            let target_dead = self
                .tables
                .weak_refs
                .get(payload_idx)
                .and_then(|wr| wr.target)
                .is_some_and(|t| !weak.is_live(t.index()));
            if target_dead && let Some(wr) = self.tables.weak_refs.get_mut(payload_idx) {
                wr.target = None;
            }
        }

        let mut reclaimed = 0usize;
        for wm_cell in self.weak_maps.drain(..) {
            let payload_idx = weak.arena().read(wm_cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(wm) = self.tables.weak_maps.get_mut(payload_idx) {
                let before_len = wm.entries.len();
                wm.entries.retain(|k, _| weak.is_live(k.index()));
                reclaimed = reclaimed.saturating_add(
                    before_len.saturating_sub(wm.entries.len()) * WEAK_MAP_ENTRY_BYTES,
                );
            }
        }

        for ws_cell in self.weak_sets.drain(..) {
            let payload_idx = weak.arena().read(ws_cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(ws) = self.tables.weak_sets.get_mut(payload_idx) {
                let before_len = ws.entries.len();
                ws.entries.retain(|k| weak.is_live(k.index()));
                reclaimed = reclaimed.saturating_add(
                    before_len.saturating_sub(ws.entries.len()) * WEAK_SET_ENTRY_BYTES,
                );
            }
        }

        for fr_cell in self.finalizers.drain(..) {
            let payload_idx = weak.arena().read(fr_cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(fr) = self.tables.finalization_registries.get_mut(payload_idx) {
                let before_len = fr.entries.len();
                let callback = fr.callback;
                let mut alive = Vec::with_capacity(fr.entries.len());
                for entry in fr.entries.drain(..) {
                    if weak.is_live(entry.target.index()) {
                        alive.push(entry);
                    } else {
                        self.pending_finalizations
                            .push((callback, entry.held_value));
                    }
                }
                fr.entries = alive;
                reclaimed = reclaimed.saturating_add(
                    before_len.saturating_sub(fr.entries.len()) * FINALIZATION_ENTRY_BYTES,
                );
            }
        }

        self.weak_reclaimed_bytes = reclaimed;
        self.processed_wms = 0;
        self.pending_ephemerons.clear();
    }

    #[inline]
    fn needs_free_callback(&self, kind: u8, flags: CellFlags) -> bool {
        self.tables.needs_release(kind, flags)
    }

    #[inline]
    fn cell_freed(&mut self, cell: u32, kind: u8, payload_word: u64) {
        if kind == KIND_SLOTS {
            return;
        }
        self.tables.free_cell(cell, kind, payload_word as u32);
    }
}
