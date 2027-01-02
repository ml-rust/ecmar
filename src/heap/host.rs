//! [`GcHost`] implementation bridging [`crate::gc::Gc`] to [`SideTables`] and VM roots.
//!
//! Zero `unsafe`.

use super::arena_store::{
    ARRAY_FLAG_INLINE, CTX_SLOTS_OFFSET, KIND_SLOTS, OBJ_INLINE_OFFSET, OBJ_SLOT_LEN_OFFSET,
    PAYLOAD_INDEX_OFFSET, SLOTS_DATA_OFFSET, SLOTS_LEN_OFFSET, STR_KIND_PART, STR_KIND_ROPE,
    STR_WORD2_OFFSET, SideTables, heap_kind_from_u8, str_kind,
};
use super::fn_cell;
use super::{INLINE_PROP_SLOTS, IteratorSource, NativeGcTables, PromiseReaction, PromiseState};
use std::fmt;

use crate::atom::PropertyKey;
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::gc::header::{HEADER_WORDS, word0_flags, word0_shape, word1_proto, word1_storage};
use crate::gc::{Arena, CellFlags, Collection, GcHost, Tracer, WeakSweep, WeakView};
use crate::property::PropertyKind;
use crate::value::{Handle, HeapKind, JsValue};

/// Classification of a single retaining edge discovered by [`crate::Vm::retaining_path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetainEdgeKind {
    /// A GC root group (`globals`, `frames`, `reg_stack`, `temp_roots`, etc.).
    RootGroup,
    /// An own property key or dictionary key on an object or property bag.
    PropertyKey,
    /// A captured variable slot index inside a lexical `Context`.
    ContextSlot,
    /// An internal slot (prototype, closure context, promise state, proxy target/handler, etc.).
    InternalSlot,
    /// A dense or sparse array element index.
    ArrayIndex,
    /// A per-function constant/string/template cache (`proto_str_cache`, `template_cache`).
    ProtoCache,
    /// A native callable table entry (`native_props`, `native_protos`, `natives`).
    NativeTable,
    /// Embedder/host-owned data or root (`host_data`, `native_fn_roots`).
    HostData,
    /// An ephemeron value kept alive because both its `WeakMap` and key are reachable.
    WeakMapValue,
}

impl fmt::Display for RetainEdgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::RootGroup => "RootGroup",
            Self::PropertyKey => "PropertyKey",
            Self::ContextSlot => "ContextSlot",
            Self::InternalSlot => "InternalSlot",
            Self::ArrayIndex => "ArrayIndex",
            Self::ProtoCache => "ProtoCache",
            Self::NativeTable => "NativeTable",
            Self::HostData => "HostData",
            Self::WeakMapValue => "WeakMapValue",
        };
        f.write_str(label)
    }
}

/// A single edge in a retaining path returned by [`crate::Vm::retaining_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetainEdge {
    /// Category of the edge.
    pub kind: RetainEdgeKind,
    /// Edge-specific detail (root group name, property key, slot/array index, etc.).
    pub detail: String,
    /// Human-readable kind of the target cell (e.g. `"Object"`, `"Function"`, `"Array"`).
    pub target_kind: &'static str,
}

impl fmt::Display for RetainEdge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}({})", self.kind, self.detail)
    }
}

/// Formats a retaining path as a single line (`RootGroup(globals) -> PropertyKey(foo) -> ...`).
pub fn format_retaining_path(path: &[RetainEdge]) -> String {
    let mut out = String::new();
    for (i, edge) in path.iter().enumerate() {
        if i > 0 {
            out.push_str(" -> ");
        }
        use fmt::Write as _;
        let _ = write!(out, "{edge}");
    }
    out
}

/// Lightweight, allocation-free edge description passed by the shared cell walker.
#[derive(Debug, Clone, Copy)]
pub(crate) enum EdgeDesc {
    Internal(&'static str),
    IndexedInternal(&'static str, u32),
    ArrayIndex(u32),
    DictKey(PropertyKey),
    AccessorKey { key: PropertyKey, is_setter: bool },
    NativeTable(&'static str),
    HostData(&'static str),
}

/// Kind of contiguous value slice inside a cell header/body.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RangeKind {
    ObjInline,
    Slots,
    Context,
    FnBound,
    ArrayInline,
}

/// Visitor shared between GC tracing ([`GcHost::trace_cell`]) and retaining-path BFS.
pub(crate) trait CellEdgeVisitor {
    fn edge(&mut self, desc: EdgeDesc, cell: u32);
    fn value_bits(&mut self, desc: EdgeDesc, bits: u64);
    fn values_range(
        &mut self,
        arena: &Arena,
        cell: u32,
        start_off: u32,
        count: u32,
        kind: RangeKind,
    );
    fn is_full(&self) -> bool;
    fn record_weak_map(&mut self, _cell: u32) {}
    fn record_weak_set(&mut self, _cell: u32) {}
    fn record_weak_ref(&mut self, _cell: u32) {}
    fn record_finalizer(&mut self, _cell: u32) {}
    fn record_fn_proto(&mut self, _proto_id: u32) {}
    fn record_fn_realm(&mut self, _realm: crate::vm::RealmId) {}
    fn record_fn_eval_id(&mut self, _eval_id: u64) {}
    fn record_native_id(&mut self, _native_id: u32) {}
    fn insert_live_continuation(&mut self, _id: u64) -> bool {
        true
    }
}

/// Returns a stable human-readable name for a raw arena cell kind tag.
pub(crate) fn cell_kind_name(kind: u8) -> &'static str {
    if kind == KIND_SLOTS {
        return "Slots";
    }
    match heap_kind_from_u8(kind) {
        Some(HeapKind::Object) => "Object",
        Some(HeapKind::Array) => "Array",
        Some(HeapKind::String) => "String",
        Some(HeapKind::Symbol) => "Symbol",
        Some(HeapKind::BigInt) => "BigInt",
        Some(HeapKind::Function) => "Function",
        Some(HeapKind::NativeFn) => "NativeFn",
        Some(HeapKind::Context) => "Context",
        Some(HeapKind::Promise) => "Promise",
        Some(HeapKind::Map) => "Map",
        Some(HeapKind::Set) => "Set",
        Some(HeapKind::TypedArray) => "TypedArray",
        Some(HeapKind::RegExp) => "RegExp",
        Some(HeapKind::ArrayBuffer) => "ArrayBuffer",
        Some(HeapKind::SharedArrayBuffer) => "SharedArrayBuffer",
        Some(HeapKind::DataView) => "DataView",
        Some(HeapKind::Generator) => "Generator",
        Some(HeapKind::Proxy) => "Proxy",
        Some(HeapKind::Iterator) => "Iterator",
        Some(HeapKind::WeakMap) => "WeakMap",
        Some(HeapKind::WeakSet) => "WeakSet",
        Some(HeapKind::WeakRef) => "WeakRef",
        Some(HeapKind::FinalizationRegistry) => "FinalizationRegistry",
        None => "Unknown",
    }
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
fn visit_js_value<V: CellEdgeVisitor>(visitor: &mut V, desc: EdgeDesc, val: JsValue) {
    if let Some(h) = val.as_handle() {
        visitor.edge(desc, h.index());
    }
}

#[inline]
fn visit_handle<V: CellEdgeVisitor>(visitor: &mut V, desc: EdgeDesc, handle: Handle) {
    visitor.edge(desc, handle.index());
}

fn visit_array_props<V: CellEdgeVisitor>(
    array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
    kind: HeapKind,
    cell: u32,
    visitor: &mut V,
) {
    if !array_props.is_empty()
        && supports_array_props(kind)
        && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = array_props.get(&Handle::new(kind, cell))
    {
        visitor.edge(EdgeDesc::Internal("props_bag"), bag.index());
    }
}

fn visit_instance_proto<V: CellEdgeVisitor>(
    instance_protos: &FxHashMap<Handle, Option<Handle>>,
    kind: HeapKind,
    cell: u32,
    visitor: &mut V,
) {
    if !instance_protos.is_empty()
        && !matches!(kind, HeapKind::Object | HeapKind::Context)
        && let Some(&Some(proto)) = instance_protos.get(&Handle::new(kind, cell))
    {
        visitor.edge(EdgeDesc::Internal("instance_proto"), proto.index());
    }
}

fn visit_native_fn<V: CellEdgeVisitor>(
    tables: &SideTables,
    native_tables: &NativeGcTables<'_>,
    cell: u32,
    payload_idx: u32,
    visitor: &mut V,
) {
    if !tables.native_fn_roots.is_empty()
        && let Some(roots) = tables.native_fn_roots.get(&cell)
    {
        for &v in roots {
            visit_js_value(visitor, EdgeDesc::HostData("native_fn_roots"), v);
        }
    }
    let Some(&id) = tables.native_fns.get(payload_idx) else {
        return;
    };
    visitor.record_native_id(id.0);
    match native_tables.natives.get(id.0 as usize) {
        Some(
            crate::vm::NativeCallable::HostCtor { prototype, .. }
            | crate::vm::NativeCallable::BuiltinCtor { prototype, .. },
        ) => {
            visit_handle(visitor, EdgeDesc::NativeTable("ctor_prototype"), *prototype);
        }
        Some(crate::vm::NativeCallable::Bound {
            target,
            this_arg,
            bound_args,
        }) => {
            visit_js_value(visitor, EdgeDesc::NativeTable("bound_target"), *target);
            visit_js_value(visitor, EdgeDesc::NativeTable("bound_this"), *this_arg);
            for &v in bound_args {
                visit_js_value(visitor, EdgeDesc::NativeTable("bound_arg"), v);
            }
        }
        Some(crate::vm::NativeCallable::Wrapped { target }) => {
            visit_js_value(visitor, EdgeDesc::NativeTable("wrapped_target"), *target);
        }
        Some(
            crate::vm::NativeCallable::PromiseResolve { promise, .. }
            | crate::vm::NativeCallable::PromiseReject { promise, .. },
        ) => {
            visit_handle(visitor, EdgeDesc::Internal("promise"), *promise);
        }
        Some(crate::vm::NativeCallable::PromiseAllFulfill {
            cap_promise,
            results_arr,
            ..
        }) => {
            visit_handle(visitor, EdgeDesc::Internal("cap_promise"), *cap_promise);
            visit_handle(visitor, EdgeDesc::Internal("results_arr"), *results_arr);
        }
        Some(crate::vm::NativeCallable::PromiseAllReject { cap_promise }) => {
            visit_handle(visitor, EdgeDesc::Internal("cap_promise"), *cap_promise);
        }
        _ => {}
    }
    if let Some(&bag) = native_tables.native_props.get(&id.0) {
        visit_handle(visitor, EdgeDesc::NativeTable("native_props"), bag);
    }
    if let Some(&proto) = native_tables.native_protos.get(&id.0) {
        visit_handle(visitor, EdgeDesc::NativeTable("native_protos"), proto);
    }
}

fn visit_promise<V: CellEdgeVisitor>(
    tables: &SideTables,
    native_tables: &NativeGcTables<'_>,
    payload_idx: u32,
    visitor: &mut V,
) {
    let Some(p) = tables.promises.get(payload_idx) else {
        return;
    };
    match p.state {
        PromiseState::Pending => {}
        PromiseState::Fulfilled(v) => {
            visit_js_value(visitor, EdgeDesc::Internal("promise_value"), v);
        }
        PromiseState::Rejected(v) => {
            visit_js_value(visitor, EdgeDesc::Internal("promise_reason"), v);
        }
    }
    for r in &p.reactions {
        match r {
            PromiseReaction::Then {
                result_promise,
                on_fulfilled,
                on_rejected,
                ..
            } => {
                visit_handle(
                    visitor,
                    EdgeDesc::Internal("result_promise"),
                    *result_promise,
                );
                if let Some(v) = on_fulfilled {
                    visit_js_value(visitor, EdgeDesc::Internal("on_fulfilled"), *v);
                }
                if let Some(v) = on_rejected {
                    visit_js_value(visitor, EdgeDesc::Internal("on_rejected"), *v);
                }
            }
            PromiseReaction::AsyncGen {
                result,
                generator,
                job,
            } => {
                if let Some(result) = result {
                    visit_handle(visitor, EdgeDesc::Internal("async_gen_result"), *result);
                }
                visit_handle(visitor, EdgeDesc::Internal("async_gen"), *generator);
                if let Some(target) = job.target() {
                    visit_handle(visitor, EdgeDesc::Internal("async_gen_target"), target);
                }
            }
            PromiseReaction::Forward { promise } => {
                visit_handle(visitor, EdgeDesc::Internal("forward_promise"), *promise);
            }
            PromiseReaction::AllElement {
                cap_promise,
                results,
                ..
            } => {
                visit_handle(visitor, EdgeDesc::Internal("cap_promise"), *cap_promise);
                visit_handle(visitor, EdgeDesc::Internal("all_results"), *results);
            }
            PromiseReaction::Await { continuation_id } => {
                if visitor.insert_live_continuation(*continuation_id)
                    && let Some(cont) = native_tables.async_continuations.get(continuation_id)
                {
                    visit_handle(
                        visitor,
                        EdgeDesc::Internal("await_result_promise"),
                        cont.result_promise,
                    );
                    if let Some(gen_h) = cont.generator {
                        visit_handle(visitor, EdgeDesc::Internal("await_generator"), gen_h);
                    }
                    let extras = cont.frame.extras_or_default();
                    for (i, &v) in cont.regs.iter().enumerate() {
                        visit_js_value(
                            visitor,
                            EdgeDesc::IndexedInternal("await_reg", i as u32),
                            v,
                        );
                    }
                    for (i, &v) in extras.with_stack.iter().enumerate() {
                        visit_js_value(
                            visitor,
                            EdgeDesc::IndexedInternal("await_with_stack", i as u32),
                            v,
                        );
                    }
                    visit_js_value(
                        visitor,
                        EdgeDesc::Internal("await_this"),
                        cont.frame.frame.this_val,
                    );
                    visit_js_value(
                        visitor,
                        EdgeDesc::Internal("await_callee"),
                        cont.frame.frame.callee,
                    );
                    visit_js_value(
                        visitor,
                        EdgeDesc::Internal("await_new_target"),
                        extras.new_target,
                    );
                    for (_, _, exc) in &extras.pending_throws {
                        if let Some(v) = exc {
                            visit_js_value(visitor, EdgeDesc::Internal("await_pending_throw"), *v);
                        }
                    }
                    if let Some(ctx) = cont.frame.frame.context() {
                        visit_handle(visitor, EdgeDesc::Internal("await_context"), ctx);
                    }
                    for h in &extras.try_stack {
                        if let Some(ctx) = h.context {
                            visit_handle(visitor, EdgeDesc::Internal("await_try_context"), ctx);
                        }
                    }
                }
            }
        }
    }
}

fn visit_object_sparse<V: CellEdgeVisitor>(tables: &SideTables, cell: u32, visitor: &mut V) {
    if !tables.accessors.is_empty()
        && let Some(pairs) = tables.accessors.get(&cell)
    {
        for (&key, pair) in pairs.iter() {
            if let Some(g) = pair.getter {
                visit_js_value(
                    visitor,
                    EdgeDesc::AccessorKey {
                        key: PropertyKey::Index(key),
                        is_setter: false,
                    },
                    g,
                );
            }
            if let Some(s) = pair.setter {
                visit_js_value(
                    visitor,
                    EdgeDesc::AccessorKey {
                        key: PropertyKey::Index(key),
                        is_setter: true,
                    },
                    s,
                );
            }
        }
    }
    if !tables.dict_props.is_empty()
        && let Some(dict) = tables.dict_props.get(&cell)
    {
        for (key, val, desc_opt) in dict.iter() {
            visit_js_value(visitor, EdgeDesc::DictKey(key), val);
            if let Some(desc) = desc_opt
                && let PropertyKind::Accessor { getter, setter } = desc.kind
            {
                if let Some(g) = getter {
                    visit_js_value(
                        visitor,
                        EdgeDesc::AccessorKey {
                            key,
                            is_setter: false,
                        },
                        g,
                    );
                }
                if let Some(s) = setter {
                    visit_js_value(
                        visitor,
                        EdgeDesc::AccessorKey {
                            key,
                            is_setter: true,
                        },
                        s,
                    );
                }
            }
        }
    }
    visit_host_data(tables, cell, visitor);
}

#[inline]
fn visit_host_data<V: CellEdgeVisitor>(tables: &SideTables, cell: u32, visitor: &mut V) {
    if !tables.host_data.is_empty()
        && let Some(host_data) = tables.host_data.get(&cell)
    {
        host_data.trace(&mut |val| {
            visit_js_value(visitor, EdgeDesc::HostData("host_data"), val);
        });
        host_data.trace_protos(&mut |proto_id| {
            visitor.record_fn_proto(proto_id);
        });
    }
    if !tables.host_collections.is_empty()
        && let Some(coll) = tables.host_collections.get(&cell)
    {
        coll.trace(&mut |val| {
            visit_js_value(visitor, EdgeDesc::HostData("host_collection"), val);
        });
        coll.trace_protos(&mut |proto_id| {
            visitor.record_fn_proto(proto_id);
        });
    }
}

/// Visits every outgoing edge of the cell at `cell`, shared by both GC tracing and
/// [`crate::Vm::retaining_path`].
pub(crate) fn visit_cell_edges<V: CellEdgeVisitor>(
    arena: &Arena,
    tables: &SideTables,
    array_props: &FxHashMap<Handle, crate::vm::ArrayPropBag>,
    native_tables: &NativeGcTables<'_>,
    cell: u32,
    kind: u8,
    visitor: &mut V,
) {
    if kind == KIND_SLOTS {
        let len = arena.read(cell, SLOTS_LEN_OFFSET) as u32;
        visitor.values_range(arena, cell, SLOTS_DATA_OFFSET, len, RangeKind::Slots);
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
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            visitor.edge(EdgeDesc::Internal("storage"), storage);
            let slot_len = arena.read(cell, OBJ_SLOT_LEN_OFFSET) as u32;
            let inline_count = slot_len.min(INLINE_PROP_SLOTS as u32);
            visitor.values_range(
                arena,
                cell,
                OBJ_INLINE_OFFSET,
                inline_count,
                RangeKind::ObjInline,
            );
            visit_object_sparse(tables, cell, visitor);
        }
        HeapKind::Context => {
            // Header `proto` holds the parent context handle; `storage` holds slot count.
            visitor.edge(EdgeDesc::Internal("parent_context"), proto);
            visitor.values_range(arena, cell, CTX_SLOTS_OFFSET, storage, RangeKind::Context);
        }
        HeapKind::Array => {
            // Header `storage` holds the array length (not a cell handle).
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            if word0_flags(arena.read(cell, 0)).contains(ARRAY_FLAG_INLINE) {
                visitor.values_range(arena, cell, HEADER_WORDS, storage, RangeKind::ArrayInline);
            } else {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(elems) = tables.arrays.get(payload_idx) {
                    for (i, &v) in elems.iter().enumerate() {
                        visit_js_value(visitor, EdgeDesc::ArrayIndex(i as u32), v);
                    }
                }
            }
            if let Some(m) = native_tables.regexp_match_slots.get(&cell).copied() {
                visit_js_value(visitor, EdgeDesc::Internal("regexp_match_input"), m.input);
                visit_js_value(visitor, EdgeDesc::Internal("regexp_match_groups"), m.groups);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::Function => {
            if visitor.is_full() {
                visitor.record_fn_proto(word0_shape(arena.read(cell, 0)));
                if let Some(&realm) = tables.fn_realms.get(&cell) {
                    visitor.record_fn_realm(realm);
                }
            }
            fn_cell::visit_edges(arena, tables, cell, visitor);
            visit_host_data(tables, cell, visitor);
        }
        HeapKind::String => {
            let flags = word0_flags(arena.read(cell, 0));
            match str_kind(flags) {
                STR_KIND_ROPE => {
                    let w2 = arena.read(cell, STR_WORD2_OFFSET);
                    let left = w2 as u32;
                    let right = (w2 >> 32) as u32;
                    visitor.edge(EdgeDesc::Internal("cons_left"), left);
                    visitor.edge(EdgeDesc::Internal("cons_right"), right);
                }
                STR_KIND_PART => {
                    let parent = arena.read(cell, STR_WORD2_OFFSET) as u32;
                    visitor.edge(EdgeDesc::Internal("part_parent"), parent);
                }
                _ => {}
            }
        }
        HeapKind::Symbol | HeapKind::BigInt => {
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::RegExp | HeapKind::ArrayBuffer | HeapKind::SharedArrayBuffer => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::NativeFn => {
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            visit_native_fn(tables, native_tables, cell, payload_idx, visitor);
            visit_host_data(tables, cell, visitor);
        }
        HeapKind::Promise => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            visit_promise(tables, native_tables, payload_idx, visitor);
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::Map => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(m) = tables.maps.get(payload_idx) {
                for (i, &(k, v)) in m.entries.iter().enumerate() {
                    visit_js_value(visitor, EdgeDesc::IndexedInternal("map_key", i as u32), k);
                    visit_js_value(visitor, EdgeDesc::IndexedInternal("map_val", i as u32), v);
                }
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::Set => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(s) = tables.sets.get(payload_idx) {
                for (i, &v) in s.entries.iter().enumerate() {
                    visit_js_value(visitor, EdgeDesc::IndexedInternal("set_entry", i as u32), v);
                }
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::TypedArray => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(ta) = tables.typed_arrays.get(payload_idx) {
                visit_handle(visitor, EdgeDesc::Internal("buffer"), ta.buffer);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::DataView => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(dv) = tables.data_views.get(payload_idx) {
                visit_handle(visitor, EdgeDesc::Internal("buffer"), dv.buffer);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::Generator => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(g) = tables.generators.get(payload_idx) {
                if visitor.is_full() {
                    visitor.record_fn_proto(g.proto_id);
                }
                for (i, &v) in g.regs.iter().enumerate() {
                    visit_js_value(visitor, EdgeDesc::IndexedInternal("gen_reg", i as u32), v);
                }
                for (_, _, exc) in &g.pending_throws {
                    if let Some(v) = exc {
                        visit_js_value(visitor, EdgeDesc::Internal("gen_pending_throw"), *v);
                    }
                }
                visit_js_value(visitor, EdgeDesc::Internal("gen_this"), g.this_val);
                visit_js_value(visitor, EdgeDesc::Internal("gen_callee"), g.callee);
                if let Some(ctx) = g.context {
                    visit_handle(visitor, EdgeDesc::Internal("gen_context"), ctx);
                }
                for &v in &g.with_stack {
                    visit_js_value(visitor, EdgeDesc::Internal("gen_with_object"), v);
                }
                for (_, _, _, ctx, _) in &g.try_stack {
                    if let Some(ctx) = ctx {
                        visit_handle(visitor, EdgeDesc::Internal("gen_try_context"), *ctx);
                    }
                }
                for (_, arg, out) in &g.requests {
                    visit_js_value(visitor, EdgeDesc::Internal("gen_request_arg"), *arg);
                    visit_handle(visitor, EdgeDesc::Internal("gen_request_out"), *out);
                }
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::Proxy => {
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(px) = tables.proxies.get(payload_idx) {
                visit_js_value(visitor, EdgeDesc::Internal("proxy_target"), px.target);
                visit_js_value(visitor, EdgeDesc::Internal("proxy_handler"), px.handler);
                if let Some(bag) = px.private_bag {
                    visit_handle(visitor, EdgeDesc::Internal("proxy_private_bag"), bag);
                }
            }
        }
        HeapKind::Iterator => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(it) = tables.iterators.get(payload_idx) {
                match &it.source {
                    IteratorSource::Wrapped(v) => {
                        visit_js_value(visitor, EdgeDesc::Internal("iter_wrapped"), *v);
                    }
                    IteratorSource::Record { iter, next } => {
                        visit_js_value(visitor, EdgeDesc::Internal("iter_record"), *iter);
                        visit_js_value(visitor, EdgeDesc::Internal("iter_next"), *next);
                    }
                    IteratorSource::Array { array, .. }
                    | IteratorSource::TypedArray { array, .. } => {
                        visit_handle(visitor, EdgeDesc::Internal("iter_array"), *array);
                    }
                    IteratorSource::ArrayLike {
                        target, exhausted, ..
                    } => {
                        if !*exhausted {
                            visit_js_value(visitor, EdgeDesc::Internal("iter_target"), *target);
                        }
                    }
                    IteratorSource::String { .. } => {}
                    IteratorSource::AsyncFromSync { sync, next } => {
                        visit_js_value(visitor, EdgeDesc::Internal("iter_sync"), *sync);
                        visit_js_value(visitor, EdgeDesc::Internal("iter_next"), *next);
                    }
                    IteratorSource::Map { map, .. } => {
                        visit_handle(visitor, EdgeDesc::Internal("iter_map"), *map);
                    }
                    IteratorSource::Set { set, .. } => {
                        visit_handle(visitor, EdgeDesc::Internal("iter_set"), *set);
                    }
                    IteratorSource::MapOp {
                        source, callback, ..
                    }
                    | IteratorSource::FilterOp {
                        source, callback, ..
                    } => {
                        visit_handle(visitor, EdgeDesc::Internal("iter_source"), *source);
                        visit_js_value(visitor, EdgeDesc::Internal("iter_callback"), *callback);
                    }
                    IteratorSource::TakeOp { source, .. }
                    | IteratorSource::DropOp { source, .. } => {
                        visit_handle(visitor, EdgeDesc::Internal("iter_source"), *source);
                    }
                    IteratorSource::FlatMapOp {
                        source,
                        callback,
                        inner,
                        ..
                    } => {
                        visit_handle(visitor, EdgeDesc::Internal("iter_source"), *source);
                        visit_js_value(visitor, EdgeDesc::Internal("iter_callback"), *callback);
                        if let Some(v) = inner {
                            visit_js_value(visitor, EdgeDesc::Internal("iter_inner"), *v);
                        }
                    }
                }
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::WeakMap => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            if !visitor.is_full() {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(wm) = tables.weak_maps.get(payload_idx) {
                    for (k, v) in wm.entries.iter() {
                        visit_handle(visitor, EdgeDesc::Internal("weak_map_key"), k);
                        visit_js_value(visitor, EdgeDesc::Internal("weak_map_val"), v);
                    }
                }
            } else {
                visitor.record_weak_map(cell);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::WeakSet => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            if !visitor.is_full() {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(ws) = tables.weak_sets.get(payload_idx) {
                    for &k in &ws.entries {
                        visit_handle(visitor, EdgeDesc::Internal("weak_set_key"), k);
                    }
                }
            } else {
                visitor.record_weak_set(cell);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::WeakRef => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            if !visitor.is_full() {
                let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                if let Some(wr) = tables.weak_refs.get(payload_idx)
                    && let Some(target) = wr.target
                {
                    visit_handle(visitor, EdgeDesc::Internal("weak_ref_target"), target);
                }
            } else {
                visitor.record_weak_ref(cell);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
        HeapKind::FinalizationRegistry => {
            visitor.edge(EdgeDesc::Internal("prototype"), proto);
            let payload_idx = arena.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(fr) = tables.finalization_registries.get(payload_idx) {
                visit_js_value(
                    visitor,
                    EdgeDesc::Internal("finalizer_callback"),
                    fr.callback,
                );
                for entry in &fr.entries {
                    visit_js_value(
                        visitor,
                        EdgeDesc::Internal("finalizer_held_value"),
                        entry.held_value,
                    );
                    if !visitor.is_full() {
                        visit_handle(
                            visitor,
                            EdgeDesc::Internal("finalizer_target"),
                            entry.target,
                        );
                    }
                }
            }
            if visitor.is_full() {
                visitor.record_finalizer(cell);
            }
            visit_array_props(array_props, hk, cell, visitor);
        }
    }
    visit_instance_proto(native_tables.instance_protos, hk, cell, visitor);
}

struct GcEdgeVisitor<'a, 'b> {
    tracer: &'a mut Tracer<'b>,
    collect_extra: bool,
    live_fn_protos: &'a mut Vec<u32>,
    live_eval_ids: &'a mut Vec<u64>,
    live_native_ids: &'a mut Vec<u32>,
    live_fn_realms: &'a mut Vec<crate::vm::RealmId>,
    live_continuations: &'a mut FxHashSet<u64>,
    weak_maps: &'a mut Vec<u32>,
    weak_sets: &'a mut Vec<u32>,
    weak_refs: &'a mut Vec<u32>,
    finalizers: &'a mut Vec<u32>,
}

impl CellEdgeVisitor for GcEdgeVisitor<'_, '_> {
    #[inline]
    fn edge(&mut self, _desc: EdgeDesc, cell: u32) {
        self.tracer.edge(cell);
    }

    #[inline]
    fn value_bits(&mut self, _desc: EdgeDesc, bits: u64) {
        self.tracer.value(bits);
    }

    #[inline]
    fn values_range(
        &mut self,
        arena: &Arena,
        cell: u32,
        start_off: u32,
        count: u32,
        _kind: RangeKind,
    ) {
        self.tracer.values(arena, cell, start_off, count);
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.tracer.collection() == Collection::Full
    }

    #[inline]
    fn record_weak_map(&mut self, cell: u32) {
        self.weak_maps.push(cell);
    }

    #[inline]
    fn record_weak_set(&mut self, cell: u32) {
        self.weak_sets.push(cell);
    }

    #[inline]
    fn record_weak_ref(&mut self, cell: u32) {
        self.weak_refs.push(cell);
    }

    #[inline]
    fn record_finalizer(&mut self, cell: u32) {
        self.finalizers.push(cell);
    }

    #[inline]
    fn record_fn_proto(&mut self, proto_id: u32) {
        if self.collect_extra {
            self.live_fn_protos.push(proto_id);
        }
    }
    fn record_fn_realm(&mut self, realm: crate::vm::RealmId) {
        if self.collect_extra {
            self.live_fn_realms.push(realm);
        }
    }

    #[inline]
    fn record_fn_eval_id(&mut self, eval_id: u64) {
        if self.collect_extra {
            self.live_eval_ids.push(eval_id);
        }
    }

    #[inline]
    fn record_native_id(&mut self, native_id: u32) {
        if self.collect_extra {
            self.live_native_ids.push(native_id);
        }
    }

    #[inline]
    fn insert_live_continuation(&mut self, id: u64) -> bool {
        self.live_continuations.insert(id)
    }
}

/// Post-mark callback invoked before ephemeron convergence and weak sweeping.
pub type ExtraRootsHook<'a> = &'a mut (
            dyn FnMut(
    &[u32],
    &[u64],
    &[u32],
    &[crate::vm::RealmId],
    &WeakView<'_>,
    &mut Vec<Handle>,
    &FxHashSet<u64>,
) + 'a
        );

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
    extra_roots: Option<ExtraRootsHook<'a>>,
    extra_roots_started: bool,
    extra_roots_recheck: bool,
    live_fn_protos: Vec<u32>,
    live_eval_ids: Vec<u64>,
    live_native_ids: Vec<u32>,
    live_fn_realms: Vec<crate::vm::RealmId>,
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
            extra_roots_recheck: false,
            live_fn_protos: Vec::new(),
            live_eval_ids: Vec::new(),
            live_native_ids: Vec::new(),
            live_fn_realms: Vec::new(),
            weak_maps: Vec::new(),
            weak_sets: Vec::new(),
            weak_refs: Vec::new(),
            finalizers: Vec::new(),
            processed_wms: 0,
            pending_ephemerons: FxHashMap::default(),
        }
    }

    /// Attaches a post-mark callback invoked before ephemeron convergence and weak sweeping.
    pub fn with_extra_roots(mut self, hook: ExtraRootsHook<'a>) -> Self {
        self.extra_roots = Some(hook);
        self
    }
}

impl GcHost for HeapGcHost<'_> {
    fn trace_roots(&mut self, _arena: &Arena, tracer: &mut Tracer<'_>) {
        for &root in self.roots {
            if let Some(h) = root.as_handle() {
                tracer.edge(h.index());
            }
        }
    }

    fn trace_cell(&mut self, arena: &Arena, cell: u32, kind: u8, tracer: &mut Tracer<'_>) {
        if tracer.collection() == Collection::Full
            && !self.pending_ephemerons.is_empty()
            && let Some(vals) = self.pending_ephemerons.remove(&cell)
        {
            for val_cell in vals {
                tracer.edge(val_cell);
            }
        }
        let collect_extra = self.extra_roots.is_some();
        let mut visitor = GcEdgeVisitor {
            tracer,
            collect_extra,
            live_fn_protos: &mut self.live_fn_protos,
            live_eval_ids: &mut self.live_eval_ids,
            live_native_ids: &mut self.live_native_ids,
            live_fn_realms: &mut self.live_fn_realms,
            live_continuations: self.live_continuations,
            weak_maps: &mut self.weak_maps,
            weak_sets: &mut self.weak_sets,
            weak_refs: &mut self.weak_refs,
            finalizers: &mut self.finalizers,
        };
        visit_cell_edges(
            arena,
            self.tables,
            self.array_props,
            self.native_tables,
            cell,
            kind,
            &mut visitor,
        );
    }

    fn trace_ephemerons(&mut self, weak: &WeakView<'_>, tracer: &mut Tracer<'_>) {
        if let Some(hook) = self.extra_roots.as_deref_mut()
            && (!self.extra_roots_started
                || self.extra_roots_recheck
                || !self.live_fn_protos.is_empty()
                || !self.live_eval_ids.is_empty()
                || !self.live_native_ids.is_empty()
                || !self.live_fn_realms.is_empty())
        {
            self.extra_roots_started = true;
            let mut extra = Vec::new();
            hook(
                &self.live_fn_protos,
                &self.live_eval_ids,
                &self.live_native_ids,
                &self.live_fn_realms,
                weak,
                &mut extra,
                self.live_continuations,
            );
            self.live_fn_protos.clear();
            self.live_eval_ids.clear();
            self.live_native_ids.clear();
            self.live_fn_realms.clear();
            self.extra_roots_recheck = !extra.is_empty();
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
            for (key_h, val) in wm.entries.iter() {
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
                reclaimed = reclaimed.saturating_add(super::arena_store::weak_map_side_cost(
                    before_len.saturating_sub(wm.entries.len()),
                ));
            }
        }

        for ws_cell in self.weak_sets.drain(..) {
            let payload_idx = weak.arena().read(ws_cell, PAYLOAD_INDEX_OFFSET) as u32;
            if let Some(ws) = self.tables.weak_sets.get_mut(payload_idx) {
                let before_len = ws.entries.len();
                ws.entries.retain(|k| weak.is_live(k.index()));
                reclaimed = reclaimed.saturating_add(super::arena_store::weak_set_side_cost(
                    before_len.saturating_sub(ws.entries.len()),
                ));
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
                reclaimed = reclaimed.saturating_add(super::arena_store::finalization_side_cost(
                    before_len.saturating_sub(fr.entries.len()),
                ));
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
    fn cell_freed(&mut self, cell: u32, kind: u8, flags: CellFlags, payload_word: u64) {
        if kind == KIND_SLOTS {
            return;
        }
        self.tables
            .free_cell(cell, kind, flags, payload_word as u32);
    }
}
