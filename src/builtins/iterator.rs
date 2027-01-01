//! `Iterator.from` and ES2025 Iterator Helper methods on `Iterator.prototype`.

use crate::builtins::generator::make_iter_result;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{ArrayIterKind, HeapObject, IteratorSource, JsIterator};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(h) = fn_val.as_handle() else {
        return Ok(());
    };
    let bag = vm.resolve_prop_target(h)?;
    let desc = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        false, false, true,
    ));
    let name_val = vm.heap.alloc_string(name)?;
    let _ = vm
        .heap
        .define_property(bag, "name", name_val, desc, &mut vm.shapes)?;
    let _ = vm.heap.define_property(
        bag,
        "length",
        JsValue::from_int(length),
        desc,
        &mut vm.shapes,
    )?;
    Ok(())
}

fn define_proto_method(
    vm: &mut Vm,
    proto: Handle,
    name: &str,
    f: crate::vm::BuiltinFn,
    length: i32,
) -> EcmaResult<()> {
    let val = vm.alloc_builtin(f)?;
    set_fn_meta(vm, val, name, length)?;
    let desc = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        true, false, true,
    ));
    let _ = vm
        .heap
        .define_property(proto, name, val, desc, &mut vm.shapes)?;
    Ok(())
}

const ARRAY_ITER_PROTO_KEY: &str = "\0[[ArrayIteratorPrototype]]";
const STRING_ITER_PROTO_KEY: &str = "\0[[StringIteratorPrototype]]";
const MAP_ITER_PROTO_KEY: &str = "\0[[MapIteratorPrototype]]";
const SET_ITER_PROTO_KEY: &str = "\0[[SetIteratorPrototype]]";
const REGEXP_STRING_ITER_PROTO_KEY: &str = "\0[[RegExpStringIteratorPrototype]]";
const ITER_HELPER_PROTO_KEY: &str = "\0[[IteratorHelperPrototype]]";
const WRAP_FOR_VALID_ITER_PROTO_KEY: &str = "\0[[WrapForValidIteratorPrototype]]";
const ASYNC_FROM_SYNC_PROTO_KEY: &str = "\0[[AsyncFromSyncIteratorPrototype]]";

/// Returns the sync iterator and captured `next` of an async-from-sync iterator.
pub(crate) fn async_from_sync_parts(vm: &Vm, iter_h: Handle) -> Option<(JsValue, JsValue)> {
    match vm.heap.iterator(iter_h)?.source {
        IteratorSource::AsyncFromSync { sync, next } => Some((sync, next)),
        _ => None,
    }
}

fn require_async_from_sync(vm: &Vm, this: JsValue) -> EcmaResult<(JsValue, JsValue)> {
    this.as_handle()
        .filter(|h| h.kind() == HeapKind::Iterator)
        .and_then(|h| async_from_sync_parts(vm, h))
        .ok_or_else(|| EcmaError::TypeError("Expected async-from-sync iterator".into()))
}

fn async_from_sync_next_method(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let (sync, next) = require_async_from_sync(vm, this)?;
    if let Some(&input) = args.first() {
        return vm.async_from_sync_next(sync, next, input);
    }
    let root_mark = vm.save_roots();
    vm.push_root(sync);
    vm.push_root(next);
    let res = (|| -> EcmaResult<JsValue> {
        let capability = vm.heap.alloc_promise()?;
        vm.push_root(JsValue::from_handle(capability));
        let step = if next.is_undefined() {
            vm.iterator_step(sync, None, true)
        } else if Vm::is_callable_value(next) {
            vm.call_value(next, sync, &[])
                .map(crate::vm::IterStep::Object)
        } else {
            Err(EcmaError::TypeError(
                "Iterator next is not a function".into(),
            ))
        };
        let parts = step.and_then(|step| vm.sync_step_parts(step));
        vm.async_from_sync_continue(capability, sync, parts, true)?;
        Ok(JsValue::from_handle(capability))
    })();
    vm.restore_roots(root_mark);
    res
}

fn async_from_sync_return_method(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    async_from_sync_abrupt(vm, this, args, false)
}

fn async_from_sync_throw_method(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    async_from_sync_abrupt(vm, this, args, true)
}

/// `%AsyncFromSyncIteratorPrototype%.return` and `.throw`. Returns a promise, which
/// every error rejects.
fn async_from_sync_abrupt(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    is_throw: bool,
) -> EcmaResult<JsValue> {
    let (sync, _) = require_async_from_sync(vm, this)?;
    let value = args.first().copied().unwrap_or_else(JsValue::undefined);
    let root_mark = vm.save_roots();
    vm.push_root(sync);
    vm.push_root(value);
    let res = (|| -> EcmaResult<JsValue> {
        let capability = vm.heap.alloc_promise()?;
        vm.push_root(JsValue::from_handle(capability));
        let name = if is_throw { "throw" } else { "return" };
        let outcome = (|| -> EcmaResult<Option<(JsValue, bool)>> {
            let method = vm.get_property(sync, name)?;
            if method.is_nullish() {
                if !is_throw {
                    return Ok(None);
                }
                // No `throw` method: close the sync iterator, then reject.
                let ret = vm.get_property(sync, "return")?;
                if !ret.is_nullish() {
                    let closed = vm.call_value(ret, sync, &[])?;
                    if !is_js_object(closed) {
                        return Err(EcmaError::TypeError(
                            "Iterator result is not an object".into(),
                        ));
                    }
                }
                return Err(EcmaError::TypeError(
                    "The iterator does not provide a 'throw' method.".into(),
                ));
            }
            vm.push_root(method);
            let call_args: &[JsValue] = if args.is_empty() { &[] } else { &[value] };
            let result = vm.call_value(method, sync, call_args)?;
            vm.sync_step_parts(crate::vm::IterStep::Object(result))
                .map(Some)
        })();
        match outcome {
            Ok(Some(parts)) => {
                vm.async_from_sync_continue(capability, sync, Ok(parts), is_throw)?;
            }
            Ok(None) => {
                let step = make_iter_result(vm, value, true)?;
                vm.fulfill_promise(capability, step);
            }
            Err(err) => vm.async_from_sync_continue(capability, sync, Err(err), false)?,
        }
        Ok(JsValue::from_handle(capability))
    })();
    vm.restore_roots(root_mark);
    res
}

fn alloc_iter_sub_proto(
    vm: &mut Vm,
    iter_proto: Handle,
    slot_key: &str,
    tag_name: &str,
    to_string_tag_key: Option<&str>,
) -> EcmaResult<()> {
    let sub = vm.heap.alloc_object(Some(iter_proto))?;
    vm.heap.mark_as_prototype(sub);
    if let Some(key) = to_string_tag_key {
        let tag_val = vm.heap.alloc_string(tag_name)?;
        let desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = vm
            .heap
            .define_property(sub, key, tag_val, desc, &mut vm.shapes)?;
    }
    let slot_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, false),
    );
    let _ = vm.heap.define_property(
        iter_proto,
        slot_key,
        JsValue::from_handle(sub),
        slot_desc,
        &mut vm.shapes,
    )?;
    Ok(())
}

/// Returns the ECMAScript `[[Prototype]]` for a `HeapKind::Iterator` handle.
pub(crate) fn iterator_instance_proto(vm: &Vm, h: Handle) -> Option<Handle> {
    let iter_proto = vm.cur_realm.iterator_proto?;
    let key = match vm.heap.iterator(h) {
        Some(it) => match it.source {
            IteratorSource::Array { .. }
            | IteratorSource::ArrayLike { .. }
            | IteratorSource::TypedArray { .. } => ARRAY_ITER_PROTO_KEY,
            IteratorSource::String { .. } => STRING_ITER_PROTO_KEY,
            IteratorSource::Map { .. } => MAP_ITER_PROTO_KEY,
            IteratorSource::Set { .. } => SET_ITER_PROTO_KEY,
            IteratorSource::AsyncFromSync { .. } => ASYNC_FROM_SYNC_PROTO_KEY,
            IteratorSource::MapOp { .. }
            | IteratorSource::FilterOp { .. }
            | IteratorSource::TakeOp { .. }
            | IteratorSource::DropOp { .. }
            | IteratorSource::FlatMapOp { .. }
            | IteratorSource::Wrapped(_)
            | IteratorSource::Record { .. } => ITER_HELPER_PROTO_KEY,
        },
        _ => return Some(iter_proto),
    };
    vm.heap
        .get_own_property(iter_proto, key, &vm.shapes)
        .and_then(|v| v.as_handle())
        .or(Some(iter_proto))
}

/// Returns `%ArrayIteratorPrototype%` when installed.
pub(crate) fn array_iter_proto(vm: &Vm) -> Option<Handle> {
    let iter_proto = vm.cur_realm.iterator_proto?;
    vm.heap
        .get_own_property(iter_proto, ARRAY_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
}

/// Returns `%StringIteratorPrototype%` when installed.
pub(crate) fn string_iter_proto(vm: &Vm) -> Option<Handle> {
    let iter_proto = vm.cur_realm.iterator_proto?;
    vm.heap
        .get_own_property(iter_proto, STRING_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
}

/// Returns `%MapIteratorPrototype%` when installed.
pub(crate) fn map_iter_proto(vm: &Vm) -> Option<Handle> {
    let iter_proto = vm.cur_realm.iterator_proto?;
    vm.heap
        .get_own_property(iter_proto, MAP_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
}

/// Returns `%SetIteratorPrototype%` when installed.
pub(crate) fn set_iter_proto(vm: &Vm) -> Option<Handle> {
    let iter_proto = vm.cur_realm.iterator_proto?;
    vm.heap
        .get_own_property(iter_proto, SET_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
}

/// Returns `%RegExpStringIteratorPrototype%` when installed.
pub(super) fn regexp_string_iter_proto(vm: &Vm) -> Option<Handle> {
    let iter_proto = vm.cur_realm.iterator_proto?;
    vm.heap
        .get_own_property(iter_proto, REGEXP_STRING_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
}

/// Installs `Iterator` global, `Iterator.from`, and `Iterator.prototype` helpers.
pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn, i32); 15] = [
        ("map", iter_map, 1),
        ("filter", iter_filter, 1),
        ("take", iter_take, 1),
        ("drop", iter_drop, 1),
        ("flatMap", iter_flat_map, 1),
        ("reduce", iter_reduce, 1),
        ("toArray", iter_to_array, 0),
        ("forEach", iter_for_each, 1),
        ("some", iter_some, 1),
        ("every", iter_every, 1),
        ("find", iter_find, 1),
        ("includes", iter_includes, 1),
        ("join", iter_join, 1),
        ("chunks", iter_chunks, 1),
        ("windows", iter_windows, 1),
    ];
    for (name, f, len) in methods {
        define_proto_method(vm, proto, name, f, len)?;
    }

    if let Some(sym_ctor) = vm.cur_realm.globals.get("Symbol").copied() {
        let attrs = crate::property::PropertyAttributes::new(true, false, true);
        if let Ok(sym_iter) = vm.get_prop_ic(sym_ctor, "iterator", u32::MAX, 0)
            && !sym_iter.is_undefined()
        {
            let key = vm.to_property_key(sym_iter).into_owned();
            let fn_val = vm.alloc_builtin(iter_symbol_iterator)?;
            set_fn_meta(vm, fn_val, "[Symbol.iterator]", 0)?;
            let desc = crate::property::PropertyDescriptor::data(attrs);
            let _ = vm
                .heap
                .define_property(proto, &key, fn_val, desc, &mut vm.shapes)?;
        }
        if let Ok(sym_disp) = vm.get_prop_ic(sym_ctor, "dispose", u32::MAX, 0)
            && !sym_disp.is_undefined()
        {
            let key = vm.to_property_key(sym_disp).into_owned();
            let fn_val = vm.alloc_builtin(iter_symbol_dispose)?;
            set_fn_meta(vm, fn_val, "[Symbol.dispose]", 0)?;
            let desc = crate::property::PropertyDescriptor::data(attrs);
            let _ = vm
                .heap
                .define_property(proto, &key, fn_val, desc, &mut vm.shapes)?;
        }
    }

    let to_string_tag_key = vm
        .cur_realm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|sym_ctor| vm.get_prop_ic(sym_ctor, "toStringTag", u32::MAX, 0).ok())
        .filter(|v| !v.is_undefined())
        .map(|v| vm.to_property_key(v).into_owned());
    let accessor_attrs = crate::property::PropertyAttributes::new(false, false, true);
    let ctor_getter = vm.alloc_builtin(iter_proto_constructor_get)?;
    set_fn_meta(vm, ctor_getter, "get constructor", 0)?;
    let ctor_setter = vm.alloc_builtin(iter_proto_constructor_set)?;
    set_fn_meta(vm, ctor_setter, "set constructor", 1)?;
    vm.define_accessor(
        proto,
        "constructor",
        Some(ctor_getter),
        Some(ctor_setter),
        accessor_attrs,
    )?;

    if let Some(tag_key) = to_string_tag_key.as_deref() {
        let tag_getter = vm.alloc_builtin(iter_proto_to_string_tag_get)?;
        set_fn_meta(vm, tag_getter, "get [Symbol.toStringTag]", 0)?;
        let tag_setter = vm.alloc_builtin(iter_proto_to_string_tag_set)?;
        set_fn_meta(vm, tag_setter, "set [Symbol.toStringTag]", 1)?;
        vm.define_accessor(
            proto,
            tag_key,
            Some(tag_getter),
            Some(tag_setter),
            accessor_attrs,
        )?;
    }

    let tag_key_ref = to_string_tag_key.as_deref();
    alloc_iter_sub_proto(
        vm,
        proto,
        ARRAY_ITER_PROTO_KEY,
        "Array Iterator",
        tag_key_ref,
    )?;
    if let Some(arr_proto) = vm
        .heap
        .get_own_property(proto, ARRAY_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
    {
        define_proto_method(vm, arr_proto, "next", iter_next_method, 0)?;
    }
    alloc_iter_sub_proto(
        vm,
        proto,
        STRING_ITER_PROTO_KEY,
        "String Iterator",
        tag_key_ref,
    )?;
    if let Some(str_proto) = vm
        .heap
        .get_own_property(proto, STRING_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
    {
        define_proto_method(vm, str_proto, "next", iter_next_method, 0)?;
    }
    alloc_iter_sub_proto(vm, proto, MAP_ITER_PROTO_KEY, "Map Iterator", tag_key_ref)?;
    alloc_iter_sub_proto(vm, proto, SET_ITER_PROTO_KEY, "Set Iterator", tag_key_ref)?;
    alloc_iter_sub_proto(
        vm,
        proto,
        REGEXP_STRING_ITER_PROTO_KEY,
        "RegExp String Iterator",
        tag_key_ref,
    )?;
    if let Some(re_proto) = vm
        .heap
        .get_own_property(proto, REGEXP_STRING_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
    {
        define_proto_method(
            vm,
            re_proto,
            "next",
            super::date_symbol_regex::regexp_string_iterator_next,
            0,
        )?;
    }
    alloc_iter_sub_proto(
        vm,
        proto,
        ITER_HELPER_PROTO_KEY,
        "Iterator Helper",
        tag_key_ref,
    )?;
    if let Some(helper_proto) = vm
        .heap
        .get_own_property(proto, ITER_HELPER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
    {
        define_proto_method(vm, helper_proto, "next", iter_next_method, 0)?;
        define_proto_method(vm, helper_proto, "return", iter_return_method, 0)?;
    }
    alloc_iter_sub_proto(
        vm,
        proto,
        ASYNC_FROM_SYNC_PROTO_KEY,
        "Async-from-Sync Iterator",
        None,
    )?;
    if let Some(sync_proto) = vm
        .heap
        .get_own_property(proto, ASYNC_FROM_SYNC_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
    {
        define_proto_method(vm, sync_proto, "next", async_from_sync_next_method, 1)?;
        define_proto_method(vm, sync_proto, "return", async_from_sync_return_method, 1)?;
        define_proto_method(vm, sync_proto, "throw", async_from_sync_throw_method, 1)?;
    }
    let wrap_proto = vm.heap.alloc_object(Some(proto))?;
    vm.heap.mark_as_prototype(wrap_proto);
    define_proto_method(vm, wrap_proto, "next", wrap_for_valid_iterator_next, 0)?;
    define_proto_method(vm, wrap_proto, "return", wrap_for_valid_iterator_return, 0)?;
    let slot_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, false),
    );
    let _ = vm.heap.define_property(
        proto,
        WRAP_FOR_VALID_ITER_PROTO_KEY,
        JsValue::from_handle(wrap_proto),
        slot_desc,
        &mut vm.shapes,
    )?;

    let id = vm.alloc_native_id(crate::vm::NativeCallable::BuiltinCtor {
        ctor: iterator_ctor,
        prototype: proto,
    });
    let ctor_handle = vm.heap.alloc(HeapObject::NativeFn(id))?;
    let ctor = JsValue::from_handle(ctor_handle);
    set_fn_meta(vm, ctor, "Iterator", 0)?;
    let nid = id.0;
    let from_fn = vm.alloc_builtin(iterator_from)?;
    set_fn_meta(vm, from_fn, "from", 1)?;
    let concat_fn = vm.alloc_builtin(iterator_concat)?;
    set_fn_meta(vm, concat_fn, "concat", 0)?;
    let zip_fn = vm.alloc_builtin(iterator_zip)?;
    set_fn_meta(vm, zip_fn, "zip", 1)?;
    let zip_keyed_fn = vm.alloc_builtin(iterator_zip_keyed)?;
    set_fn_meta(vm, zip_keyed_fn, "zipKeyed", 1)?;
    vm.set_native_prop(nid, "from", from_fn)?;
    vm.set_native_prop(nid, "concat", concat_fn)?;
    vm.set_native_prop(nid, "zip", zip_fn)?;
    vm.set_native_prop(nid, "zipKeyed", zip_keyed_fn)?;
    vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    if let Some(bag) = vm.native_props.get(&nid).copied() {
        vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
                false, false, false,
            )),
            &mut vm.shapes,
        )?;
    }
    vm.cur_realm.globals.insert("Iterator".into(), ctor);
    Ok(())
}

fn iterator_ctor(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "Iterator is not directly constructible".into(),
        ));
    };
    let this_proto = match vm.heap.obj(h) {
        Some(o) => o.proto(),
        _ => None,
    };
    if this_proto.is_none() || this_proto == vm.cur_realm.iterator_proto {
        return Err(EcmaError::TypeError(
            "Iterator is not directly constructible".into(),
        ));
    }
    Ok(this)
}

thread_local! {
    static ACTIVE_ITER_HELPERS: std::cell::RefCell<Vec<Handle>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static STARTED_ITER_HELPERS: std::cell::RefCell<Vec<Handle>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn mark_iter_helper_started(h: Handle) {
    STARTED_ITER_HELPERS.with(|s| {
        let mut v = s.borrow_mut();
        if !v.contains(&h) {
            v.push(h);
        }
    });
}

fn clear_iter_helper_started(h: Handle) {
    STARTED_ITER_HELPERS.with(|s| {
        s.borrow_mut().retain(|&x| x != h);
    });
}

struct ActiveIterHelperGuard(Handle);

impl ActiveIterHelperGuard {
    fn enter(h: Handle) -> EcmaResult<Self> {
        let already = ACTIVE_ITER_HELPERS.with(|s| s.borrow().contains(&h));
        if already {
            return Err(EcmaError::TypeError(
                "Generator is already executing".into(),
            ));
        }
        ACTIVE_ITER_HELPERS.with(|s| s.borrow_mut().push(h));
        Ok(Self(h))
    }
}

impl Drop for ActiveIterHelperGuard {
    fn drop(&mut self) {
        ACTIVE_ITER_HELPERS.with(|s| {
            let mut v = s.borrow_mut();
            if let Some(pos) = v.iter().rposition(|&x| x == self.0) {
                v.remove(pos);
            }
        });
    }
}

fn is_iter_helper(src: &IteratorSource) -> bool {
    matches!(
        src,
        IteratorSource::MapOp { .. }
            | IteratorSource::FilterOp { .. }
            | IteratorSource::TakeOp { .. }
            | IteratorSource::DropOp { .. }
            | IteratorSource::FlatMapOp { .. }
    )
}

fn typed_array_iter_length(
    heap: &crate::heap::Heap,
    ta: crate::heap::JsTypedArray,
) -> EcmaResult<usize> {
    let detached = heap.array_buffer(ta.buffer).is_some_and(|b| b.detached);
    if detached {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    }
    let Some(buf_len) = heap.buffer_bytes(ta.buffer).map(<[u8]>::len) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    let width = ta.kind.byte_width();
    if ta.auto_length {
        if ta.byte_offset > buf_len {
            return Err(EcmaError::TypeError("TypedArray is out of bounds".into()));
        }
        Ok((buf_len - ta.byte_offset) / width)
    } else {
        let Some(end) = ta
            .length
            .checked_mul(width)
            .and_then(|byte_len| ta.byte_offset.checked_add(byte_len))
        else {
            return Err(EcmaError::TypeError("TypedArray is out of bounds".into()));
        };
        if end > buf_len {
            return Err(EcmaError::TypeError("TypedArray is out of bounds".into()));
        }
        Ok(ta.length)
    }
}

/// Allocates the internal iterator of an `Array`, `TypedArray` or `String` that resolves
/// `[Symbol.iterator]` to its intrinsic.
pub(crate) fn make_builtin_iterator(vm: &mut Vm, h: Handle) -> EcmaResult<Handle> {
    let source = match h.kind() {
        HeapKind::Array => IteratorSource::Array { array: h, index: 0 },
        HeapKind::TypedArray => IteratorSource::TypedArray { array: h, index: 0 },
        HeapKind::String => IteratorSource::String {
            text: vm
                .heap
                .get_string_key(h)
                .map(std::borrow::Cow::into_owned)
                .unwrap_or_default(),
            index: 0,
        },
        _ => {
            return Err(EcmaError::TypeError(format!(
                "{} is not iterable",
                vm.format_value(JsValue::from_handle(h))
            )));
        }
    };
    vm.heap.alloc(HeapObject::Iterator(JsIterator { source }))
}

/// Wraps any iterable or iterator into a `HeapObject::Iterator` handle.
fn wrap_record_handle(vm: &mut Vm, iter: JsValue) -> EcmaResult<Handle> {
    if let Some(ih) = iter.as_handle().filter(|h| h.kind() == HeapKind::Iterator) {
        if matches!(
            vm.heap.iterator(ih),
            Some(it) if matches!(it.source, IteratorSource::Record { .. })
        ) {
            return Ok(ih);
        }
        if is_builtin_source_iterator(vm, ih) {
            if let Some(next_fn) = builtin_next_override(vm, ih)? {
                let root_mark = vm.save_roots();
                vm.push_root(iter);
                vm.push_root(next_fn);
                let rec = vm.heap.alloc(HeapObject::Iterator(JsIterator {
                    source: IteratorSource::Record {
                        iter,
                        next: next_fn,
                    },
                }));
                vm.restore_roots(root_mark);
                return rec;
            }
            return Ok(ih);
        }
    }
    if let Some(gh) = iter.as_handle().filter(|h| h.kind() == HeapKind::Generator)
        && vm.is_sync_generator_intrinsic_next(gh)
    {
        return vm.heap.alloc(HeapObject::Iterator(JsIterator {
            source: IteratorSource::Wrapped(iter),
        }));
    }
    if !is_js_object(iter) {
        return Err(EcmaError::TypeError(
            "Iterator result is not an object".into(),
        ));
    }
    let root_mark = vm.save_roots();
    vm.push_root(iter);
    let next_res = vm.get_prop_ic(iter, "next", u32::MAX, 0);
    vm.restore_roots(root_mark);
    let next_fn = next_res?;
    let root_mark = vm.save_roots();
    vm.push_root(iter);
    vm.push_root(next_fn);
    let rec = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::Record {
            iter,
            next: next_fn,
        },
    }));
    vm.restore_roots(root_mark);
    rec
}

pub(crate) fn make_iterator_handle(vm: &mut Vm, val: JsValue) -> EcmaResult<Handle> {
    vm.ensure_iteration_guard();
    let Some(h) = val.as_handle() else {
        if val.is_null() {
            return Err(EcmaError::TypeError(
                "object null is not iterable (cannot read property Symbol(Symbol.iterator))".into(),
            ));
        }
        if val.is_undefined() {
            return Err(EcmaError::TypeError(
                "undefined is not iterable (cannot read property Symbol(Symbol.iterator))".into(),
            ));
        }
        return Err(EcmaError::TypeError(format!(
            "{} is not iterable",
            vm.format_value(val)
        )));
    };
    if h.kind() == HeapKind::Iterator {
        return wrap_record_handle(vm, val);
    }
    let source = match h.kind() {
        HeapKind::Array => {
            if vm.can_fast_iterate_array(h) {
                IteratorSource::Array { array: h, index: 0 }
            } else {
                let Some(key) = vm.symbol_iterator_name() else {
                    return Err(EcmaError::TypeError(format!(
                        "{} is not iterable",
                        vm.format_value(val)
                    )));
                };
                // Walk the array's REAL prototype chain (never hardcoded `array_proto`).
                let method = vm.get_prop_ic(val, &key, u32::MAX, 0)?;
                if method.is_nullish() {
                    return Err(EcmaError::TypeError(format!(
                        "{} is not iterable",
                        vm.format_value(val)
                    )));
                }
                if !Vm::is_callable_value(method) {
                    return Err(EcmaError::TypeError(
                        "Symbol.iterator is not a function".into(),
                    ));
                }
                let iter = vm.call_value(method, val, &[])?;
                return wrap_record_handle(vm, iter);
            }
        }
        HeapKind::TypedArray => IteratorSource::TypedArray { array: h, index: 0 },
        HeapKind::String => {
            if vm.cur_realm.iteration_intact & Vm::ITER_INTACT_STRING == 0
                && let Some(iter) = vm.lookup_symbol_iterator(val, false)?
            {
                return wrap_record_handle(vm, iter);
            }
            let text = vm
                .heap
                .get_string_key(h)
                .map(std::borrow::Cow::into_owned)
                .unwrap_or_default();
            IteratorSource::String { text, index: 0 }
        }
        HeapKind::Map if crate::builtins::has_default_iteration(vm, h) => {
            IteratorSource::Map { map: h, index: 0 }
        }
        HeapKind::Set if crate::builtins::has_default_iteration(vm, h) => {
            IteratorSource::Set { set: h, index: 0 }
        }
        HeapKind::Generator => IteratorSource::Wrapped(val),
        HeapKind::Object | HeapKind::Proxy => {
            if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
                return wrap_record_handle(vm, iter);
            }
            if h.kind() == HeapKind::Object
                && vm.heap.get_own_property(h, "next", &vm.shapes).is_some()
            {
                return wrap_record_handle(vm, val);
            } else {
                return Err(EcmaError::TypeError(format!(
                    "{} is not iterable",
                    vm.format_value(val)
                )));
            }
        }
        _ => {
            if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
                return wrap_record_handle(vm, iter);
            }
            return Err(EcmaError::TypeError(format!(
                "{} is not iterable",
                vm.format_value(val)
            )));
        }
    };
    vm.heap.alloc(HeapObject::Iterator(JsIterator { source }))
}

/// Eagerly collects all values from any iterable into a `Vec<JsValue>`.
pub(crate) fn collect_iterable(vm: &mut Vm, val: JsValue) -> EcmaResult<Vec<JsValue>> {
    let iter_h = make_iterator_handle(vm, val)?;
    let mut out = Vec::new();
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(iter_h));
    loop {
        match next_iterator_value(vm, iter_h) {
            Ok(Some(v)) => {
                vm.push_root(v);
                out.push(v);
            }
            Ok(None) => break,
            Err(e) => {
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
    }
    vm.restore_roots(root_mark);
    Ok(out)
}

fn is_intrinsic_iter_next(vm: &Vm, val: JsValue) -> bool {
    let Some(h) = val.as_handle().filter(|h| h.kind() == HeapKind::NativeFn) else {
        return false;
    };
    let Some(id) = vm.heap.native_fn(h) else {
        return false;
    };
    matches!(
        vm.natives.get(id.0 as usize),
        Some(crate::vm::NativeCallable::Builtin(f, _))
            if std::ptr::fn_addr_eq(*f, iter_next_method as crate::vm::BuiltinFn)
    )
}

/// Returns `true` when `iter_h` iterates a built-in collection directly.
pub(crate) fn is_builtin_source_iterator(vm: &Vm, iter_h: Handle) -> bool {
    matches!(
        vm.heap.iterator(iter_h),
        Some(it) if matches!(
            it.source,
            IteratorSource::Array { .. }
                | IteratorSource::TypedArray { .. }
                | IteratorSource::String { .. }
                | IteratorSource::Map { .. }
                | IteratorSource::Set { .. }
        )
    )
}

/// Returns the user `next` method that replaces the intrinsic one on a built-in source
/// iterator, or `None` when the engine can step `iter_h` itself.
pub(crate) fn builtin_next_override(vm: &mut Vm, iter_h: Handle) -> EcmaResult<Option<JsValue>> {
    vm.ensure_iteration_guard();
    // An iterator with own properties can shadow `next`.
    if vm.array_props_len > 0 && vm.array_props.contains_key(&iter_h) {
        let next = vm.get_prop_ic(JsValue::from_handle(iter_h), "next", u32::MAX, 0)?;
        return Ok((!is_intrinsic_iter_next(vm, next)).then_some(next));
    }
    let bit = match vm.heap.iterator(iter_h) {
        Some(it) => match it.source {
            IteratorSource::Array { .. } | IteratorSource::TypedArray { .. } => {
                Vm::ITER_INTACT_ARRAY
            }
            IteratorSource::Map { .. } => Vm::ITER_INTACT_MAP,
            IteratorSource::Set { .. } => Vm::ITER_INTACT_SET,
            IteratorSource::String { .. } => Vm::ITER_INTACT_STRING,
            _ => return Ok(None),
        },
        None => return Ok(None),
    };
    if vm.cur_realm.iteration_intact & bit != 0 {
        return Ok(None);
    }
    let next_fn = vm.get_prop_ic(JsValue::from_handle(iter_h), "next", u32::MAX, 0)?;
    if vm.is_builtin_fn_addr(next_fn, iter_next_method) {
        return Ok(None);
    }
    Ok(Some(next_fn))
}

/// Steps a built-in source iterator without allocating a result object.
///
/// The caller checks [`is_builtin_source_iterator`] and [`builtin_next_override`] first.
pub(crate) fn builtin_iter_step(vm: &mut Vm, iter_h: Handle) -> EcmaResult<(JsValue, bool)> {
    Ok(match next_iterator_value_intrinsic(vm, iter_h)? {
        Some(v) => (v.or_undefined(), false),
        None => (JsValue::undefined(), true),
    })
}

/// Reads `{ done, value }` from an iterator result object, returning `Ok(None)` when `done`
/// is truthy and `Ok(Some(value))` otherwise.
///
/// Uses a shape-mode fast path when `step` is a plain object without a dictionary or custom
/// descriptors, falling back to `vm.get_property` for inherited properties or getters.
pub(crate) fn read_iter_result_value(vm: &mut Vm, step: JsValue) -> EcmaResult<Option<JsValue>> {
    if !is_js_object(step) {
        return Err(EcmaError::TypeError(
            "Iterator result is not an object".into(),
        ));
    }
    if let Some(sh) = step.as_handle()
        && let Some(o) = vm.heap.obj(sh)
        && !o.is_dict()
        && o.shape().is_plain()
        && vm.cur_realm.global_this.as_handle() != Some(sh)
    {
        let (done_opt, val_opt) = if vm.iter_result_shape == Some(o.shape()) {
            (
                vm.heap.get_object_slot(sh, 1),
                vm.heap.get_object_slot(sh, 0),
            )
        } else {
            let shape = o.shape();
            (
                vm.shapes
                    .lookup_key(shape, vm.wk.done)
                    .and_then(|slot| vm.heap.get_object_slot(sh, slot)),
                vm.shapes
                    .lookup_key(shape, vm.wk.value)
                    .and_then(|slot| vm.heap.get_object_slot(sh, slot)),
            )
        };
        if let Some(done_val) = done_opt {
            if vm.is_truthy(done_val) {
                return Ok(None);
            }
            return match val_opt {
                Some(v) => Ok(Some(v)),
                None => Ok(Some(vm.get_property(step, "value")?)),
            };
        }
    }
    let root_mark = vm.save_roots();
    vm.push_root(step);
    let done_val = match vm.get_property(step, "done") {
        Ok(v) => v,
        Err(e) => {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    };
    if vm.is_truthy(done_val) {
        vm.restore_roots(root_mark);
        return Ok(None);
    }
    let res = vm.get_property(step, "value").map(Some);
    vm.restore_roots(root_mark);
    res
}

/// Advances a `HeapObject::Iterator` handle by one step, returning `Ok(Some(val))` or `Ok(None)`.
///
/// `GetIterator` decides fast vs generic once at loop entry; fast `IteratorSource::Array`
/// loops do not re-test `ITER_INTACT_ARRAY` per step.
pub(crate) fn next_iterator_value(vm: &mut Vm, iter_h: Handle) -> EcmaResult<Option<JsValue>> {
    vm.check_stop_signal()?;
    vm.sync_fast_array_iter(iter_h);
    if let Some((iter, next_fn)) = vm.heap.iterator(iter_h).and_then(|it| match it.source {
        IteratorSource::Record { iter, next } => Some((iter, next)),
        _ => None,
    }) {
        if !Vm::is_callable_value(next_fn) {
            return Err(EcmaError::TypeError(
                "Iterator next is not a function".into(),
            ));
        }
        let res = vm.call_value(next_fn, iter, &[])?;
        return read_iter_result_value(vm, res);
    }
    next_iterator_value_intrinsic(vm, iter_h)
}

fn next_iterator_value_intrinsic(vm: &mut Vm, iter_h: Handle) -> EcmaResult<Option<JsValue>> {
    // Strings step in place: cloning the source would copy the whole text per element.
    if let Some(it) = vm.heap.iterator_mut(iter_h)
        && let IteratorSource::String { text, index } = &mut it.source
    {
        if let Some(hex) = text.strip_prefix(crate::heap::UTF16_KEY_PREFIX) {
            let byte_off = (*index).saturating_mul(4);
            let Some(hi_str) = hex.get(byte_off..byte_off + 4) else {
                return Ok(None);
            };
            let Ok(hi) = u16::from_str_radix(hi_str, 16) else {
                return Ok(None);
            };
            if crate::heap::is_high_surrogate(hi)
                && let Some(lo_str) = hex.get(byte_off + 4..byte_off + 8)
                && let Ok(lo) = u16::from_str_radix(lo_str, 16)
                && crate::heap::is_low_surrogate(lo)
            {
                *index += 2;
                let cp = 0x10000 + (((u32::from(hi) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                if let Some(ch) = char::from_u32(cp) {
                    let mut utf8 = [0u8; 4];
                    return Ok(Some(vm.heap.alloc_string(&*ch.encode_utf8(&mut utf8))?));
                }
            }
            *index += 1;
            return if hi < 128 {
                Ok(Some(vm.get_or_alloc_ascii_char(hi as u8)?))
            } else {
                Ok(Some(JsValue::from_handle(
                    vm.heap.alloc_utf16_string(&[hi])?,
                )))
            };
        }
        let Some(ch) = text.get(*index..).and_then(|rest| rest.chars().next()) else {
            return Ok(None);
        };
        *index += ch.len_utf8();
        let mut utf8 = [0u8; 4];
        return Ok(Some(vm.heap.alloc_string(&*ch.encode_utf8(&mut utf8))?));
    }
    let src = match vm.heap.iterator(iter_h) {
        Some(it) => it.source.clone(),
        _ => return Ok(None),
    };
    match src {
        IteratorSource::Array { array, index } => {
            let has_bag = vm.array_props_len > 0 && vm.array_props.contains_key(&array);
            let len = if has_bag {
                let len_val = vm.get_property(JsValue::from_handle(array), "length")?;
                let raw = vm.to_number_checked(len_val)?;
                if raw.is_nan() || raw <= 0.0 {
                    0
                } else if raw >= 4_294_967_295.0 {
                    4_294_967_295
                } else {
                    raw.trunc() as usize
                }
            } else {
                vm.heap.array_len(array).unwrap_or(0)
            };
            if index >= len {
                return Ok(None);
            }
            let elem = if !has_bag {
                vm.heap.array(array).and_then(|a| a.get(index).copied())
            } else {
                None
            };
            if let Some(it) = vm.heap.iterator_mut(iter_h) {
                it.source = IteratorSource::Array {
                    array,
                    index: index + 1,
                };
            }
            if let Some(v) = elem
                && !v.is_empty()
            {
                return Ok(Some(v));
            }
            // Hole or array gained own properties/accessors: perform normal `Get(array, index)`.
            let arr_val = JsValue::from_handle(array);
            let v = if let Ok(i) = i32::try_from(index) {
                vm.get_index(arr_val, JsValue::from_int(i))?
            } else {
                vm.get_property(arr_val, &index.to_string())?
            };
            Ok(Some(v))
        }
        IteratorSource::TypedArray { array, index } => {
            let ta = match vm.heap.typed_array(array) {
                Some(ta) => *ta,
                _ => return Ok(None),
            };
            let len = typed_array_iter_length(&vm.heap, ta)?;
            if index < len {
                let v = crate::builtins::typed_array_get_mut(&mut vm.heap, array, index)
                    .unwrap_or_else(JsValue::undefined);
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::TypedArray {
                        array,
                        index: index + 1,
                    };
                }
                Ok(Some(v))
            } else {
                Ok(None)
            }
        }
        IteratorSource::ArrayLike {
            target,
            next_index,
            kind,
            exhausted,
        } => {
            if exhausted {
                return Ok(None);
            }
            let len = if let Some(h) = target.as_handle()
                && let Some(ta) = vm.heap.typed_array(h)
            {
                let ta = *ta;
                typed_array_iter_length(&vm.heap, ta)?
            } else {
                let len_val = vm.get_property(target, "length")?;
                let raw = vm.to_number_checked(len_val)?;
                if raw.is_nan() || raw <= 0.0 {
                    0
                } else if raw >= 9_007_199_254_740_991.0 {
                    9_007_199_254_740_991
                } else {
                    raw.trunc() as usize
                }
            };
            if next_index >= len {
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::ArrayLike {
                        target: JsValue::undefined(),
                        next_index,
                        kind,
                        exhausted: true,
                    };
                }
                return Ok(None);
            }
            if let Some(it) = vm.heap.iterator_mut(iter_h) {
                it.source = IteratorSource::ArrayLike {
                    target,
                    next_index: next_index + 1,
                    kind,
                    exhausted: false,
                };
            }
            let idx_val = Vm::number_to_value(next_index as f64);
            let out = match kind {
                ArrayIterKind::Keys => idx_val,
                ArrayIterKind::Values => vm.get_index(target, idx_val)?,
                ArrayIterKind::Entries => {
                    let elem = vm.get_index(target, idx_val)?;
                    let root_mark = vm.save_roots();
                    vm.push_root(elem);
                    let pair = vm.heap.alloc_array(vec![idx_val, elem]);
                    vm.restore_roots(root_mark);
                    JsValue::from_handle(pair?)
                }
            };
            Ok(Some(out))
        }
        // Handled in place above.
        IteratorSource::String { .. } => Ok(None),
        IteratorSource::Map { map, index } => {
            let pair = match vm.heap.map(map) {
                Some(m) => m.entries.next_from(index).map(|(next, &e)| (next, e)),
                _ => None,
            };
            if let Some((next, (k, v))) = pair {
                let arr = vm
                    .heap
                    .alloc_inline_array_bits(&[k.to_bits(), v.to_bits()])?;
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::Map { map, index: next };
                }
                Ok(Some(JsValue::from_handle(arr)))
            } else {
                Ok(None)
            }
        }
        IteratorSource::Set { set, index } => {
            let elem = match vm.heap.js_set(set) {
                Some(s) => s.entries.next_from(index).map(|(next, &v)| (next, v)),
                _ => None,
            };
            if let Some((next, v)) = elem {
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::Set { set, index: next };
                }
                Ok(Some(v))
            } else {
                Ok(None)
            }
        }
        // Only `IteratorNext` and the async iterator protocol step this source.
        IteratorSource::AsyncFromSync { .. } => Err(EcmaError::TypeError(
            "Expected a synchronous iterator".into(),
        )),
        IteratorSource::Record { iter, next } => {
            if !Vm::is_callable_value(next) {
                return Err(EcmaError::TypeError(
                    "Iterator next is not a function".into(),
                ));
            }
            let step = vm.call_value(next, iter, &[])?;
            read_iter_result_value(vm, step)
        }
        IteratorSource::Wrapped(val) => {
            let Some(wh) = val.as_handle() else {
                return Ok(None);
            };
            if wh.kind() == HeapKind::Generator && vm.is_sync_generator_intrinsic_next(wh) {
                let (v, done) = vm.resume_generator_raw(wh, JsValue::undefined(), None)?;
                return Ok(if done { None } else { Some(v) });
            }
            let step = if wh.kind() == HeapKind::Generator
                && matches!(
                    vm.heap.generator(wh),
                    Some(g) if g.is_async
                ) {
                vm.resume_generator(wh, JsValue::undefined(), None)?
            } else {
                let next_fn = match vm.own_data_fast(wh, vm.wk.next) {
                    Some(f) => f,
                    None => vm.get_prop_ic(val, "next", u32::MAX, 0)?,
                };
                if next_fn.is_undefined() {
                    return Err(EcmaError::TypeError(
                        "Iterator missing next() method".into(),
                    ));
                }
                vm.call_value(next_fn, val, &[])?
            };
            read_iter_result_value(vm, step)
        }
        IteratorSource::MapOp {
            source,
            callback,
            index,
        } => {
            let Some(v) = next_iterator_value(vm, source)? else {
                return Ok(None);
            };
            if let Some(it) = vm.heap.iterator_mut(iter_h) {
                it.source = IteratorSource::MapOp {
                    source,
                    callback,
                    index: index + 1,
                };
            }
            match vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(index as i32)],
            ) {
                Ok(mapped) => Ok(Some(mapped)),
                Err(e) => iterator_close_abrupt(vm, JsValue::from_handle(source), e),
            }
        }
        IteratorSource::FilterOp {
            source,
            callback,
            mut index,
        } => loop {
            let Some(v) = next_iterator_value(vm, source)? else {
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::FilterOp {
                        source,
                        callback,
                        index,
                    };
                }
                return Ok(None);
            };
            let cur_idx = index;
            index += 1;
            let root_mark = vm.save_roots();
            vm.push_root(v);
            let keep = match vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(cur_idx as i32)],
            ) {
                Ok(k) => k,
                Err(e) => {
                    vm.restore_roots(root_mark);
                    return iterator_close_abrupt(vm, JsValue::from_handle(source), e);
                }
            };
            vm.restore_roots(root_mark);
            if vm.is_truthy(keep) {
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::FilterOp {
                        source,
                        callback,
                        index,
                    };
                }
                return Ok(Some(v));
            }
        },
        IteratorSource::TakeOp { source, remaining } => {
            if remaining == 0 {
                iterator_close_value(vm, JsValue::from_handle(source))?;
                return Ok(None);
            }
            let Some(v) = next_iterator_value(vm, source)? else {
                return Ok(None);
            };
            if let Some(it) = vm.heap.iterator_mut(iter_h) {
                it.source = IteratorSource::TakeOp {
                    source,
                    remaining: remaining - 1,
                };
            }
            Ok(Some(v))
        }
        IteratorSource::DropOp {
            source,
            mut remaining,
        } => {
            while remaining > 0 {
                let wrapped_non_gen = match vm.heap.iterator(source) {
                    Some(it) => match it.source {
                        IteratorSource::Wrapped(val) => val
                            .as_handle()
                            .filter(|wh| wh.kind() != HeapKind::Generator)
                            .map(|_| val),
                        IteratorSource::Record { iter, .. } => iter
                            .as_handle()
                            .filter(|wh| wh.kind() != HeapKind::Generator)
                            .map(|_| iter),
                        _ => None,
                    },
                    _ => None,
                };
                let has_more = if let Some(val) = wrapped_non_gen {
                    let next_fn = vm.get_prop_ic(val, "next", u32::MAX, 0)?;
                    if next_fn.is_undefined() {
                        return Err(EcmaError::TypeError(
                            "Iterator missing next() method".into(),
                        ));
                    }
                    let step = vm.call_value(next_fn, val, &[])?;
                    if !is_js_object(step) {
                        return Err(EcmaError::TypeError(
                            "Iterator result is not an object".into(),
                        ));
                    }
                    let done_val = vm.get_prop_ic(step, "done", u32::MAX, 0)?;
                    !vm.is_truthy(done_val)
                } else {
                    next_iterator_value(vm, source)?.is_some()
                };
                if !has_more {
                    if let Some(it) = vm.heap.iterator_mut(iter_h) {
                        it.source = IteratorSource::DropOp {
                            source,
                            remaining: 0,
                        };
                    }
                    return Ok(None);
                }
                remaining -= 1;
            }
            if let Some(it) = vm.heap.iterator_mut(iter_h) {
                it.source = IteratorSource::DropOp {
                    source,
                    remaining: 0,
                };
            }
            next_iterator_value(vm, source)
        }
        IteratorSource::FlatMapOp {
            source,
            callback,
            mut index,
            mut inner,
        } => {
            let root_mark = vm.save_roots();
            vm.push_root(JsValue::from_handle(iter_h));
            vm.push_root(JsValue::from_handle(source));
            vm.push_root(callback);
            let res = loop {
                let iter_mark = vm.save_roots();
                if let Some(in_val) = inner {
                    vm.push_root(in_val);
                    let in_h = match make_iterator_handle(vm, in_val) {
                        Ok(h) => h,
                        Err(e) => {
                            vm.restore_roots(iter_mark);
                            break iterator_close_abrupt(vm, JsValue::from_handle(source), e);
                        }
                    };
                    vm.push_root(JsValue::from_handle(in_h));
                    match next_iterator_value(vm, in_h) {
                        Ok(Some(v)) => {
                            if let Some(it) = vm.heap.iterator_mut(iter_h) {
                                it.source = IteratorSource::FlatMapOp {
                                    source,
                                    callback,
                                    index,
                                    inner: Some(JsValue::from_handle(in_h)),
                                };
                            }
                            vm.restore_roots(iter_mark);
                            break Ok(Some(v));
                        }
                        Ok(None) => {}
                        Err(e) => {
                            vm.restore_roots(iter_mark);
                            break iterator_close_abrupt(vm, JsValue::from_handle(source), e);
                        }
                    }
                    vm.restore_roots(iter_mark);
                }
                let Some(outer_v) = (match next_iterator_value(vm, source) {
                    Ok(opt) => opt,
                    Err(e) => break Err(e),
                }) else {
                    if let Some(it) = vm.heap.iterator_mut(iter_h) {
                        it.source = IteratorSource::FlatMapOp {
                            source,
                            callback,
                            index,
                            inner: None,
                        };
                    }
                    break Ok(None);
                };
                let cur_idx = index;
                index += 1;
                let mapped = match vm.call_value(
                    callback,
                    JsValue::undefined(),
                    &[outer_v, JsValue::from_int(cur_idx as i32)],
                ) {
                    Ok(m) => m,
                    Err(e) => break iterator_close_abrupt(vm, JsValue::from_handle(source), e),
                };
                if !is_js_object(mapped) {
                    break iterator_close_abrupt(
                        vm,
                        JsValue::from_handle(source),
                        EcmaError::TypeError(
                            "Iterator.flatMap mapper must return an object".into(),
                        ),
                    );
                }
                vm.push_root(mapped);
                let in_h = match get_iterator_flattenable_handle(vm, mapped) {
                    Ok(h) => h,
                    Err(e) => {
                        vm.restore_roots(iter_mark);
                        break iterator_close_abrupt(vm, JsValue::from_handle(source), e);
                    }
                };
                let in_val = JsValue::from_handle(in_h);
                if let Some(it) = vm.heap.iterator_mut(iter_h) {
                    it.source = IteratorSource::FlatMapOp {
                        source,
                        callback,
                        index,
                        inner: Some(in_val),
                    };
                }
                vm.restore_roots(iter_mark);
                inner = Some(in_val);
            };
            vm.restore_roots(root_mark);
            res
        }
    }
}

fn require_iter_handle(vm: &mut Vm, this: JsValue) -> EcmaResult<Handle> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Iterator method called on non-object".into(),
        ));
    };
    if h.kind() == HeapKind::Iterator {
        return Ok(h);
    }
    if matches!(h.kind(), HeapKind::Object | HeapKind::Proxy) {
        // ES2025 GetIteratorDirect(O): read `next` directly once without requiring `[Symbol.iterator]`.
        let root_mark = vm.save_roots();
        vm.push_root(this);
        let res = (|| -> EcmaResult<Handle> {
            let next_method = vm.get_prop_ic(this, "next", u32::MAX, 0)?;
            vm.push_root(next_method);
            let proto = iterator_proto_handle(vm);
            let wrapper = vm.heap.alloc_object(proto)?;
            vm.push_root(JsValue::from_handle(wrapper));
            let next_fn = vm.alloc_builtin(wrap_for_valid_iterator_next)?;
            vm.push_root(next_fn);
            let _ = vm
                .heap
                .set_property(wrapper, "next", next_fn, &mut vm.shapes)?;
            let return_fn = vm.alloc_builtin(wrap_for_valid_iterator_return)?;
            vm.push_root(return_fn);
            let _ = vm
                .heap
                .set_property(wrapper, "return", return_fn, &mut vm.shapes)?;
            let _ = vm
                .heap
                .set_property(wrapper, ITER_FROM_TARGET, this, &mut vm.shapes)?;
            let _ = vm
                .heap
                .set_property(wrapper, ITER_FROM_NEXT, next_method, &mut vm.shapes)?;
            vm.heap.alloc(HeapObject::Iterator(JsIterator {
                source: IteratorSource::Wrapped(JsValue::from_handle(wrapper)),
            }))
        })();
        vm.restore_roots(root_mark);
        return res;
    }
    make_iterator_handle(vm, this)
}

const ITER_FROM_TARGET: &str = "\0[[Iterated]]";
const ITER_FROM_NEXT: &str = "\0[[NextMethod]]";
const ITER_CONCAT_ITEMS: &str = "\0[[ConcatItems]]";
const ITER_CONCAT_METHODS: &str = "\0[[ConcatMethods]]";
const ITER_CONCAT_INDEX: &str = "\0[[ConcatIndex]]";
const ITER_CONCAT_INNER: &str = "\0[[ConcatInner]]";

fn iterator_proto_handle(vm: &mut Vm) -> Option<Handle> {
    vm.cur_realm
        .globals
        .get("Iterator")
        .copied()
        .and_then(|ctor| vm.get_prop_ic(ctor, "prototype", u32::MAX, 0).ok())
        .and_then(|v| v.as_handle())
}

fn iterator_helper_proto_handle(vm: &mut Vm) -> Option<Handle> {
    let iter_proto = iterator_proto_handle(vm)?;
    vm.heap
        .get_own_property(iter_proto, ITER_HELPER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
        .or(Some(iter_proto))
}

fn wrap_for_valid_iterator_proto_handle(vm: &mut Vm) -> Option<Handle> {
    let iter_proto = iterator_proto_handle(vm)?;
    vm.heap
        .get_own_property(iter_proto, WRAP_FOR_VALID_ITER_PROTO_KEY, &vm.shapes)
        .and_then(|v| v.as_handle())
        .or(Some(iter_proto))
}

fn is_js_object(val: JsValue) -> bool {
    val.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    })
}

fn is_iterator_instance(vm: &Vm, h: Handle) -> bool {
    if matches!(h.kind(), HeapKind::Iterator | HeapKind::Generator) {
        return true;
    }
    let Some(iter_proto) = vm.cur_realm.iterator_proto else {
        return false;
    };
    let mut cur = match vm.heap.obj(h) {
        Some(o) => o.proto(),
        _ => return false,
    };
    for _ in 0..64 {
        let Some(p) = cur else {
            return false;
        };
        if p == iter_proto {
            return true;
        }
        cur = match vm.heap.obj(p) {
            Some(o) => o.proto(),
            _ => return false,
        };
    }
    false
}

fn iterator_from(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(h) = val.as_handle() else {
        return Err(EcmaError::TypeError(
            "Iterator.from requires an object or string".into(),
        ));
    };
    let is_string = h.kind() == HeapKind::String;
    if !is_string && !is_js_object(val) {
        return Err(EcmaError::TypeError(
            "Iterator.from requires an object or string".into(),
        ));
    }
    if is_iterator_instance(vm, h) {
        return Ok(val);
    }
    let target = if is_string {
        let sym_key = vm
            .cur_realm
            .globals
            .get("Symbol")
            .copied()
            .and_then(|ctor| vm.get_prop_ic(ctor, "iterator", u32::MAX, 0).ok())
            .filter(|sym| !sym.is_undefined())
            .map(|sym| vm.to_property_key(sym).into_owned());
        if let Some(key) = sym_key.as_deref() {
            let method = vm.get_prop_ic(val, key, u32::MAX, 0)?;
            if method.is_nullish() {
                return Err(EcmaError::TypeError(
                    "Iterator.from string is not iterable".into(),
                ));
            }
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.iterator is not a function".into(),
                ));
            }
            let iter = vm.call_value(method, val, &[])?;
            let Some(ih) = iter.as_handle().filter(|_| is_js_object(iter)) else {
                return Err(EcmaError::TypeError(
                    "Iterator result is not an object".into(),
                ));
            };
            if is_iterator_instance(vm, ih) {
                return Ok(iter);
            }
            iter
        } else {
            let iter_h = make_iterator_handle(vm, val)?;
            return Ok(JsValue::from_handle(iter_h));
        }
    } else if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
        let Some(ih) = iter.as_handle().filter(|_| is_js_object(iter)) else {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        };
        if is_iterator_instance(vm, ih) {
            return Ok(iter);
        }
        iter
    } else {
        val
    };
    let root_mark = vm.save_roots();
    vm.push_root(target);
    let res = (|| -> EcmaResult<JsValue> {
        let next_method = vm.get_prop_ic(target, "next", u32::MAX, 0)?;
        vm.push_root(next_method);
        let proto = wrap_for_valid_iterator_proto_handle(vm);
        let wrapper = vm.heap.alloc_object(proto)?;
        vm.push_root(JsValue::from_handle(wrapper));
        let _ = vm
            .heap
            .set_property(wrapper, ITER_FROM_TARGET, target, &mut vm.shapes)?;
        let _ = vm
            .heap
            .set_property(wrapper, ITER_FROM_NEXT, next_method, &mut vm.shapes)?;
        Ok(JsValue::from_handle(wrapper))
    })();
    vm.restore_roots(root_mark);
    res
}

fn wrap_for_valid_iterator_next(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible WrapForValidIterator".into(),
        ));
    };
    let Some(target) = vm.heap.get_own_property(h, ITER_FROM_TARGET, &vm.shapes) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible WrapForValidIterator".into(),
        ));
    };
    let next_method = vm
        .heap
        .get_own_property(h, ITER_FROM_NEXT, &vm.shapes)
        .unwrap_or_else(JsValue::undefined);
    vm.call_value(next_method, target, &[])
}

fn wrap_for_valid_iterator_return(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "return method called on incompatible WrapForValidIterator".into(),
        ));
    };
    let Some(target) = vm.heap.get_own_property(h, ITER_FROM_TARGET, &vm.shapes) else {
        return Err(EcmaError::TypeError(
            "return method called on incompatible WrapForValidIterator".into(),
        ));
    };
    let return_method = vm.get_prop_ic(target, "return", u32::MAX, 0)?;
    if return_method.is_nullish() {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    if !Vm::is_callable_value(return_method) {
        return Err(EcmaError::TypeError(
            "Iterator return method is not a function".into(),
        ));
    }
    vm.call_value(return_method, target, &[])
}

fn iterator_concat(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let sym_key = vm
        .cur_realm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|ctor| vm.get_prop_ic(ctor, "iterator", u32::MAX, 0).ok())
        .filter(|sym| !sym.is_undefined())
        .map(|sym| vm.to_property_key(sym).into_owned());
    let root_mark = vm.save_roots();
    let res = (|| -> EcmaResult<JsValue> {
        let mut items = Vec::with_capacity(args.len());
        let mut methods = Vec::with_capacity(args.len());
        for &item in args {
            if !is_js_object(item) {
                return Err(EcmaError::TypeError(
                    "Iterator.concat argument is not an object".into(),
                ));
            }
            let Some(key) = sym_key.as_deref() else {
                return Err(EcmaError::TypeError(format!(
                    "{} is not iterable",
                    vm.format_value(item)
                )));
            };
            let method = vm.get_prop_ic(item, key, u32::MAX, 0)?;
            if method.is_nullish() {
                return Err(EcmaError::TypeError(format!(
                    "{} is not iterable",
                    vm.format_value(item)
                )));
            }
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.iterator is not a function".into(),
                ));
            }
            vm.push_root(item);
            vm.push_root(method);
            items.push(item);
            methods.push(method);
        }
        let items_arr = vm.heap.alloc_array(items)?;
        vm.push_root(JsValue::from_handle(items_arr));
        let methods_arr = vm.heap.alloc_array(methods)?;
        vm.push_root(JsValue::from_handle(methods_arr));
        let proto = iterator_helper_proto_handle(vm);
        let wrapper = vm.heap.alloc_object(proto)?;
        vm.push_root(JsValue::from_handle(wrapper));
        let _ = vm.heap.set_property(
            wrapper,
            ITER_CONCAT_ITEMS,
            JsValue::from_handle(items_arr),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_CONCAT_METHODS,
            JsValue::from_handle(methods_arr),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_CONCAT_INDEX,
            JsValue::from_f64(0.0),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_CONCAT_INNER,
            JsValue::undefined(),
            &mut vm.shapes,
        )?;
        Ok(JsValue::from_handle(wrapper))
    })();
    vm.restore_roots(root_mark);
    res
}

fn complete_iterator_concat(vm: &mut Vm, wh: Handle) {
    let _ = vm
        .heap
        .set_property(wh, ITER_CONCAT_INNER, JsValue::undefined(), &mut vm.shapes);
    let _ = vm
        .heap
        .set_property(wh, ITER_CONCAT_ITEMS, JsValue::undefined(), &mut vm.shapes);
    let _ = vm.heap.set_property(
        wh,
        ITER_CONCAT_METHODS,
        JsValue::undefined(),
        &mut vm.shapes,
    );
}

fn iter_symbol_iterator(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

fn get_iterator_flattenable_handle(vm: &mut Vm, obj: JsValue) -> EcmaResult<Handle> {
    let sym_key = vm
        .cur_realm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|ctor| vm.get_prop_ic(ctor, "iterator", u32::MAX, 0).ok())
        .filter(|sym| !sym.is_undefined())
        .map(|sym| vm.to_property_key(sym).into_owned());
    let iterator = if let Some(key) = sym_key.as_deref() {
        let method = vm.get_prop_ic(obj, key, u32::MAX, 0)?;
        if method.is_nullish() {
            obj
        } else if !Vm::is_callable_value(method) {
            return Err(EcmaError::TypeError(
                "Symbol.iterator is not a function".into(),
            ));
        } else {
            let it = vm.call_value(method, obj, &[])?;
            if !is_js_object(it) {
                return Err(EcmaError::TypeError(
                    "Iterator method returned a non-object".into(),
                ));
            }
            it
        }
    } else {
        obj
    };
    require_iter_handle(vm, iterator)
}

fn setter_that_ignores_prototype_properties(
    vm: &mut Vm,
    this: JsValue,
    key: &str,
    value: JsValue,
) -> EcmaResult<JsValue> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Cannot set property on non-object".into(),
        ));
    }
    let home = iterator_proto_handle(vm);
    let Some(this_h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Cannot set property on non-object".into(),
        ));
    };
    if home == Some(this_h) {
        return Err(EcmaError::TypeError(
            "Cannot assign to read only property".into(),
        ));
    }
    if vm.heap.get_own_property(this_h, key, &vm.shapes).is_none() {
        if !vm.heap.is_extensible(this_h) {
            return Err(EcmaError::TypeError("Cannot define property".into()));
        }
        let attrs = crate::property::PropertyAttributes::new(true, true, true);
        let desc = crate::property::PropertyDescriptor::data(attrs);
        let _ = vm
            .heap
            .define_property(this_h, key, value, desc, &mut vm.shapes)?;
    } else {
        vm.set_prop_ic(this, key, value, u32::MAX, 0)?;
    }
    Ok(JsValue::undefined())
}

fn iter_proto_constructor_get(
    vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    Ok(vm
        .cur_realm
        .globals
        .get("Iterator")
        .copied()
        .unwrap_or_else(JsValue::undefined))
}

fn iter_proto_constructor_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    setter_that_ignores_prototype_properties(vm, this, "constructor", val)
}

fn iter_proto_to_string_tag_get(
    vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    vm.heap.alloc_string("Iterator")
}

fn iter_proto_to_string_tag_set(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let key = vm
        .cur_realm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|sym_ctor| vm.get_prop_ic(sym_ctor, "toStringTag", u32::MAX, 0).ok())
        .filter(|v| !v.is_undefined())
        .map(|v| vm.to_property_key(v).into_owned());
    if let Some(k) = key.as_deref() {
        setter_that_ignores_prototype_properties(vm, this, k, val)
    } else {
        Ok(JsValue::undefined())
    }
}

fn iter_symbol_dispose(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let return_method = vm.get_prop_ic(this, "return", u32::MAX, 0)?;
    if !return_method.is_nullish() {
        if !Vm::is_callable_value(return_method) {
            return Err(EcmaError::TypeError(
                "Iterator return method is not a function".into(),
            ));
        }
        let _ = vm.call_value(return_method, this, &[])?;
    }
    Ok(JsValue::undefined())
}

fn iterator_concat_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible Iterator".into(),
        ));
    };
    let _exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let items_val = vm.get_prop_ic(this, ITER_CONCAT_ITEMS, u32::MAX, 0)?;
    let methods_val = vm.get_prop_ic(this, ITER_CONCAT_METHODS, u32::MAX, 0)?;
    let Some(items_h) = items_val.as_handle() else {
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    let Some(methods_h) = methods_val.as_handle() else {
        return make_iter_result(vm, JsValue::undefined(), true);
    };
    loop {
        let inner = vm.get_prop_ic(this, ITER_CONCAT_INNER, u32::MAX, 0)?;
        if !inner.is_undefined() {
            let next_fn = match vm.get_prop_ic(inner, "next", u32::MAX, 0) {
                Ok(f) => f,
                Err(e) => {
                    complete_iterator_concat(vm, wh);
                    return Err(e);
                }
            };
            let step = match vm.call_value(next_fn, inner, &[]) {
                Ok(s) => s,
                Err(e) => {
                    complete_iterator_concat(vm, wh);
                    return Err(e);
                }
            };
            if !is_js_object(step) {
                complete_iterator_concat(vm, wh);
                return Err(EcmaError::TypeError(
                    "Iterator result is not an object".into(),
                ));
            }
            let step_rm = vm.save_roots();
            vm.push_root(step);
            let done_val = match vm.get_prop_ic(step, "done", u32::MAX, 0) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(step_rm);
                    complete_iterator_concat(vm, wh);
                    return Err(e);
                }
            };
            if !vm.is_truthy(done_val) {
                let value = match vm.get_prop_ic(step, "value", u32::MAX, 0) {
                    Ok(v) => v,
                    Err(e) => {
                        vm.restore_roots(step_rm);
                        complete_iterator_concat(vm, wh);
                        return Err(e);
                    }
                };
                vm.restore_roots(step_rm);
                return make_iter_result(vm, value, false);
            }
            vm.restore_roots(step_rm);
            let _ = vm.heap.set_property(
                wh,
                ITER_CONCAT_INNER,
                JsValue::undefined(),
                &mut vm.shapes,
            )?;
        }
        let idx = vm
            .get_prop_ic(this, ITER_CONCAT_INDEX, u32::MAX, 0)
            .map(|v| vm.to_number(v) as usize)
            .unwrap_or(0);
        let item = match vm.heap.array(items_h) {
            Some(a) => a.get(idx).copied(),
            _ => None,
        };
        let method = match vm.heap.array(methods_h) {
            Some(a) => a.get(idx).copied(),
            _ => None,
        };
        let (Some(item), Some(method)) = (item, method) else {
            return make_iter_result(vm, JsValue::undefined(), true);
        };
        let _ = vm.heap.set_property(
            wh,
            ITER_CONCAT_INDEX,
            JsValue::from_f64((idx + 1) as f64),
            &mut vm.shapes,
        )?;
        let iter = match vm.call_value(method, item, &[]) {
            Ok(it) => it,
            Err(e) => {
                complete_iterator_concat(vm, wh);
                return Err(e);
            }
        };
        if !is_js_object(iter) {
            complete_iterator_concat(vm, wh);
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        let _ = vm
            .heap
            .set_property(wh, ITER_CONCAT_INNER, iter, &mut vm.shapes)?;
    }
}

fn iterator_close_abrupt<T>(vm: &mut Vm, target: JsValue, orig_err: EcmaError) -> EcmaResult<T> {
    let saved_exc = vm.pending_exception.take();
    let root_mark = vm.save_roots();
    if let Some(exc) = saved_exc {
        vm.push_root(exc);
    }
    let _ = iterator_close_value(vm, target);
    vm.restore_roots(root_mark);
    vm.pending_exception = saved_exc;
    Err(orig_err)
}

fn require_iter_and_callback(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    msg: &'static str,
) -> EcmaResult<(Handle, JsValue)> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator method called on non-object".into(),
        ));
    }
    let callback = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(callback) {
        return iterator_close_abrupt(vm, this, EcmaError::TypeError(msg.into()));
    }
    let source = require_iter_handle(vm, this)?;
    Ok((source, callback))
}

fn require_direct_and_callback(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    msg: &'static str,
) -> EcmaResult<(JsValue, JsValue)> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator method called on non-object".into(),
        ));
    }
    let callback = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(callback) {
        return iterator_close_abrupt(vm, this, EcmaError::TypeError(msg.into()));
    }
    let next_method = get_direct_next_method(vm, this)?;
    Ok((next_method, callback))
}

fn iterator_close_value(vm: &mut Vm, target: JsValue) -> EcmaResult<()> {
    let Some(th) = target.as_handle() else {
        return Ok(());
    };
    if th.kind() == HeapKind::Iterator {
        let is_builtin_no_return = matches!(
            vm.heap.iterator(th),
            Some(it)
                if matches!(
                    it.source,
                    IteratorSource::Array { .. }
                        | IteratorSource::ArrayLike { .. }
                        | IteratorSource::TypedArray { .. }
                        | IteratorSource::String { .. }
                        | IteratorSource::Map { .. }
                        | IteratorSource::Set { .. }
                )
        );
        if !is_builtin_no_return {
            let src = match vm.heap.iterator_mut(th) {
                Some(it) => std::mem::replace(
                    &mut it.source,
                    IteratorSource::Wrapped(JsValue::undefined()),
                ),
                _ => return Ok(()),
            };
            match src {
                IteratorSource::Wrapped(val) => {
                    if !val.is_undefined() {
                        iterator_close_value(vm, val)?;
                    }
                }
                IteratorSource::Record { iter, .. } => {
                    if !iter.is_undefined() {
                        iterator_close_value(vm, iter)?;
                    }
                }
                IteratorSource::AsyncFromSync { sync, .. } => {
                    iterator_close_value(vm, sync)?;
                }
                IteratorSource::MapOp { source, .. }
                | IteratorSource::FilterOp { source, .. }
                | IteratorSource::TakeOp { source, .. }
                | IteratorSource::DropOp { source, .. } => {
                    iterator_close_value(vm, JsValue::from_handle(source))?;
                }
                IteratorSource::FlatMapOp { source, inner, .. } => {
                    let rm = vm.save_roots();
                    vm.push_root(JsValue::from_handle(source));
                    if let Some(in_val) = inner
                        && let Err(e) = iterator_close_value(vm, in_val)
                    {
                        let res = iterator_close_abrupt(vm, JsValue::from_handle(source), e);
                        vm.restore_roots(rm);
                        return res;
                    }
                    let res = iterator_close_value(vm, JsValue::from_handle(source));
                    vm.restore_roots(rm);
                    res?;
                }
                IteratorSource::Array { .. }
                | IteratorSource::ArrayLike { .. }
                | IteratorSource::TypedArray { .. }
                | IteratorSource::String { .. }
                | IteratorSource::Map { .. }
                | IteratorSource::Set { .. } => {}
            }
            return Ok(());
        }
    }
    let return_method = vm.get_prop_ic(target, "return", u32::MAX, 0)?;
    if !return_method.is_nullish() {
        if let Some(id) = return_method.as_handle().and_then(|h| vm.heap.native_fn(h))
            && let Some(crate::vm::NativeCallable::Builtin(f, _)) = vm.natives.get(id.0 as usize)
            && std::ptr::fn_addr_eq(*f, iter_return_method as crate::vm::BuiltinFn)
        {
            return Ok(());
        }
        if !Vm::is_callable_value(return_method) {
            return Err(EcmaError::TypeError(
                "Iterator return method is not a function".into(),
            ));
        }
        let res = vm.call_value(return_method, target, &[])?;
        if !is_js_object(res) {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
    }
    Ok(())
}

fn iterator_concat_return(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "return method called on incompatible Iterator".into(),
        ));
    };
    let _exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let inner = vm.get_prop_ic(this, ITER_CONCAT_INNER, u32::MAX, 0)?;
    let _ = vm
        .heap
        .set_property(wh, ITER_CONCAT_INNER, JsValue::undefined(), &mut vm.shapes)?;
    let _ = vm
        .heap
        .set_property(wh, ITER_CONCAT_ITEMS, JsValue::undefined(), &mut vm.shapes)?;
    let _ = vm.heap.set_property(
        wh,
        ITER_CONCAT_METHODS,
        JsValue::undefined(),
        &mut vm.shapes,
    )?;
    if !inner.is_undefined() {
        iterator_close_value(vm, inner)?;
    }
    make_iter_result(vm, JsValue::undefined(), true)
}

pub(crate) fn iter_next_method(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    if let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object)
        && vm
            .heap
            .get_own_property(wh, ITER_CONCAT_ITEMS, &vm.shapes)
            .is_some()
    {
        return iterator_concat_next(vm, this, _args);
    }
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Iterator) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible Iterator".into(),
        ));
    };
    if ACTIVE_ITER_HELPERS.with(|s| s.borrow().contains(&h)) {
        return Err(EcmaError::TypeError(
            "Generator is already executing".into(),
        ));
    }
    let is_helper = matches!(
        vm.heap.iterator(h),
        Some(it) if is_iter_helper(&it.source)
    );
    let _exec_guard = if is_helper {
        Some(ActiveIterHelperGuard::enter(h)?)
    } else {
        None
    };
    match next_iterator_value_intrinsic(vm, h) {
        Ok(Some(v)) => {
            if is_helper {
                mark_iter_helper_started(h);
            }
            make_iter_result(vm, v, false)
        }
        Ok(None) => {
            if is_helper {
                clear_iter_helper_started(h);
                if let Some(it) = vm.heap.iterator_mut(h) {
                    it.source = IteratorSource::Wrapped(JsValue::undefined());
                }
            }
            make_iter_result(vm, JsValue::undefined(), true)
        }
        Err(e) => {
            if is_helper {
                clear_iter_helper_started(h);
                if let Some(it) = vm.heap.iterator_mut(h) {
                    it.source = IteratorSource::Wrapped(JsValue::undefined());
                }
            }
            Err(e)
        }
    }
}

fn iter_return_method(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object)
        && vm
            .heap
            .get_own_property(wh, ITER_CONCAT_ITEMS, &vm.shapes)
            .is_some()
    {
        return iterator_concat_return(vm, this, _args);
    }
    let Some(h) = this.as_handle().filter(|h| h.kind() == HeapKind::Iterator) else {
        return Err(EcmaError::TypeError(
            "return method called on incompatible Iterator".into(),
        ));
    };
    if ACTIVE_ITER_HELPERS.with(|s| s.borrow().contains(&h)) {
        return Err(EcmaError::TypeError(
            "Generator is already executing".into(),
        ));
    }
    let is_helper = matches!(
        vm.heap.iterator(h),
        Some(it) if is_iter_helper(&it.source)
    );
    let was_started = is_helper && STARTED_ITER_HELPERS.with(|s| s.borrow().contains(&h));
    let _exec_guard = if was_started {
        Some(ActiveIterHelperGuard::enter(h)?)
    } else {
        None
    };
    if is_helper {
        clear_iter_helper_started(h);
    }
    iterator_close_value(vm, JsValue::from_handle(h))?;
    make_iter_result(vm, JsValue::undefined(), true)
}

fn iter_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (source, callback) =
        require_iter_and_callback(vm, this, args, "Iterator.map requires a callback")?;
    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(source));
    vm.push_root(callback);
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::MapOp {
            source,
            callback,
            index: 0,
        },
    }));
    vm.restore_roots(mark);
    let h = h?;
    clear_iter_helper_started(h);
    Ok(JsValue::from_handle(h))
}

fn iter_filter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (source, callback) =
        require_iter_and_callback(vm, this, args, "Iterator.filter requires a callback")?;
    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(source));
    vm.push_root(callback);
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::FilterOp {
            source,
            callback,
            index: 0,
        },
    }));
    vm.restore_roots(mark);
    let h = h?;
    clear_iter_helper_started(h);
    Ok(JsValue::from_handle(h))
}

fn require_iter_limit(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    method_name: &str,
) -> EcmaResult<(Handle, usize)> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator method called on non-object".into(),
        ));
    }
    let limit_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let n = match vm.to_number_checked(limit_arg) {
        Ok(n) => n,
        Err(e) => return iterator_close_abrupt(vm, this, e),
    };
    if n.is_nan() {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::RangeError(format!(
                "Iterator.{method_name} limit must be a non-negative number"
            )),
        );
    }
    if n.is_finite() && n > MAX_SAFE_INTEGER {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::RangeError(format!(
                "Iterator.{method_name} limit must be a safe integer"
            )),
        );
    }
    let integer_limit = n.trunc();
    if integer_limit < 0.0 {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::RangeError(format!(
                "Iterator.{method_name} limit must be a non-negative number"
            )),
        );
    }
    let remaining = if integer_limit.is_infinite() {
        usize::MAX
    } else {
        integer_limit as usize
    };
    let source = require_iter_handle(vm, this)?;
    Ok((source, remaining))
}

fn iter_take(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (source, remaining) = require_iter_limit(vm, this, args, "take")?;
    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(source));
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::TakeOp { source, remaining },
    }));
    vm.restore_roots(mark);
    let h = h?;
    clear_iter_helper_started(h);
    Ok(JsValue::from_handle(h))
}

fn iter_drop(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (source, remaining) = require_iter_limit(vm, this, args, "drop")?;
    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(source));
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::DropOp { source, remaining },
    }));
    vm.restore_roots(mark);
    let h = h?;
    clear_iter_helper_started(h);
    Ok(JsValue::from_handle(h))
}

fn iter_join(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator.prototype.join called on non-object".into(),
        ));
    }
    let sep_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let sep = if sep_arg.is_undefined() {
        ",".to_owned()
    } else {
        match vm.to_js_string(sep_arg) {
            Ok(s) => s,
            Err(e) => return iterator_close_abrupt(vm, this, e),
        }
    };
    let next_method = get_direct_next_method(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    let mut out = String::new();
    let mut first = true;
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = step_direct_iterator(vm, this, next_method)? {
            if first {
                first = false;
            } else {
                out.push_str(&sep);
            }
            if !v.is_undefined() && !v.is_null() {
                let s = match vm.to_js_string(v) {
                    Ok(s) => s,
                    Err(e) => return iterator_close_abrupt(vm, this, e),
                };
                out.push_str(&s);
            }
        }
        vm.heap.alloc_string(out)
    })();
    vm.restore_roots(root_mark);
    res
}

fn iter_flat_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (source, callback) =
        require_iter_and_callback(vm, this, args, "Iterator.flatMap requires a callback")?;
    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(source));
    vm.push_root(callback);
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::FlatMapOp {
            source,
            callback,
            index: 0,
            inner: None,
        },
    }));
    vm.restore_roots(mark);
    let h = h?;
    clear_iter_helper_started(h);
    Ok(JsValue::from_handle(h))
}

fn iter_reduce(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (next_method, callback) =
        require_direct_and_callback(vm, this, args, "Iterator.reduce requires a callback")?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    vm.push_root(callback);
    let mut index = 0i32;
    let res = (|| -> EcmaResult<JsValue> {
        let mut acc = if let Some(init) = args.get(1).copied() {
            init
        } else if let Some(first) = step_direct_iterator(vm, this, next_method)? {
            index = 1;
            first
        } else {
            return Err(EcmaError::TypeError(
                "Reduce of empty iterator with no initial value".into(),
            ));
        };
        let loop_mark = vm.save_roots();
        loop {
            vm.restore_roots(loop_mark);
            vm.push_root(acc);
            let Some(v) = step_direct_iterator(vm, this, next_method)? else {
                break;
            };
            acc = match vm.call_value(
                callback,
                JsValue::undefined(),
                &[acc, v, JsValue::from_int(index)],
            ) {
                Ok(a) => a,
                Err(e) => return iterator_close_abrupt(vm, this, e),
            };
            index += 1;
        }
        Ok(acc)
    })();
    vm.restore_roots(root_mark);
    res
}

fn iter_to_array(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator method called on non-object".into(),
        ));
    }
    let next_method = get_direct_next_method(vm, this)?;
    let mut items = Vec::new();
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    loop {
        match step_direct_iterator(vm, this, next_method) {
            Ok(Some(v)) => {
                vm.push_root(v);
                items.push(v);
            }
            Ok(None) => break,
            Err(e) => {
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
    }
    let h = vm.heap.alloc_array(items);
    vm.restore_roots(root_mark);
    Ok(JsValue::from_handle(h?))
}

fn iter_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (next_method, callback) =
        require_direct_and_callback(vm, this, args, "Iterator.forEach requires a callback")?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    vm.push_root(callback);
    let mut index = 0i32;
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = step_direct_iterator(vm, this, next_method)? {
            if let Err(e) = vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(index)],
            ) {
                return iterator_close_abrupt(vm, this, e);
            }
            index += 1;
        }
        Ok(JsValue::undefined())
    })();
    vm.restore_roots(root_mark);
    res
}

fn iter_some(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (next_method, callback) =
        require_direct_and_callback(vm, this, args, "Iterator.some requires a callback")?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    vm.push_root(callback);
    let mut index = 0i32;
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = step_direct_iterator(vm, this, next_method)? {
            let ok = match vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(index)],
            ) {
                Ok(k) => k,
                Err(e) => return iterator_close_abrupt(vm, this, e),
            };
            if vm.is_truthy(ok) {
                iterator_close_value(vm, this)?;
                return Ok(JsValue::from_bool(true));
            }
            index += 1;
        }
        Ok(JsValue::from_bool(false))
    })();
    vm.restore_roots(root_mark);
    res
}

fn iter_every(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (next_method, callback) =
        require_direct_and_callback(vm, this, args, "Iterator.every requires a callback")?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    vm.push_root(callback);
    let mut index = 0i32;
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = step_direct_iterator(vm, this, next_method)? {
            let ok = match vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(index)],
            ) {
                Ok(k) => k,
                Err(e) => return iterator_close_abrupt(vm, this, e),
            };
            if !vm.is_truthy(ok) {
                iterator_close_value(vm, this)?;
                return Ok(JsValue::from_bool(false));
            }
            index += 1;
        }
        Ok(JsValue::from_bool(true))
    })();
    vm.restore_roots(root_mark);
    res
}

fn iter_find(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (next_method, callback) =
        require_direct_and_callback(vm, this, args, "Iterator.find requires a callback")?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    vm.push_root(callback);
    let mut index = 0i32;
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(v) = step_direct_iterator(vm, this, next_method)? {
            let iter_mark = vm.save_roots();
            vm.push_root(v);
            let ok = match vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(index)],
            ) {
                Ok(k) => k,
                Err(e) => {
                    vm.restore_roots(iter_mark);
                    return iterator_close_abrupt(vm, this, e);
                }
            };
            if vm.is_truthy(ok) {
                iterator_close_value(vm, this)?;
                vm.restore_roots(iter_mark);
                return Ok(v);
            }
            vm.restore_roots(iter_mark);
            index += 1;
        }
        Ok(JsValue::undefined())
    })();
    vm.restore_roots(root_mark);
    res
}

const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
const MAX_CHUNK_WINDOW_SIZE: f64 = 4_294_967_295.0;

const ITER_CHUNK_TARGET: &str = "\0[[ChunkTarget]]";
const ITER_CHUNK_NEXT: &str = "\0[[ChunkNext]]";
const ITER_CHUNK_SIZE: &str = "\0[[ChunkSize]]";
const ITER_CHUNK_DONE: &str = "\0[[ChunkDone]]";
const ITER_WINDOW_BUF: &str = "\0[[WindowBuf]]";
const ITER_WINDOW_ALLOW_PARTIAL: &str = "\0[[WindowAllowPartial]]";

const ITER_ZIP_ITERS: &str = "\0[[ZipIters]]";
const ITER_ZIP_NEXTS: &str = "\0[[ZipNexts]]";
const ITER_ZIP_PADDING: &str = "\0[[ZipPadding]]";
const ITER_ZIP_MODE: &str = "\0[[ZipMode]]";
const ITER_ZIP_KEYS: &str = "\0[[ZipKeys]]";
const ITER_ZIP_DONE: &str = "\0[[ZipDone]]";
const ITER_ZIP_STARTED: &str = "\0[[ZipStarted]]";

fn get_direct_next_method(vm: &mut Vm, target: JsValue) -> EcmaResult<JsValue> {
    if target
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Iterator)
    {
        return Ok(JsValue::undefined());
    }
    vm.get_prop_ic(target, "next", u32::MAX, 0)
}

fn step_direct_iterator(
    vm: &mut Vm,
    target: JsValue,
    next_method: JsValue,
) -> EcmaResult<Option<JsValue>> {
    vm.check_stop_signal()?;
    if let Some(h) = target
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Iterator)
    {
        return next_iterator_value(vm, h);
    }
    if !Vm::is_callable_value(next_method) {
        return Err(EcmaError::TypeError(
            "Iterator next method is not a function".into(),
        ));
    }
    let step = vm.call_value(next_method, target, &[])?;
    if !is_js_object(step) {
        return Err(EcmaError::TypeError(
            "Iterator result is not an object".into(),
        ));
    }
    let done = vm.get_prop_ic(step, "done", u32::MAX, 0)?;
    if vm.is_truthy(done) {
        Ok(None)
    } else {
        Ok(Some(vm.get_prop_ic(step, "value", u32::MAX, 0)?))
    }
}

fn iter_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator.prototype.includes called on non-object".into(),
        ));
    }
    let search_element = args.first().copied().unwrap_or_else(JsValue::undefined);
    let skipped_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let mut skipped: u64 = if skipped_arg.is_undefined() {
        0
    } else {
        let Some(n) = skipped_arg.as_number() else {
            return iterator_close_abrupt(
                vm,
                this,
                EcmaError::TypeError("skippedElements must be a number".into()),
            );
        };
        if n.is_nan() || (n.is_finite() && n.fract() != 0.0) {
            return iterator_close_abrupt(
                vm,
                this,
                EcmaError::TypeError("skippedElements must be an integral number".into()),
            );
        }
        if n == f64::INFINITY {
            let next_method = get_direct_next_method(vm, this)?;
            while step_direct_iterator(vm, this, next_method)?.is_some() {}
            return Ok(JsValue::from_bool(false));
        }
        if n.is_infinite() || n < 0.0 || n > MAX_SAFE_INTEGER {
            return iterator_close_abrupt(
                vm,
                this,
                EcmaError::RangeError("skippedElements must be a safe non-negative integer".into()),
            );
        }
        n as u64
    };
    let next_method = get_direct_next_method(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(next_method);
    vm.push_root(search_element);
    let res = (|| -> EcmaResult<JsValue> {
        while let Some(value) = step_direct_iterator(vm, this, next_method)? {
            if skipped > 0 {
                skipped -= 1;
                continue;
            }
            if vm.same_value_zero(value, search_element) {
                iterator_close_value(vm, this)?;
                return Ok(JsValue::from_bool(true));
            }
        }
        Ok(JsValue::from_bool(false))
    })();
    vm.restore_roots(root_mark);
    res
}

fn validate_chunk_or_window_size(
    vm: &mut Vm,
    this: JsValue,
    size_arg: JsValue,
    label: &str,
) -> EcmaResult<usize> {
    let Some(n) = size_arg.as_number() else {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::TypeError(format!("{label} must be a number")),
        );
    };
    if n.is_nan() || n.is_infinite() || n.fract() != 0.0 {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::TypeError(format!("{label} must be an integral number")),
        );
    }
    if n < 1.0 || n > MAX_CHUNK_WINDOW_SIZE {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::RangeError(format!("{label} must be an integer between 1 and 2^32 - 1")),
        );
    }
    Ok(n as usize)
}

fn alloc_chunk_window_helper(
    vm: &mut Vm,
    target: JsValue,
    next_method: JsValue,
    size: usize,
    next_fn_impl: crate::vm::BuiltinFn,
    with_window_buf: bool,
    allow_partial: bool,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    vm.push_root(target);
    vm.push_root(next_method);
    let res = (|| -> EcmaResult<JsValue> {
        let proto = iterator_proto_handle(vm);
        let wrapper = vm.heap.alloc_object(proto)?;
        vm.push_root(JsValue::from_handle(wrapper));
        let next_fn = vm.alloc_builtin(next_fn_impl)?;
        let _ = vm
            .heap
            .set_property(wrapper, "next", next_fn, &mut vm.shapes)?;
        let return_fn = vm.alloc_builtin(iterator_chunk_window_return)?;
        let _ = vm
            .heap
            .set_property(wrapper, "return", return_fn, &mut vm.shapes)?;
        let _ = vm
            .heap
            .set_property(wrapper, ITER_CHUNK_TARGET, target, &mut vm.shapes)?;
        let _ = vm
            .heap
            .set_property(wrapper, ITER_CHUNK_NEXT, next_method, &mut vm.shapes)?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_CHUNK_SIZE,
            JsValue::from_f64(size as f64),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_CHUNK_DONE,
            JsValue::from_bool(false),
            &mut vm.shapes,
        )?;
        if with_window_buf {
            let buf = vm.heap.alloc_array(Vec::new())?;
            let _ = vm.heap.set_property(
                wrapper,
                ITER_WINDOW_BUF,
                JsValue::from_handle(buf),
                &mut vm.shapes,
            )?;
            let _ = vm.heap.set_property(
                wrapper,
                ITER_WINDOW_ALLOW_PARTIAL,
                JsValue::from_bool(allow_partial),
                &mut vm.shapes,
            )?;
        }
        Ok(JsValue::from_handle(wrapper))
    })();
    vm.restore_roots(root_mark);
    res
}

fn iter_chunks(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator.prototype.chunks called on non-object".into(),
        ));
    }
    let size_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let size = validate_chunk_or_window_size(vm, this, size_arg, "chunkSize")?;
    let next_method = get_direct_next_method(vm, this)?;
    alloc_chunk_window_helper(
        vm,
        this,
        next_method,
        size,
        iterator_chunks_next,
        false,
        false,
    )
}

fn iter_windows(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !is_js_object(this) {
        return Err(EcmaError::TypeError(
            "Iterator.prototype.windows called on non-object".into(),
        ));
    }
    let size_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let size = validate_chunk_or_window_size(vm, this, size_arg, "windowSize")?;
    let undersized_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let parsed = if undersized_arg.is_undefined() {
        Some(false)
    } else if let Some(uh) = undersized_arg
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        && let Some(s) = vm.heap.get_string(uh)
    {
        match s.as_ref() {
            "only-full" => Some(false),
            "allow-partial" => Some(true),
            _ => None,
        }
    } else {
        None
    };
    let Some(allow_partial) = parsed else {
        return iterator_close_abrupt(
            vm,
            this,
            EcmaError::TypeError(
                "Iterator.prototype.windows undersized must be \"only-full\" or \"allow-partial\""
                    .into(),
            ),
        );
    };
    let next_method = get_direct_next_method(vm, this)?;
    alloc_chunk_window_helper(
        vm,
        this,
        next_method,
        size,
        iterator_windows_next,
        true,
        allow_partial,
    )
}

fn iterator_chunks_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible Iterator".into(),
        ));
    };
    let _exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let done = vm
        .get_prop_ic(this, ITER_CHUNK_DONE, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(true);
    if done {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let target = vm.get_prop_ic(this, ITER_CHUNK_TARGET, u32::MAX, 0)?;
    let next_method = vm.get_prop_ic(this, ITER_CHUNK_NEXT, u32::MAX, 0)?;
    let size = vm
        .get_prop_ic(this, ITER_CHUNK_SIZE, u32::MAX, 0)
        .map(|v| vm.to_number(v) as usize)
        .unwrap_or(0);
    if size == 0 {
        let _ = vm.heap.set_property(
            wh,
            ITER_CHUNK_DONE,
            JsValue::from_bool(true),
            &mut vm.shapes,
        )?;
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let mut buf = Vec::new();
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(target);
    vm.push_root(next_method);
    loop {
        match step_direct_iterator(vm, target, next_method) {
            Ok(Some(v)) => {
                vm.push_root(v);
                buf.push(v);
                if buf.len() == size {
                    let arr = vm.heap.alloc_array(buf);
                    vm.restore_roots(root_mark);
                    return make_iter_result(vm, JsValue::from_handle(arr?), false);
                }
            }
            Ok(None) => {
                let _ = vm.heap.set_property(
                    wh,
                    ITER_CHUNK_DONE,
                    JsValue::from_bool(true),
                    &mut vm.shapes,
                )?;
                if buf.is_empty() {
                    vm.restore_roots(root_mark);
                    return make_iter_result(vm, JsValue::undefined(), true);
                }
                let arr = vm.heap.alloc_array(buf);
                vm.restore_roots(root_mark);
                return make_iter_result(vm, JsValue::from_handle(arr?), false);
            }
            Err(e) => {
                vm.restore_roots(root_mark);
                let _ = vm.heap.set_property(
                    wh,
                    ITER_CHUNK_DONE,
                    JsValue::from_bool(true),
                    &mut vm.shapes,
                )?;
                return Err(e);
            }
        }
    }
}

fn iterator_windows_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible Iterator".into(),
        ));
    };
    let _exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let done = vm
        .get_prop_ic(this, ITER_CHUNK_DONE, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(true);
    if done {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let target = vm.get_prop_ic(this, ITER_CHUNK_TARGET, u32::MAX, 0)?;
    let next_method = vm.get_prop_ic(this, ITER_CHUNK_NEXT, u32::MAX, 0)?;
    let size = vm
        .get_prop_ic(this, ITER_CHUNK_SIZE, u32::MAX, 0)
        .map(|v| vm.to_number(v) as usize)
        .unwrap_or(0);
    let buf_val = vm.get_prop_ic(this, ITER_WINDOW_BUF, u32::MAX, 0)?;
    let allow_partial = vm
        .get_prop_ic(this, ITER_WINDOW_ALLOW_PARTIAL, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(false);
    let mut buf = buf_val
        .as_handle()
        .and_then(|h| vm.heap.array(h).map(|a| a.to_vec()))
        .unwrap_or_default();
    if size == 0 {
        let _ = vm.heap.set_property(
            wh,
            ITER_CHUNK_DONE,
            JsValue::from_bool(true),
            &mut vm.shapes,
        )?;
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(target);
    vm.push_root(next_method);
    vm.push_root(buf_val);
    for &item in &buf {
        vm.push_root(item);
    }
    while buf.len() < size {
        match step_direct_iterator(vm, target, next_method) {
            Ok(Some(v)) => {
                vm.push_root(v);
                buf.push(v);
            }
            Ok(None) => {
                let _ = vm.heap.set_property(
                    wh,
                    ITER_CHUNK_DONE,
                    JsValue::from_bool(true),
                    &mut vm.shapes,
                )?;
                if allow_partial && !buf.is_empty() && buf.len() < size {
                    let arr = vm.heap.alloc_array(buf);
                    vm.restore_roots(root_mark);
                    return make_iter_result(vm, JsValue::from_handle(arr?), false);
                }
                vm.restore_roots(root_mark);
                return make_iter_result(vm, JsValue::undefined(), true);
            }
            Err(e) => {
                vm.restore_roots(root_mark);
                let _ = vm.heap.set_property(
                    wh,
                    ITER_CHUNK_DONE,
                    JsValue::from_bool(true),
                    &mut vm.shapes,
                )?;
                return Err(e);
            }
        }
    }
    let window = buf.clone();
    let _ = buf.remove(0);
    if let Some(bh) = buf_val.as_handle()
        && let Some(mut a) = vm.heap.array_mut(bh)
    {
        a.replace_all(buf);
    }
    let arr = vm.heap.alloc_array(window);
    vm.restore_roots(root_mark);
    make_iter_result(vm, JsValue::from_handle(arr?), false)
}

fn iterator_chunk_window_return(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "return method called on incompatible Iterator".into(),
        ));
    };
    let _exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let done = vm
        .get_prop_ic(this, ITER_CHUNK_DONE, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(true);
    if done {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let target = vm.get_prop_ic(this, ITER_CHUNK_TARGET, u32::MAX, 0)?;
    let _ = vm.heap.set_property(
        wh,
        ITER_CHUNK_DONE,
        JsValue::from_bool(true),
        &mut vm.shapes,
    )?;
    if !target.is_undefined() {
        iterator_close_value(vm, target)?;
    }
    make_iter_result(vm, JsValue::undefined(), true)
}

fn parse_zip_options(vm: &mut Vm, args: &[JsValue]) -> EcmaResult<(&'static str, JsValue)> {
    let opts = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    if opts.is_undefined() {
        return Ok(("shortest", JsValue::undefined()));
    }
    if !is_js_object(opts) {
        return Err(EcmaError::TypeError(
            "Iterator.zip options must be an object".into(),
        ));
    }
    let mode_val = vm.get_prop_ic(opts, "mode", u32::MAX, 0)?;
    let mode: &'static str = if mode_val.is_undefined() {
        "shortest"
    } else if let Some(mh) = mode_val
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
        && let Some(s) = vm.heap.get_string(mh)
    {
        match s.as_ref() {
            "shortest" => "shortest",
            "longest" => "longest",
            "strict" => "strict",
            _ => {
                return Err(EcmaError::TypeError(
                    "Iterator.zip mode must be \"shortest\", \"longest\", or \"strict\"".into(),
                ));
            }
        }
    } else {
        return Err(EcmaError::TypeError(
            "Iterator.zip mode must be \"shortest\", \"longest\", or \"strict\"".into(),
        ));
    };
    let padding_opt = if mode == "longest" {
        let p = vm.get_prop_ic(opts, "padding", u32::MAX, 0)?;
        if !p.is_undefined() && !is_js_object(p) {
            return Err(EcmaError::TypeError(
                "Iterator.zip padding option must be an object".into(),
            ));
        }
        p
    } else {
        JsValue::undefined()
    };
    Ok((mode, padding_opt))
}

fn get_iterator_sync(vm: &mut Vm, obj: JsValue) -> EcmaResult<(JsValue, JsValue)> {
    let Some(iter) = vm.lookup_symbol_iterator(obj, false)? else {
        return Err(EcmaError::TypeError("Object is not iterable".into()));
    };
    if !is_js_object(iter) {
        return Err(EcmaError::TypeError(
            "Iterator result is not an object".into(),
        ));
    }
    let next_method = get_direct_next_method(vm, iter)?;
    Ok((iter, next_method))
}

fn get_iterator_flattenable(vm: &mut Vm, obj: JsValue) -> EcmaResult<(JsValue, JsValue)> {
    if !is_js_object(obj) {
        return Err(EcmaError::TypeError(
            "Iterator.zip element is not an object".into(),
        ));
    }
    let iter = if let Some(it) = vm.lookup_symbol_iterator(obj, false)? {
        if !is_js_object(it) {
            return Err(EcmaError::TypeError(
                "Iterator result is not an object".into(),
            ));
        }
        it
    } else {
        obj
    };
    let next_method = get_direct_next_method(vm, iter)?;
    Ok((iter, next_method))
}

fn close_all_open_iters(vm: &mut Vm, iters: &[JsValue]) {
    let saved_exc = vm.pending_exception.take();
    let root_mark = vm.save_roots();
    if let Some(exc) = saved_exc {
        vm.push_root(exc);
    }
    for &it in iters.iter().rev() {
        if !it.is_null() && !it.is_undefined() {
            let _ = iterator_close_value(vm, it);
        }
    }
    vm.restore_roots(root_mark);
    vm.pending_exception = saved_exc;
}

fn close_all_open_iters_normal(vm: &mut Vm, iters: &[JsValue]) -> EcmaResult<()> {
    let mut first_err: Option<(EcmaError, Option<JsValue>)> = None;
    let root_mark = vm.save_roots();
    for &it in iters.iter().rev() {
        if !it.is_null()
            && !it.is_undefined()
            && let Err(e) = iterator_close_value(vm, it)
        {
            if first_err.is_none() {
                let exc = vm.pending_exception.take();
                if let Some(ex) = exc {
                    vm.push_root(ex);
                }
                first_err = Some((e, exc));
            } else {
                vm.pending_exception = None;
            }
        }
    }
    vm.restore_roots(root_mark);
    if let Some((err, exc)) = first_err {
        vm.pending_exception = exc;
        return Err(err);
    }
    Ok(())
}

fn alloc_zip_helper(
    vm: &mut Vm,
    iters: Vec<JsValue>,
    nexts: Vec<JsValue>,
    padding: Vec<JsValue>,
    mode: &'static str,
    keys: Option<Vec<String>>,
) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    for &v in &iters {
        vm.push_root(v);
    }
    for &v in &nexts {
        vm.push_root(v);
    }
    for &v in &padding {
        vm.push_root(v);
    }
    let res = (|| -> EcmaResult<JsValue> {
        let proto = iterator_helper_proto_handle(vm);
        let wrapper = vm.heap.alloc_object(proto)?;
        vm.push_root(JsValue::from_handle(wrapper));
        let next_fn = vm.alloc_builtin(iterator_zip_next)?;
        let _ = vm
            .heap
            .set_property(wrapper, "next", next_fn, &mut vm.shapes)?;
        let return_fn = vm.alloc_builtin(iterator_zip_return)?;
        let _ = vm
            .heap
            .set_property(wrapper, "return", return_fn, &mut vm.shapes)?;
        let done = iters.is_empty();
        let iters_arr = vm.heap.alloc_array(iters)?;
        vm.push_root(JsValue::from_handle(iters_arr));
        let nexts_arr = vm.heap.alloc_array(nexts)?;
        vm.push_root(JsValue::from_handle(nexts_arr));
        let pad_arr = vm.heap.alloc_array(padding)?;
        vm.push_root(JsValue::from_handle(pad_arr));
        let mode_str = vm.heap.alloc_string(mode)?;
        vm.push_root(mode_str);
        let keys_val = match keys {
            Some(ks) => {
                let mut kvals = Vec::with_capacity(ks.len());
                for k in ks {
                    let s = vm.heap.alloc_string(k)?;
                    vm.push_root(s);
                    kvals.push(s);
                }
                let arr = JsValue::from_handle(vm.heap.alloc_array(kvals)?);
                vm.push_root(arr);
                arr
            }
            None => JsValue::undefined(),
        };
        let _ = vm.heap.set_property(
            wrapper,
            ITER_ZIP_ITERS,
            JsValue::from_handle(iters_arr),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_ZIP_NEXTS,
            JsValue::from_handle(nexts_arr),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_ZIP_PADDING,
            JsValue::from_handle(pad_arr),
            &mut vm.shapes,
        )?;
        let _ = vm
            .heap
            .set_property(wrapper, ITER_ZIP_MODE, mode_str, &mut vm.shapes)?;
        let _ = vm
            .heap
            .set_property(wrapper, ITER_ZIP_KEYS, keys_val, &mut vm.shapes)?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_ZIP_DONE,
            JsValue::from_bool(done),
            &mut vm.shapes,
        )?;
        let _ = vm.heap.set_property(
            wrapper,
            ITER_ZIP_STARTED,
            JsValue::from_bool(false),
            &mut vm.shapes,
        )?;
        Ok(JsValue::from_handle(wrapper))
    })();
    vm.restore_roots(root_mark);
    res
}

fn iterator_zip(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let iterables = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_js_object(iterables) {
        return Err(EcmaError::TypeError(
            "Iterator.zip iterables must be an object".into(),
        ));
    }
    let (mode, padding_opt) = parse_zip_options(vm, args)?;
    let (outer_iter, outer_next) = get_iterator_sync(vm, iterables)?;
    let mut iters = Vec::new();
    let mut nexts = Vec::new();
    let root_mark = vm.save_roots();
    vm.push_root(outer_iter);
    vm.push_root(outer_next);
    vm.push_root(padding_opt);
    loop {
        let item = match step_direct_iterator(vm, outer_iter, outer_next) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(e) => {
                close_all_open_iters(vm, &iters);
                vm.restore_roots(root_mark);
                return Err(e);
            }
        };
        vm.push_root(item);
        match get_iterator_flattenable(vm, item) {
            Ok((it, nxt)) => {
                vm.push_root(it);
                vm.push_root(nxt);
                iters.push(it);
                nexts.push(nxt);
            }
            Err(e) => {
                close_all_open_iters(vm, &iters);
                close_all_open_iters(vm, std::slice::from_ref(&outer_iter));
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
    }
    let iter_count = iters.len();
    let mut padding = Vec::new();
    if mode == "longest" {
        if padding_opt.is_undefined() {
            padding.resize(iter_count, JsValue::undefined());
        } else {
            let (pad_iter, pad_next) = match get_iterator_sync(vm, padding_opt) {
                Ok(pair) => pair,
                Err(e) => {
                    close_all_open_iters(vm, &iters);
                    vm.restore_roots(root_mark);
                    return Err(e);
                }
            };
            vm.push_root(pad_iter);
            vm.push_root(pad_next);
            let mut pad_done = false;
            for _ in 0..iter_count {
                if pad_done {
                    padding.push(JsValue::undefined());
                    continue;
                }
                match step_direct_iterator(vm, pad_iter, pad_next) {
                    Ok(Some(v)) => {
                        vm.push_root(v);
                        padding.push(v);
                    }
                    Ok(None) => {
                        pad_done = true;
                        padding.push(JsValue::undefined());
                    }
                    Err(e) => {
                        close_all_open_iters(vm, &iters);
                        vm.restore_roots(root_mark);
                        return Err(e);
                    }
                }
            }
            if !pad_done && let Err(e) = iterator_close_value(vm, pad_iter) {
                close_all_open_iters(vm, &iters);
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
    }
    let res = alloc_zip_helper(vm, iters, nexts, padding, mode, None);
    vm.restore_roots(root_mark);
    res
}

fn key_string_to_js_value_for_zip(vm: &mut Vm, key: &str) -> EcmaResult<JsValue> {
    if let Some(id_str) = key.strip_prefix("\u{0001}__sym_")
        && let Ok(id) = id_str.parse::<u64>()
    {
        let description = vm.symbol_description(id);
        return vm.symbol_for_id(id, description).map(JsValue::from_handle);
    }
    vm.heap.alloc_string(key.to_string())
}

fn sort_own_property_keys(keys: Vec<String>) -> Vec<String> {
    let mut indices: Vec<(u32, String)> = Vec::new();
    let mut strings: Vec<String> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    for k in keys {
        if k.starts_with("\u{0001}__sym_") {
            symbols.push(k);
        } else if let Ok(n) = k.parse::<u32>()
            && n < u32::MAX
            && n.to_string() == k
        {
            indices.push((n, k));
        } else {
            strings.push(k);
        }
    }
    indices.sort_by_key(|(n, _)| *n);
    let mut out = Vec::with_capacity(indices.len() + strings.len() + symbols.len());
    out.extend(indices.into_iter().map(|(_, k)| k));
    out.extend(strings);
    out.extend(symbols);
    out
}

/// Returns `false` for internal hidden keys that `Iterator.zipKeyed` never visits.
fn zip_keyed_visible_key(k: &str) -> bool {
    !k.starts_with('\0')
        && (!k.starts_with("\u{0001}__sym_")
            || k.strip_prefix("\u{0001}__sym_")
                .is_some_and(|rest| rest.parse::<u64>().is_ok()))
}

fn collect_zip_keyed_own_keys(vm: &mut Vm, iterables: JsValue) -> EcmaResult<Vec<String>> {
    let Some(h) = iterables.as_handle() else {
        return Ok(Vec::new());
    };
    if h.kind() == HeapKind::Proxy {
        return crate::builtins::proxy_own_keys(vm, h);
    }
    if let Some(o) = vm.heap.obj(h) {
        let raw = if let Some(dict) = o.dict() {
            dict.iter()
                .map(|(k, _, _)| k)
                .filter(|k| !k.is_private())
                .map(|k| vm.shapes.key_name(k).into_owned())
                .filter(|k| zip_keyed_visible_key(k))
                .collect()
        } else {
            vm.shapes
                .keys(o.shape())
                .iter()
                .filter(|k| !k.is_private())
                .map(|k| vm.shapes.key_name(*k).into_owned())
                .filter(|k| zip_keyed_visible_key(k))
                .collect()
        };
        return Ok(sort_own_property_keys(raw));
    }
    Ok(sort_own_property_keys(vm.own_keys(iterables)))
}

fn iterator_zip_keyed(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let iterables = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !is_js_object(iterables) {
        return Err(EcmaError::TypeError(
            "Iterator.zipKeyed iterables must be an object".into(),
        ));
    }
    let (mode, padding_opt) = parse_zip_options(vm, args)?;
    let all_keys = collect_zip_keyed_own_keys(vm, iterables)?;
    let mut keys = Vec::new();
    let mut iters = Vec::new();
    let mut nexts = Vec::new();
    let root_mark = vm.save_roots();
    vm.push_root(iterables);
    vm.push_root(padding_opt);
    let iterables_h = iterables.as_handle();
    let is_proxy = iterables_h.is_some_and(|h| h.kind() == HeapKind::Proxy);
    for k in all_keys {
        let is_enumerable = if is_proxy && let Some(h) = iterables_h {
            let key_val = match key_string_to_js_value_for_zip(vm, &k) {
                Ok(v) => v,
                Err(e) => {
                    close_all_open_iters(vm, &iters);
                    vm.restore_roots(root_mark);
                    return Err(e);
                }
            };
            let desc = match crate::builtins::proxy_get_own_descriptor(vm, h, key_val) {
                Ok(d) => d,
                Err(e) => {
                    close_all_open_iters(vm, &iters);
                    vm.restore_roots(root_mark);
                    return Err(e);
                }
            };
            if desc.is_undefined() {
                false
            } else {
                match vm.get_property(desc, "enumerable") {
                    Ok(ev) => vm.is_truthy(ev),
                    Err(e) => {
                        close_all_open_iters(vm, &iters);
                        vm.restore_roots(root_mark);
                        return Err(e);
                    }
                }
            }
        } else if let Some(h) = iterables_h
            && h.kind() == HeapKind::Object
        {
            vm.heap
                .get_property_descriptor(h, &k, &vm.shapes)
                .is_some_and(|(_, d)| d.attrs.enumerable)
        } else {
            true
        };
        if !is_enumerable {
            continue;
        }
        let val = match vm.get_prop_ic(iterables, &k, u32::MAX, 0) {
            Ok(v) => v,
            Err(e) => {
                close_all_open_iters(vm, &iters);
                vm.restore_roots(root_mark);
                return Err(e);
            }
        };
        if val.is_undefined() {
            continue;
        }
        vm.push_root(val);
        match get_iterator_flattenable(vm, val) {
            Ok((it, nxt)) => {
                vm.push_root(it);
                vm.push_root(nxt);
                keys.push(k);
                iters.push(it);
                nexts.push(nxt);
            }
            Err(e) => {
                close_all_open_iters(vm, &iters);
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
    }
    let mut padding = Vec::new();
    if mode == "longest" {
        if padding_opt.is_undefined() {
            padding.resize(keys.len(), JsValue::undefined());
        } else {
            for k in &keys {
                match vm.get_prop_ic(padding_opt, k, u32::MAX, 0) {
                    Ok(v) => {
                        vm.push_root(v);
                        padding.push(v);
                    }
                    Err(e) => {
                        close_all_open_iters(vm, &iters);
                        vm.restore_roots(root_mark);
                        return Err(e);
                    }
                }
            }
        }
    }
    let res = alloc_zip_helper(vm, iters, nexts, padding, mode, Some(keys));
    vm.restore_roots(root_mark);
    res
}

fn finish_zip_result(vm: &mut Vm, results: Vec<JsValue>, keys_val: JsValue) -> EcmaResult<JsValue> {
    let root_mark = vm.save_roots();
    for &r in &results {
        vm.push_root(r);
    }
    vm.push_root(keys_val);
    let res = (|| -> EcmaResult<JsValue> {
        if keys_val.is_undefined() {
            let arr = vm.heap.alloc_array(results)?;
            return Ok(JsValue::from_handle(arr));
        }
        let key_vals = keys_val
            .as_handle()
            .and_then(|h| vm.heap.array(h).map(|a| a.to_vec()))
            .unwrap_or_default();
        for &k in &key_vals {
            vm.push_root(k);
        }
        let obj = vm.heap.alloc_object(None)?;
        vm.push_root(JsValue::from_handle(obj));
        let desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, true),
        );
        for (k_val, r_val) in key_vals.into_iter().zip(results) {
            let key_str = vm.to_property_key(k_val).into_owned();
            let _ = vm
                .heap
                .define_property(obj, &key_str, r_val, desc, &mut vm.shapes)?;
        }
        Ok(JsValue::from_handle(obj))
    })();
    vm.restore_roots(root_mark);
    res
}

fn store_zip_iters(vm: &mut Vm, iters_val: JsValue, iters: Vec<JsValue>) {
    if let Some(h) = iters_val.as_handle()
        && let Some(mut a) = vm.heap.array_mut(h)
    {
        a.replace_all(iters);
    }
}

fn iterator_zip_next(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "next method called on incompatible Iterator".into(),
        ));
    };
    let _exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let done = vm
        .get_prop_ic(this, ITER_ZIP_DONE, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(true);
    if done {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let _ = vm.heap.set_property(
        wh,
        ITER_ZIP_STARTED,
        JsValue::from_bool(true),
        &mut vm.shapes,
    )?;
    let iters_val = vm.get_prop_ic(this, ITER_ZIP_ITERS, u32::MAX, 0)?;
    let nexts_val = vm.get_prop_ic(this, ITER_ZIP_NEXTS, u32::MAX, 0)?;
    let pad_val = vm.get_prop_ic(this, ITER_ZIP_PADDING, u32::MAX, 0)?;
    let mode_val = vm.get_prop_ic(this, ITER_ZIP_MODE, u32::MAX, 0)?;
    let keys_val = vm.get_prop_ic(this, ITER_ZIP_KEYS, u32::MAX, 0)?;
    let mut iters = iters_val
        .as_handle()
        .and_then(|h| vm.heap.array(h).map(|a| a.to_vec()))
        .unwrap_or_default();
    let nexts = nexts_val
        .as_handle()
        .and_then(|h| vm.heap.array(h).map(|a| a.to_vec()))
        .unwrap_or_default();
    let padding = pad_val
        .as_handle()
        .and_then(|h| vm.heap.array(h).map(|a| a.to_vec()))
        .unwrap_or_default();
    let mode = mode_val
        .as_handle()
        .and_then(|h| vm.heap.get_string(h))
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_else(|| "shortest".to_string());
    let iter_count = iters.len();
    if iter_count == 0 {
        let _ =
            vm.heap
                .set_property(wh, ITER_ZIP_DONE, JsValue::from_bool(true), &mut vm.shapes)?;
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(iters_val);
    vm.push_root(keys_val);
    for &v in &iters {
        vm.push_root(v);
    }
    for &v in &nexts {
        vm.push_root(v);
    }
    for &v in &padding {
        vm.push_root(v);
    }
    let res = (|| -> EcmaResult<JsValue> {
        let mut results = Vec::with_capacity(iter_count);
        for i in 0..iter_count {
            let iter = iters[i];
            if iter.is_null() {
                let p = padding.get(i).copied().unwrap_or_else(JsValue::undefined);
                vm.push_root(p);
                results.push(p);
                continue;
            }
            let nxt = nexts.get(i).copied().unwrap_or_else(JsValue::undefined);
            match step_direct_iterator(vm, iter, nxt) {
                Ok(Some(v)) => {
                    vm.push_root(v);
                    results.push(v);
                }
                Ok(None) => {
                    iters[i] = JsValue::null();
                    if mode == "shortest" {
                        let close_res = close_all_open_iters_normal(vm, &iters);
                        store_zip_iters(vm, iters_val, iters);
                        let _ = vm.heap.set_property(
                            wh,
                            ITER_ZIP_DONE,
                            JsValue::from_bool(true),
                            &mut vm.shapes,
                        )?;
                        close_res?;
                        return make_iter_result(vm, JsValue::undefined(), true);
                    } else if mode == "strict" {
                        if i != 0 {
                            close_all_open_iters(vm, &iters);
                            store_zip_iters(vm, iters_val, iters);
                            let _ = vm.heap.set_property(
                                wh,
                                ITER_ZIP_DONE,
                                JsValue::from_bool(true),
                                &mut vm.shapes,
                            )?;
                            return Err(EcmaError::TypeError(
                                "Iterator.zip strict mode: iterators have different lengths".into(),
                            ));
                        }
                        for k in 1..iter_count {
                            let k_iter = iters[k];
                            let k_nxt = nexts.get(k).copied().unwrap_or_else(JsValue::undefined);
                            match step_direct_iterator(vm, k_iter, k_nxt) {
                                Ok(None) => {
                                    iters[k] = JsValue::null();
                                }
                                Ok(Some(_)) => {
                                    close_all_open_iters(vm, &iters);
                                    store_zip_iters(vm, iters_val, iters);
                                    let _ = vm.heap.set_property(
                                        wh,
                                        ITER_ZIP_DONE,
                                        JsValue::from_bool(true),
                                        &mut vm.shapes,
                                    );
                                    return Err(EcmaError::TypeError(
                                        "Iterator.zip strict mode: iterators have different lengths"
                                            .into(),
                                    ));
                                }
                                Err(e) => {
                                    iters[k] = JsValue::null();
                                    close_all_open_iters(vm, &iters);
                                    store_zip_iters(vm, iters_val, iters);
                                    let _ = vm.heap.set_property(
                                        wh,
                                        ITER_ZIP_DONE,
                                        JsValue::from_bool(true),
                                        &mut vm.shapes,
                                    );
                                    return Err(e);
                                }
                            }
                        }
                        store_zip_iters(vm, iters_val, iters);
                        let _ = vm.heap.set_property(
                            wh,
                            ITER_ZIP_DONE,
                            JsValue::from_bool(true),
                            &mut vm.shapes,
                        )?;
                        return make_iter_result(vm, JsValue::undefined(), true);
                    } else {
                        if iters.iter().all(|v| v.is_null()) {
                            store_zip_iters(vm, iters_val, iters);
                            let _ = vm.heap.set_property(
                                wh,
                                ITER_ZIP_DONE,
                                JsValue::from_bool(true),
                                &mut vm.shapes,
                            )?;
                            return make_iter_result(vm, JsValue::undefined(), true);
                        }
                        let p = padding.get(i).copied().unwrap_or_else(JsValue::undefined);
                        vm.push_root(p);
                        results.push(p);
                    }
                }
                Err(e) => {
                    iters[i] = JsValue::null();
                    close_all_open_iters(vm, &iters);
                    store_zip_iters(vm, iters_val, iters);
                    let _ = vm.heap.set_property(
                        wh,
                        ITER_ZIP_DONE,
                        JsValue::from_bool(true),
                        &mut vm.shapes,
                    );
                    return Err(e);
                }
            }
        }
        store_zip_iters(vm, iters_val, iters);
        let value = finish_zip_result(vm, results, keys_val)?;
        make_iter_result(vm, value, false)
    })();
    vm.restore_roots(root_mark);
    res
}

fn iterator_zip_return(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(wh) = this.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
        return Err(EcmaError::TypeError(
            "return method called on incompatible Iterator".into(),
        ));
    };
    let exec_guard = ActiveIterHelperGuard::enter(wh)?;
    let done = vm
        .get_prop_ic(this, ITER_ZIP_DONE, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(true);
    if done {
        return make_iter_result(vm, JsValue::undefined(), true);
    }
    let started = vm
        .get_prop_ic(this, ITER_ZIP_STARTED, u32::MAX, 0)
        .map(|v| vm.is_truthy(v))
        .unwrap_or(false);
    let _ = vm
        .heap
        .set_property(wh, ITER_ZIP_DONE, JsValue::from_bool(true), &mut vm.shapes)?;
    let iters_val = vm.get_prop_ic(this, ITER_ZIP_ITERS, u32::MAX, 0)?;
    let iters = iters_val
        .as_handle()
        .and_then(|h| vm.heap.array(h).map(|a| a.to_vec()))
        .unwrap_or_default();
    // ES2025 %IteratorHelperPrototype%.return step 4: suspended-start transitions
    // to completed BEFORE IteratorCloseAll, so re-entrant next()/return() sees completed.
    if !started {
        drop(exec_guard);
    }
    let root_mark = vm.save_roots();
    for &it in &iters {
        vm.push_root(it);
    }
    let close_res = close_all_open_iters_normal(vm, &iters);
    vm.restore_roots(root_mark);
    close_res?;
    make_iter_result(vm, JsValue::undefined(), true)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::runtime::Realm;

    fn eval_str(src: &str) -> String {
        let mut realm = Realm::new().expect("realm");
        let val = realm.eval(src).expect("eval");
        realm.format_value(val)
    }

    #[test]
    fn object_symbol_iterator_for_of_spread_and_array_from() {
        let script = r#"
            const o = {
                [Symbol.iterator]() {
                    let i = 0;
                    return {
                        next() {
                            return i < 3 ? { value: i++, done: false } : { done: true };
                        }
                    };
                }
            };
            const forOf = [];
            for (const x of o) {
                forOf.push(x);
            }
            const spread = [...o];
            const from = Array.from(o);
            forOf.join(",") + "|" + spread.join(",") + "|" + from.join(",");
        "#;
        assert_eq!(eval_str(script), "0,1,2|0,1,2|0,1,2");
    }

    #[test]
    fn class_generator_symbol_iterator_for_of_and_spread() {
        let script = r#"
            class C {
                *[Symbol.iterator]() {
                    yield 1;
                    yield 2;
                }
            }
            const forOf = [];
            for (const x of new C()) {
                forOf.push(x);
            }
            const spread = [...new C()];
            forOf.join(",") + "|" + spread.join(",");
        "#;
        assert_eq!(eval_str(script), "1,2|1,2");
    }

    #[test]
    fn builtin_prototypes_install_symbol_iterator() {
        assert_eq!(
            eval_str("Array.prototype[Symbol.iterator] === Array.prototype.values"),
            "true"
        );
        assert_eq!(
            eval_str(
                "const it = [10, 20][Symbol.iterator](); \
                 it.next().value === 10 && it.next().value === 20 && it.next().done === true"
            ),
            "true"
        );
        assert_eq!(
            eval_str("const sit = \"ab\"[Symbol.iterator](); sit.next().value === \"a\""),
            "true"
        );
        assert_eq!(
            eval_str(
                "Map.prototype[Symbol.iterator] === Map.prototype.entries && \
                 new Map([[\"k\", 1]])[Symbol.iterator]().next().value[0] === \"k\""
            ),
            "true"
        );
        assert_eq!(
            eval_str(
                "Set.prototype[Symbol.iterator] === Set.prototype.values && \
                 new Set([42])[Symbol.iterator]().next().value === 42"
            ),
            "true"
        );
        assert_eq!(
            eval_str("new Uint8Array([7, 8])[Symbol.iterator]().next().value === 7"),
            "true"
        );
    }
}
