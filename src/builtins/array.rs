//! `Array` constructor statics and `Array.prototype` methods.

use crate::builtins::iterator::collect_iterable;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, IteratorSource, JsIterator, PromiseState};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 36] = [
        ("push", arr_push),
        ("pop", arr_pop),
        ("unshift", arr_unshift),
        ("shift", arr_shift),
        ("map", arr_map),
        ("filter", arr_filter),
        ("reduce", arr_reduce),
        ("reduceRight", arr_reduce_right),
        ("forEach", arr_for_each),
        ("slice", arr_slice),
        ("join", arr_join),
        ("toString", arr_to_string),
        ("includes", arr_includes),
        ("indexOf", arr_index_of),
        ("lastIndexOf", arr_last_index_of),
        ("find", arr_find),
        ("findIndex", arr_find_index),
        ("findLast", arr_find_last),
        ("findLastIndex", arr_find_last_index),
        ("some", arr_some),
        ("every", arr_every),
        ("splice", arr_splice),
        ("toSpliced", arr_to_spliced),
        ("sort", arr_sort),
        ("toSorted", arr_to_sorted),
        ("reverse", arr_reverse),
        ("toReversed", arr_to_reversed),
        ("with", arr_with),
        ("concat", arr_concat),
        ("flat", arr_flat),
        ("flatMap", arr_flat_map),
        ("at", arr_at),
        ("fill", arr_fill),
        ("copyWithin", arr_copy_within),
        ("entries", arr_entries),
        ("keys", arr_keys),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        match name {
            "push" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayPush),
            "pop" => vm.tag_builtin(val, crate::ic::BuiltinId::ArrayPop),
            _ => {}
        }
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let values_fn = vm.alloc_builtin(arr_values)?;
    let _ = vm
        .heap
        .set_property(proto, "values", values_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(array_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let from_fn = vm.alloc_builtin(array_from)?;
        let from_async_fn = vm.alloc_builtin(array_from_async)?;
        let is_arr_fn = vm.alloc_builtin(array_is_array)?;
        let of_fn = vm.alloc_builtin(array_of)?;
        vm.set_native_prop(nid, "from", from_fn)?;
        vm.set_native_prop(nid, "fromAsync", from_async_fn)?;
        vm.set_native_prop(nid, "isArray", is_arr_fn)?;
        vm.set_native_prop(nid, "of", of_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    vm.globals.insert("Array".into(), ctor);
    Ok(())
}

fn array_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let elems = if args.len() == 1 && args[0].is_number() {
        let n = vm.to_number(args[0]);
        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
            return Err(EcmaError::RangeError("Invalid array length".into()));
        }
        let len = n as usize;
        vm.heap.check_budget(len.saturating_mul(8))?;
        vec![JsValue::empty(); len]
    } else {
        args.to_vec()
    };
    let h = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(h))
}

const MAX_PROXY_UNWRAP_DEPTH: usize = 64;

/// Unwraps nested `Proxy` targets to an underlying `Array` handle (ECMA-262 §7.2.2).
///
/// Returns `TypeError` if any proxy along the chain is revoked, or `RangeError` if
/// proxy nesting exceeds [`MAX_PROXY_UNWRAP_DEPTH`].
pub(crate) fn unwrap_array_handle(vm: &Vm, mut val: JsValue) -> EcmaResult<Option<Handle>> {
    for _ in 0..MAX_PROXY_UNWRAP_DEPTH {
        let Some(h) = val.as_handle() else {
            return Ok(None);
        };
        match h.kind() {
            HeapKind::Array => return Ok(Some(h)),
            HeapKind::Proxy => match vm.heap.get(h) {
                Some(HeapObject::Proxy(px)) if !px.revoked => val = px.target,
                Some(HeapObject::Proxy(_)) => {
                    return Err(EcmaError::TypeError(
                        "Cannot perform 'IsArray' on a proxy that has been revoked".into(),
                    ));
                }
                _ => return Ok(None),
            },
            _ => return Ok(None),
        }
    }
    Err(EcmaError::RangeError("Proxy nesting depth exceeded".into()))
}

/// ECMA-262 §7.2.2 `IsArray(argument)` with `Proxy` target unwrapping.
pub(crate) fn is_array_value(vm: &Vm, val: JsValue) -> EcmaResult<bool> {
    unwrap_array_handle(vm, val).map(|h| h.is_some())
}

fn array_is_array(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    Ok(JsValue::from_bool(is_array_value(vm, arg)?))
}

fn array_of(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = vm.heap.alloc_array(args.to_vec())?;
    Ok(JsValue::from_handle(h))
}

fn array_from(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let mut items = collect_iterable(vm, src)?;
    if let Some(map_fn) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        let this_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);
        let mut mapped = Vec::with_capacity(items.len());
        for (i, v) in items.into_iter().enumerate() {
            mapped.push(vm.call_value(map_fn, this_arg, &[v, JsValue::from_int(i as i32)])?);
        }
        items = mapped;
    }
    let h = vm.heap.alloc_array(items)?;
    Ok(JsValue::from_handle(h))
}

fn array_from_async(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let promise = vm.heap.alloc_promise()?;
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let items = match collect_iterable(vm, src) {
        Ok(v) => v,
        Err(err) => {
            let reason = vm.heap.alloc_string(err.to_string())?;
            vm.reject_promise(promise, reason);
            return Ok(JsValue::from_handle(promise));
        }
    };
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    let this_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let mut resolved = Vec::with_capacity(items.len());
    for (i, item) in items.into_iter().enumerate() {
        let awaited = if let Some(ph) = item.as_handle()
            && ph.kind() == HeapKind::Promise
        {
            match vm.heap.get(ph) {
                Some(HeapObject::Promise(p)) => match p.state {
                    PromiseState::Fulfilled(v) => v,
                    PromiseState::Rejected(r) => {
                        vm.reject_promise(promise, r);
                        return Ok(JsValue::from_handle(promise));
                    }
                    PromiseState::Pending => JsValue::undefined(),
                },
                _ => item,
            }
        } else {
            item
        };
        let final_v = if let Some(mf) = map_fn {
            match vm.call_value(mf, this_arg, &[awaited, JsValue::from_int(i as i32)]) {
                Ok(v) => {
                    if let Some(ph) = v.as_handle()
                        && ph.kind() == HeapKind::Promise
                        && let Some(HeapObject::Promise(p)) = vm.heap.get(ph)
                        && let PromiseState::Fulfilled(fv) = p.state
                    {
                        fv
                    } else {
                        v
                    }
                }
                Err(err) => {
                    let reason = vm.heap.alloc_string(err.to_string())?;
                    vm.reject_promise(promise, reason);
                    return Ok(JsValue::from_handle(promise));
                }
            }
        } else {
            awaited
        };
        resolved.push(final_v);
    }
    let arr = vm.heap.alloc_array(resolved)?;
    vm.fulfill_promise(promise, JsValue::from_handle(arr));
    Ok(JsValue::from_handle(promise))
}

fn array_handle(vm: &Vm, this: JsValue) -> Option<Handle> {
    let h = this.as_handle()?;
    match vm.heap.get(h) {
        Some(HeapObject::Array(_)) => Some(h),
        _ => None,
    }
}

#[inline]
fn dense_array_handle(vm: &Vm, this: JsValue) -> Option<Handle> {
    let h = array_handle(vm, this)?;
    if vm.array_props.contains_key(&h) {
        None
    } else {
        Some(h)
    }
}

#[inline]
fn dense_array_len(vm: &Vm, h: Handle) -> Option<usize> {
    match vm.heap.get(h) {
        Some(HeapObject::Array(a)) => Some(a.len()),
        _ => None,
    }
}

#[inline]
fn dense_array_slot(vm: &Vm, h: Handle, idx: usize) -> Option<JsValue> {
    match vm.heap.get(h) {
        Some(HeapObject::Array(a)) => a.get(idx).copied(),
        _ => None,
    }
}

#[inline]
fn read_array_hole(vm: &mut Vm, this: JsValue, idx: usize) -> EcmaResult<Option<JsValue>> {
    let idx_val = JsValue::from_int(idx as i32);
    if !vm.has_property(this, idx_val) {
        return Ok(None);
    }
    let key = idx.to_string();
    vm.get_proto_property(vm.array_proto(), this, &key)
        .map(Some)
}

fn require_object_like(this: JsValue) -> EcmaResult<()> {
    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    Ok(())
}

fn to_length(vm: &mut Vm, this: JsValue) -> EcmaResult<usize> {
    let len_val = vm.get_property(this, "length")?;
    let raw = vm.to_number(len_val);
    if !raw.is_finite() || raw <= 0.0 {
        Ok(0)
    } else {
        Ok((raw.trunc() as usize).min(65_535))
    }
}

fn read_array_like(vm: &mut Vm, this: JsValue) -> EcmaResult<(Option<Handle>, Vec<JsValue>)> {
    if let Some(h) = array_handle(vm, this)
        && let Some(HeapObject::Array(elems)) = vm.heap.get(h)
    {
        return Ok((Some(h), elems.clone()));
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let mut elems = Vec::with_capacity(len);
    for i in 0..len {
        let key = JsValue::from_int(i as i32);
        if vm.has_property(this, key) {
            elems.push(vm.get_index(this, key)?);
        } else {
            elems.push(JsValue::empty());
        }
    }
    Ok((None, elems))
}

fn write_array_like_slot(vm: &mut Vm, obj: JsValue, idx: usize, val: JsValue) -> EcmaResult<()> {
    let key = JsValue::from_int(idx as i32);
    if val.is_empty() {
        let _ = vm.delete_property(obj, key)?;
    } else {
        vm.set_index(obj, key, val)?;
    }
    Ok(())
}

fn resolve_idx(n: f64, len: usize) -> usize {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let ilen = len as isize;
    let i = n.trunc() as isize;
    let r = if i < 0 { ilen + i } else { i };
    r.clamp(0, ilen) as usize
}

fn arr_push(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        if !args.is_empty()
            && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            && let Some(HeapObject::Object(o)) = vm.heap.get(bag)
            && (o.frozen || !o.extensible)
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        vm.heap.grow_accounting(args.len().saturating_mul(8))?;
        let len = if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(h) {
            elems.extend_from_slice(args);
            elems.len()
        } else {
            0
        };
        return Ok(JsValue::from_int(len as i32));
    }
    require_object_like(this)?;
    let mut len = to_length(vm, this)?;
    for arg in args {
        vm.set_index(this, JsValue::from_int(len as i32), *arg)?;
        len += 1;
    }
    vm.set_property(this, "length", JsValue::from_int(len as i32))?;
    Ok(JsValue::from_int(len as i32))
}

fn arr_pop(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        let non_empty = matches!(
            vm.heap.get(h),
            Some(HeapObject::Array(elems)) if !elems.is_empty()
        );
        if non_empty
            && let Some(&crate::vm::ArrayPropBag::Obj(bag)) = vm.array_props.get(&h)
            && let Some(HeapObject::Object(o)) = vm.heap.get(bag)
            && o.frozen
        {
            return Err(EcmaError::TypeError(
                "Cannot modify a non-extensible or frozen array".into(),
            ));
        }
        let popped = if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(h) {
            elems.pop()
        } else {
            None
        };
        return if let Some(val) = popped {
            vm.heap.shrink_accounting(8);
            Ok(val.or_undefined())
        } else {
            Ok(JsValue::undefined())
        };
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    if len == 0 {
        vm.set_property(this, "length", JsValue::from_int(0))?;
        return Ok(JsValue::undefined());
    }
    let new_len = len - 1;
    let key = JsValue::from_int(new_len as i32);
    let val = vm.get_index(this, key)?;
    let _ = vm.delete_property(this, key)?;
    vm.set_property(this, "length", JsValue::from_int(new_len as i32))?;
    Ok(val.or_undefined())
}

fn arr_unshift(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        vm.heap.grow_accounting(args.len().saturating_mul(8))?;
        let len = if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(h) {
            if !args.is_empty() {
                elems.splice(0..0, args.iter().copied());
            }
            elems.len()
        } else {
            0
        };
        return Ok(JsValue::from_int(len as i32));
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let arg_count = args.len();
    if arg_count > 0 {
        for k in (0..len).rev() {
            let from = JsValue::from_int(k as i32);
            let to = JsValue::from_int((k + arg_count) as i32);
            if vm.has_property(this, from) {
                let val = vm.get_index(this, from)?;
                vm.set_index(this, to, val)?;
            } else {
                let _ = vm.delete_property(this, to)?;
            }
        }
        for (j, arg) in args.iter().enumerate() {
            vm.set_index(this, JsValue::from_int(j as i32), *arg)?;
        }
    }
    let new_len = len + arg_count;
    vm.set_property(this, "length", JsValue::from_int(new_len as i32))?;
    Ok(JsValue::from_int(new_len as i32))
}

fn arr_shift(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        let shifted = if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(h) {
            if elems.is_empty() {
                None
            } else {
                Some(elems.remove(0))
            }
        } else {
            None
        };
        return if let Some(val) = shifted {
            vm.heap.shrink_accounting(8);
            Ok(val.or_undefined())
        } else {
            Ok(JsValue::undefined())
        };
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    if len == 0 {
        vm.set_property(this, "length", JsValue::from_int(0))?;
        return Ok(JsValue::undefined());
    }
    let first = vm.get_index(this, JsValue::from_int(0))?;
    for k in 1..len {
        let from = JsValue::from_int(k as i32);
        let to = JsValue::from_int((k - 1) as i32);
        if vm.has_property(this, from) {
            let val = vm.get_index(this, from)?;
            vm.set_index(this, to, val)?;
        } else {
            let _ = vm.delete_property(this, to)?;
        }
    }
    let new_len = len - 1;
    let _ = vm.delete_property(this, JsValue::from_int(new_len as i32))?;
    vm.set_property(this, "length", JsValue::from_int(new_len as i32))?;
    Ok(first.or_undefined())
}

fn arr_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.map requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            let mut out = vec![JsValue::empty(); len];
            for (i, slot) in out.iter_mut().enumerate().take(len) {
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                let mapped = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                vm.push_root(mapped);
                *slot = mapped;
            }
            vm.heap.alloc_array(out).map(JsValue::from_handle)
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    for elem in &elems {
        vm.push_root(*elem);
    }
    let mut out = vec![JsValue::empty(); elems.len()];
    for (i, elem) in elems.iter().enumerate() {
        if elem.is_empty() {
            continue;
        }
        let mapped = match vm.call_value(
            cb,
            JsValue::undefined(),
            &[*elem, JsValue::from_int(i as i32), this],
        ) {
            Ok(v) => v,
            Err(err) => {
                vm.restore_roots(root_mark);
                return Err(err);
            }
        };
        vm.push_root(mapped);
        out[i] = mapped;
    }
    let res = vm.heap.alloc_array(out).map(JsValue::from_handle);
    vm.restore_roots(root_mark);
    res
}

fn arr_filter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.filter requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            let mut out = Vec::new();
            for i in 0..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                vm.push_root(elem);
                let keep = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                if vm.is_truthy(keep) {
                    out.push(elem);
                }
            }
            vm.heap.alloc_array(out).map(JsValue::from_handle)
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    for elem in &elems {
        vm.push_root(*elem);
    }
    let mut out = Vec::new();
    for (i, elem) in elems.iter().enumerate() {
        if elem.is_empty() {
            continue;
        }
        let keep = match vm.call_value(
            cb,
            JsValue::undefined(),
            &[*elem, JsValue::from_int(i as i32), this],
        ) {
            Ok(v) => v,
            Err(err) => {
                vm.restore_roots(root_mark);
                return Err(err);
            }
        };
        if vm.is_truthy(keep) {
            out.push(*elem);
        }
    }
    let res = vm.heap.alloc_array(out).map(JsValue::from_handle);
    vm.restore_roots(root_mark);
    res
}

fn arr_reduce(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.reduce requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            let (mut acc, start) = if let Some(init) = args.get(1).copied() {
                (init, 0)
            } else {
                let mut found = None;
                for i in 0..len {
                    match dense_array_slot(vm, h, i) {
                        None => break,
                        Some(raw) if raw.is_empty() => {
                            if let Some(v) = read_array_hole(vm, this, i)? {
                                found = Some((i, v));
                                break;
                            }
                        }
                        Some(raw) => {
                            found = Some((i, raw));
                            break;
                        }
                    }
                }
                if let Some((idx, first)) = found {
                    (first, idx + 1)
                } else {
                    return Err(EcmaError::TypeError(
                        "Reduce of empty array with no initial value".into(),
                    ));
                }
            };
            vm.push_root(acc);
            for i in start..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                acc = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[acc, elem, JsValue::from_int(i as i32), this],
                )?;
                vm.push_root(acc);
            }
            Ok(acc)
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    let (mut acc, start) = if let Some(init) = args.get(1).copied() {
        (init, 0)
    } else if let Some((idx, &first)) = elems.iter().enumerate().find(|(_, e)| !e.is_empty()) {
        (first, idx + 1)
    } else {
        return Err(EcmaError::TypeError(
            "Reduce of empty array with no initial value".into(),
        ));
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(acc);
    for elem in &elems {
        vm.push_root(*elem);
    }
    for (i, elem) in elems.iter().enumerate().skip(start) {
        if elem.is_empty() {
            continue;
        }
        acc = match vm.call_value(
            cb,
            JsValue::undefined(),
            &[acc, *elem, JsValue::from_int(i as i32), this],
        ) {
            Ok(v) => v,
            Err(err) => {
                vm.restore_roots(root_mark);
                return Err(err);
            }
        };
        vm.push_root(acc);
    }
    vm.restore_roots(root_mark);
    Ok(acc)
}

fn arr_reduce_right(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.reduceRight requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            let (mut acc, start_exclusive) = if let Some(init) = args.get(1).copied() {
                (init, len)
            } else {
                let mut found = None;
                for i in (0..len).rev() {
                    match dense_array_slot(vm, h, i) {
                        None => continue,
                        Some(raw) if raw.is_empty() => {
                            if let Some(v) = read_array_hole(vm, this, i)? {
                                found = Some((i, v));
                                break;
                            }
                        }
                        Some(raw) => {
                            found = Some((i, raw));
                            break;
                        }
                    }
                }
                if let Some((idx, last)) = found {
                    (last, idx)
                } else {
                    return Err(EcmaError::TypeError(
                        "Reduce of empty array with no initial value".into(),
                    ));
                }
            };
            vm.push_root(acc);
            for i in (0..start_exclusive).rev() {
                let elem = match dense_array_slot(vm, h, i) {
                    None => continue,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                acc = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[acc, elem, JsValue::from_int(i as i32), this],
                )?;
                vm.push_root(acc);
            }
            Ok(acc)
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    let (mut acc, start_exclusive) = if let Some(init) = args.get(1).copied() {
        (init, elems.len())
    } else if let Some((idx, &last)) = elems.iter().enumerate().rev().find(|(_, e)| !e.is_empty()) {
        (last, idx)
    } else {
        return Err(EcmaError::TypeError(
            "Reduce of empty array with no initial value".into(),
        ));
    };
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    vm.push_root(acc);
    for elem in &elems {
        vm.push_root(*elem);
    }
    for i in (0..start_exclusive).rev() {
        let elem = elems[i];
        if elem.is_empty() {
            continue;
        }
        acc = match vm.call_value(
            cb,
            JsValue::undefined(),
            &[acc, elem, JsValue::from_int(i as i32), this],
        ) {
            Ok(v) => v,
            Err(err) => {
                vm.restore_roots(root_mark);
                return Err(err);
            }
        };
        vm.push_root(acc);
    }
    vm.restore_roots(root_mark);
    Ok(acc)
}

fn arr_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.forEach requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            for i in 0..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                let _ = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
            }
            Ok(JsValue::undefined())
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    for elem in &elems {
        vm.push_root(*elem);
    }
    for (i, elem) in elems.iter().enumerate() {
        if elem.is_empty() {
            continue;
        }
        if let Err(err) = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*elem, JsValue::from_int(i as i32), this],
        ) {
            vm.restore_roots(root_mark);
            return Err(err);
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::undefined())
}

fn arr_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        let start = args
            .first()
            .filter(|v| !v.is_undefined())
            .map(|v| resolve_idx(vm.to_number(*v), len))
            .unwrap_or(0);
        let end = args
            .get(1)
            .filter(|v| !v.is_undefined())
            .map(|v| resolve_idx(vm.to_number(*v), len))
            .unwrap_or(len);
        let sliced = if start < end {
            match vm.heap.get(h) {
                Some(HeapObject::Array(elems)) => elems[start..end].to_vec(),
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let out = vm.heap.alloc_array(sliced)?;
        return Ok(JsValue::from_handle(out));
    }

    if this.is_nullish() {
        return Err(EcmaError::TypeError(
            "Array.prototype.slice called on null or undefined".into(),
        ));
    }
    let len_val = vm.get_property(this, "length")?;
    let raw_len = vm.to_number(len_val);
    let len = if raw_len.is_finite() && raw_len > 0.0 {
        (raw_len.trunc() as usize).min(65_535)
    } else {
        0
    };
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(0);
    let end = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(len);
    let count = end.saturating_sub(start);
    let mut sliced = Vec::with_capacity(count);
    for i in start..end {
        let elem = vm.get_index(this, JsValue::from_int(i as i32))?;
        sliced.push(elem);
    }
    let out = vm.heap.alloc_array(sliced)?;
    Ok(JsValue::from_handle(out))
}

fn arr_join(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let sep = match args.first().filter(|v| !v.is_undefined()) {
        Some(v) => vm.to_js_string(*v)?,
        None => ",".into(),
    };
    let mut parts = Vec::with_capacity(elems.len());
    for e in &elems {
        if e.is_nullish() || e.is_empty() {
            parts.push(String::new());
        } else {
            parts.push(vm.to_js_string(*e)?);
        }
    }
    vm.heap.alloc_string(parts.join(&sep))
}

fn arr_to_string(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    arr_join(vm, this, &[])
}

fn arr_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        for i in 0..len {
            let Some(e) = dense_array_slot(vm, h, i) else {
                break;
            };
            if vm.same_value_zero(e.or_undefined(), needle) {
                return Ok(JsValue::from_bool(true));
            }
        }
        return Ok(JsValue::from_bool(false));
    }
    let (_, elems) = read_array_like(vm, this)?;
    let found = elems
        .iter()
        .any(|e| vm.same_value_zero(e.or_undefined(), needle));
    Ok(JsValue::from_bool(found))
}

fn arr_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        for i in 0..len {
            let Some(e) = dense_array_slot(vm, h, i) else {
                break;
            };
            if !e.is_empty() && vm.strict_eq(e, needle) {
                return Ok(JsValue::from_int(i as i32));
            }
        }
        return Ok(JsValue::from_int(-1));
    }
    let (_, elems) = read_array_like(vm, this)?;
    let pos = elems
        .iter()
        .position(|e| !e.is_empty() && vm.strict_eq(*e, needle))
        .map(|i| i as i32)
        .unwrap_or(-1);
    Ok(JsValue::from_int(pos))
}

fn arr_last_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    if let Some(h) = dense_array_handle(vm, this) {
        let len_usize = dense_array_len(vm, h).unwrap_or(0);
        if len_usize == 0 {
            return Ok(JsValue::from_int(-1));
        }
        let len = len_usize as isize;
        let start = if let Some(from) = args.get(1).copied() {
            let n = vm.to_number(from);
            if n.is_nan() || n == 0.0 {
                0
            } else if n.is_infinite() {
                if n > 0.0 { len - 1 } else { -1 }
            } else {
                let i = n.trunc() as isize;
                if i >= 0 { i.min(len - 1) } else { len + i }
            }
        } else {
            len - 1
        };
        if start < 0 {
            return Ok(JsValue::from_int(-1));
        }
        for i in (0..=start as usize).rev() {
            if let Some(e) = dense_array_slot(vm, h, i)
                && !e.is_empty()
                && vm.strict_eq(e, needle)
            {
                return Ok(JsValue::from_int(i as i32));
            }
        }
        return Ok(JsValue::from_int(-1));
    }
    let (_, elems) = read_array_like(vm, this)?;
    if elems.is_empty() {
        return Ok(JsValue::from_int(-1));
    }
    let len = elems.len() as isize;
    let start = if let Some(from) = args.get(1).copied() {
        let n = vm.to_number(from);
        if n.is_nan() || n == 0.0 {
            0
        } else if n.is_infinite() {
            if n > 0.0 { len - 1 } else { -1 }
        } else {
            let i = n.trunc() as isize;
            if i >= 0 { i.min(len - 1) } else { len + i }
        }
    } else {
        len - 1
    };
    if start < 0 {
        return Ok(JsValue::from_int(-1));
    }
    for i in (0..=start as usize).rev() {
        if !elems[i].is_empty() && vm.strict_eq(elems[i], needle) {
            return Ok(JsValue::from_int(i as i32));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn arr_find(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.find requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            for i in 0..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => JsValue::undefined(),
                    Some(raw) if raw.is_empty() => {
                        read_array_hole(vm, this, i)?.unwrap_or_else(JsValue::undefined)
                    }
                    Some(raw) => raw,
                };
                vm.push_root(elem);
                let ok = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                if vm.is_truthy(ok) {
                    return Ok(elem);
                }
            }
            Ok(JsValue::undefined())
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    for (i, e) in elems.iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if vm.is_truthy(ok) {
            return Ok(*e);
        }
    }
    Ok(JsValue::undefined())
}

fn arr_find_index(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.findIndex requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            for i in 0..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => JsValue::undefined(),
                    Some(raw) if raw.is_empty() => {
                        read_array_hole(vm, this, i)?.unwrap_or_else(JsValue::undefined)
                    }
                    Some(raw) => raw,
                };
                let ok = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                if vm.is_truthy(ok) {
                    return Ok(JsValue::from_int(i as i32));
                }
            }
            Ok(JsValue::from_int(-1))
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    for (i, e) in elems.iter().enumerate() {
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if vm.is_truthy(ok) {
            return Ok(JsValue::from_int(i as i32));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn arr_find_last(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.findLast requires a callback".into()))?;
    for (i, e) in elems.iter().enumerate().rev() {
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if vm.is_truthy(ok) {
            return Ok(*e);
        }
    }
    Ok(JsValue::undefined())
}

fn arr_find_last_index(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.findLastIndex requires a callback".into()))?;
    for (i, e) in elems.iter().enumerate().rev() {
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if vm.is_truthy(ok) {
            return Ok(JsValue::from_int(i as i32));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn arr_some(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.some requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            for i in 0..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                let ok = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                if vm.is_truthy(ok) {
                    return Ok(JsValue::from_bool(true));
                }
            }
            Ok(JsValue::from_bool(false))
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    for (i, e) in elems.iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if vm.is_truthy(ok) {
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn arr_every(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.every requires a callback".into()))?;
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        return vm.with_temp_roots(&[this, cb], |vm| {
            for i in 0..len {
                let elem = match dense_array_slot(vm, h, i) {
                    None => break,
                    Some(raw) if raw.is_empty() => {
                        let Some(v) = read_array_hole(vm, this, i)? else {
                            continue;
                        };
                        v
                    }
                    Some(raw) => raw,
                };
                let ok = vm.call_value(
                    cb,
                    JsValue::undefined(),
                    &[elem, JsValue::from_int(i as i32), this],
                )?;
                if !vm.is_truthy(ok) {
                    return Ok(JsValue::from_bool(false));
                }
            }
            Ok(JsValue::from_bool(true))
        });
    }
    let (_, elems) = read_array_like(vm, this)?;
    for (i, e) in elems.iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if !vm.is_truthy(ok) {
            return Ok(JsValue::from_bool(false));
        }
    }
    Ok(JsValue::from_bool(true))
}

fn arr_splice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = dense_array_handle(vm, this) {
        let len = dense_array_len(vm, h).unwrap_or(0);
        let start = args
            .first()
            .filter(|v| !v.is_undefined())
            .map(|v| resolve_idx(vm.to_number(*v), len))
            .unwrap_or(0);
        let del_count = match args.get(1) {
            None => len.saturating_sub(start),
            Some(v) => {
                let n = vm.to_number(*v);
                if n <= 0.0 || n.is_nan() {
                    0
                } else {
                    (n.trunc() as usize).min(len.saturating_sub(start))
                }
            }
        };
        let items = if args.len() > 2 { &args[2..] } else { &[] };
        let removed: Vec<JsValue> = if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h) {
            a.splice(start..start + del_count, items.iter().copied())
                .collect()
        } else {
            Vec::new()
        };
        vm.heap.refresh_fast_meta(h);
        let out = vm.heap.alloc_array(removed)?;
        return Ok(JsValue::from_handle(out));
    }
    let (opt_h, mut elems) = read_array_like(vm, this)?;
    let len = elems.len();
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(0);
    let del_count = match args.get(1) {
        None => len.saturating_sub(start),
        Some(v) => {
            let n = vm.to_number(*v);
            if n <= 0.0 || n.is_nan() {
                0
            } else {
                (n.trunc() as usize).min(len.saturating_sub(start))
            }
        }
    };
    let items = if args.len() > 2 { &args[2..] } else { &[] };
    let removed: Vec<JsValue> = elems
        .splice(start..start + del_count, items.iter().copied())
        .collect();
    if let Some(h) = opt_h {
        if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h) {
            *a = elems;
        }
    } else {
        let new_len = elems.len();
        for (i, val) in elems.iter().enumerate().skip(start) {
            write_array_like_slot(vm, this, i, *val)?;
        }
        for i in new_len..len {
            let _ = vm.delete_property(this, JsValue::from_int(i as i32))?;
        }
        vm.set_property(this, "length", JsValue::from_int(new_len as i32))?;
    }
    let out = vm.heap.alloc_array(removed)?;
    Ok(JsValue::from_handle(out))
}

fn arr_to_spliced(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, mut elems) = read_array_like(vm, this)?;
    let len = elems.len();
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(0);
    let del_count = match args.get(1) {
        None => len.saturating_sub(start),
        Some(v) => {
            let n = vm.to_number(*v);
            if n <= 0.0 || n.is_nan() {
                0
            } else {
                (n.trunc() as usize).min(len.saturating_sub(start))
            }
        }
    };
    let items = if args.len() > 2 { &args[2..] } else { &[] };
    elems.splice(start..start + del_count, items.iter().copied());
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

#[inline]
fn call_sort_cmp(
    vm: &mut Vm,
    cmp_fn: JsValue,
    #[cfg(feature = "jit")] fast_cmp: &mut Option<crate::vm::FastJsComparator>,
    a: JsValue,
    b: JsValue,
) -> EcmaResult<JsValue> {
    #[cfg(feature = "jit")]
    if let Some(fast) = fast_cmp.as_mut() {
        return vm.call_fast_cmp(fast, cmp_fn, a, b);
    }
    vm.call_value(cmp_fn, JsValue::undefined(), &[a, b])
}

fn merge_sort_with_cmp(
    vm: &mut Vm,
    slice: &mut [JsValue],
    scratch: &mut [JsValue],
    cmp_fn: JsValue,
    #[cfg(feature = "jit")] fast_cmp: &mut Option<crate::vm::FastJsComparator>,
) -> EcmaResult<()> {
    let len = slice.len();
    if len <= 16 {
        for i in 1..len {
            let mut j = i;
            while j > 0 {
                let res = call_sort_cmp(
                    vm,
                    cmp_fn,
                    #[cfg(feature = "jit")]
                    fast_cmp,
                    slice[j - 1],
                    slice[j],
                )?;
                if vm.to_number(res) > 0.0 {
                    slice.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        return Ok(());
    }
    let mid = len / 2;
    merge_sort_with_cmp(
        vm,
        &mut slice[..mid],
        &mut scratch[..mid],
        cmp_fn,
        #[cfg(feature = "jit")]
        fast_cmp,
    )?;
    merge_sort_with_cmp(
        vm,
        &mut slice[mid..],
        &mut scratch[mid..],
        cmp_fn,
        #[cfg(feature = "jit")]
        fast_cmp,
    )?;
    let mut i = 0usize;
    let mut j = mid;
    let mut k = 0usize;
    while i < mid && j < len {
        let res = call_sort_cmp(
            vm,
            cmp_fn,
            #[cfg(feature = "jit")]
            fast_cmp,
            slice[i],
            slice[j],
        )?;
        if vm.to_number(res) > 0.0 {
            scratch[k] = slice[j];
            j += 1;
        } else {
            scratch[k] = slice[i];
            i += 1;
        }
        k += 1;
    }
    if i < mid {
        scratch[k..k + (mid - i)].copy_from_slice(&slice[i..mid]);
    }
    if j < len {
        scratch[k..k + (len - j)].copy_from_slice(&slice[j..len]);
    }
    slice.copy_from_slice(&scratch[..len]);
    Ok(())
}

fn sort_elements(vm: &mut Vm, elems: &mut [JsValue], cmp: Option<JsValue>) -> EcmaResult<()> {
    let mut defined = Vec::with_capacity(elems.len());
    let mut undef_count = 0usize;
    let mut hole_count = 0usize;
    for &v in elems.iter() {
        if v.is_empty() {
            hole_count += 1;
        } else if v.is_undefined() {
            undef_count += 1;
        } else {
            defined.push(v);
        }
    }
    if let Some(cmp_fn) = cmp {
        let mark = vm.save_roots();
        vm.push_root(cmp_fn);
        for &v in &defined {
            vm.push_root(v);
        }
        let mut scratch = if defined.len() > 16 {
            vec![JsValue::undefined(); defined.len()]
        } else {
            Vec::new()
        };
        #[cfg(feature = "jit")]
        let mut fast_cmp = vm.prepare_fast_cmp(cmp_fn, defined.len());
        let res = merge_sort_with_cmp(
            vm,
            &mut defined,
            &mut scratch,
            cmp_fn,
            #[cfg(feature = "jit")]
            &mut fast_cmp,
        );
        #[cfg(feature = "jit")]
        if let Some(fast) = fast_cmp {
            vm.finish_fast_cmp(fast);
        }
        vm.restore_roots(mark);
        res?;
    } else {
        let mut keyed: Vec<(String, JsValue)> =
            defined.iter().map(|&v| (vm.format_value(v), v)).collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        for (slot, (_, v)) in defined.iter_mut().zip(keyed) {
            *slot = v;
        }
    }
    let def_len = defined.len();
    elems[..def_len].copy_from_slice(&defined);
    elems[def_len..def_len + undef_count].fill(JsValue::undefined());
    elems[def_len + undef_count..def_len + undef_count + hole_count].fill(JsValue::empty());
    Ok(())
}

fn arr_sort(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (opt_h, mut elems) = read_array_like(vm, this)?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    sort_elements(vm, &mut elems, cmp)?;
    if let Some(h) = opt_h {
        if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h) {
            *a = elems;
        }
    } else {
        for (i, val) in elems.iter().enumerate() {
            write_array_like_slot(vm, this, i, *val)?;
        }
    }
    Ok(this)
}

fn arr_to_sorted(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, mut elems) = read_array_like(vm, this)?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    sort_elements(vm, &mut elems, cmp)?;
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

fn arr_reverse(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h) {
            a.reverse();
        }
        return Ok(this);
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let middle = len / 2;
    for lower in 0..middle {
        let upper = len - lower - 1;
        let lower_key = JsValue::from_int(lower as i32);
        let upper_key = JsValue::from_int(upper as i32);
        let lower_exists = vm.has_property(this, lower_key);
        let lower_val = if lower_exists {
            vm.get_index(this, lower_key)?
        } else {
            JsValue::empty()
        };
        let upper_exists = vm.has_property(this, upper_key);
        let upper_val = if upper_exists {
            vm.get_index(this, upper_key)?
        } else {
            JsValue::empty()
        };
        match (lower_exists, upper_exists) {
            (true, true) => {
                vm.set_index(this, lower_key, upper_val)?;
                vm.set_index(this, upper_key, lower_val)?;
            }
            (false, true) => {
                vm.set_index(this, lower_key, upper_val)?;
                let _ = vm.delete_property(this, upper_key)?;
            }
            (true, false) => {
                let _ = vm.delete_property(this, lower_key)?;
                vm.set_index(this, upper_key, lower_val)?;
            }
            (false, false) => {}
        }
    }
    Ok(this)
}

fn arr_to_reversed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, mut elems) = read_array_like(vm, this)?;
    elems.reverse();
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

fn arr_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, mut elems) = read_array_like(vm, this)?;
    let raw = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    let ilen = elems.len() as isize;
    let i = raw.trunc() as isize;
    let idx = if i < 0 { ilen + i } else { i };
    if idx < 0 || idx >= ilen {
        return Err(EcmaError::RangeError("Invalid index for Array.with".into()));
    }
    elems[idx as usize] = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let out = vm.heap.alloc_array(elems)?;
    Ok(JsValue::from_handle(out))
}

fn arr_concat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, mut out) = read_array_like(vm, this)?;
    for arg in args {
        if let Some(h) = arg.as_handle()
            && let Some(HeapObject::Array(a)) = vm.heap.get(h)
        {
            out.extend_from_slice(a);
        } else {
            out.push(*arg);
        }
    }
    let h = vm.heap.alloc_array(out)?;
    Ok(JsValue::from_handle(h))
}

fn flatten_recursive(vm: &Vm, elems: &[JsValue], depth: usize, out: &mut Vec<JsValue>) {
    for e in elems {
        if e.is_empty() {
            continue;
        }
        if depth > 0
            && let Some(h) = e.as_handle()
            && let Some(HeapObject::Array(inner)) = vm.heap.get(h)
        {
            let cloned = inner.clone();
            flatten_recursive(vm, &cloned, depth - 1, out);
        } else {
            out.push(*e);
        }
    }
}

fn arr_flat(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let depth = match args.first().copied() {
        None => 1usize,
        Some(v) if v.is_undefined() => 1usize,
        Some(v) => {
            let n = vm.to_number(v);
            if n.is_infinite() && n > 0.0 {
                64
            } else if n <= 0.0 || n.is_nan() {
                0
            } else {
                (n.trunc() as usize).min(64)
            }
        }
    };
    let mut out = Vec::new();
    flatten_recursive(vm, &elems, depth, &mut out);
    let h = vm.heap.alloc_array(out)?;
    Ok(JsValue::from_handle(h))
}

fn arr_flat_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.flatMap requires a callback".into()))?;
    let mut out = Vec::new();
    for (i, e) in elems.iter().enumerate() {
        if e.is_empty() {
            continue;
        }
        let mapped = vm.call_value(
            cb,
            JsValue::undefined(),
            &[*e, JsValue::from_int(i as i32), this],
        )?;
        if let Some(h) = mapped.as_handle()
            && let Some(HeapObject::Array(inner)) = vm.heap.get(h)
        {
            out.extend_from_slice(inner);
        } else {
            out.push(mapped);
        }
    }
    let h = vm.heap.alloc_array(out)?;
    Ok(JsValue::from_handle(h))
}

fn arr_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let raw = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    let ilen = elems.len() as isize;
    let i = raw.trunc() as isize;
    let idx = if i < 0 { ilen + i } else { i };
    if idx < 0 || idx >= ilen {
        return Ok(JsValue::undefined());
    }
    Ok(elems[idx as usize].or_undefined())
}

fn arr_fill(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if let Some(h) = array_handle(vm, this) {
        let len = match vm.heap.get(h) {
            Some(HeapObject::Array(a)) => a.len(),
            _ => 0,
        };
        let val = args.first().copied().unwrap_or_else(JsValue::undefined);
        let start = args
            .get(1)
            .filter(|v| !v.is_undefined())
            .map(|v| resolve_idx(vm.to_number(*v), len))
            .unwrap_or(0);
        let end = args
            .get(2)
            .filter(|v| !v.is_undefined())
            .map(|v| resolve_idx(vm.to_number(*v), len))
            .unwrap_or(len);
        if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h) {
            for slot in a.iter_mut().take(end).skip(start) {
                *slot = val;
            }
        }
        return Ok(this);
    }
    require_object_like(this)?;
    let len = to_length(vm, this)?;
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let start = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(0);
    let end = args
        .get(2)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(len);
    for i in start..end {
        vm.set_index(this, JsValue::from_int(i as i32), val)?;
    }
    Ok(this)
}

fn arr_copy_within(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (opt_h, mut elems) = read_array_like(vm, this)?;
    let len = elems.len();
    let target = resolve_idx(
        vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined)),
        len,
    );
    let start = resolve_idx(
        vm.to_number(args.get(1).copied().unwrap_or_else(JsValue::undefined)),
        len,
    );
    let end = args
        .get(2)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_idx(vm.to_number(*v), len))
        .unwrap_or(len);
    let count = end.saturating_sub(start).min(len.saturating_sub(target));
    let copied: Vec<JsValue> = elems[start..start + count].to_vec();
    for (i, v) in copied.into_iter().enumerate() {
        elems[target + i] = v;
    }
    if let Some(h) = opt_h {
        if let Some(HeapObject::Array(a)) = vm.heap.get_mut(h) {
            *a = elems;
        }
    } else {
        for (i, &val) in elems.iter().enumerate().skip(target).take(count) {
            write_array_like_slot(vm, this, i, val)?;
        }
    }
    Ok(this)
}

fn arr_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let mut pairs = Vec::with_capacity(elems.len());
    for (i, e) in elems.into_iter().enumerate() {
        let pair = vm
            .heap
            .alloc_array(vec![JsValue::from_int(i as i32), e.or_undefined()])?;
        pairs.push(JsValue::from_handle(pair));
    }
    let arr = vm.heap.alloc_array(pairs)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::Array {
            array: arr,
            index: 0,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

fn arr_keys(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = read_array_like(vm, this)?;
    let keys: Vec<JsValue> = (0..elems.len())
        .map(|i| JsValue::from_int(i as i32))
        .collect();
    let arr = vm.heap.alloc_array(keys)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::Array {
            array: arr,
            index: 0,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

fn arr_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let arr = match array_handle(vm, this) {
        Some(h) => h,
        None => {
            let (_, elems) = read_array_like(vm, this)?;
            vm.heap.alloc_array(elems)?
        }
    };
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::Array {
            array: arr,
            index: 0,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use crate::Realm;

    fn eval_str(src: &str) -> String {
        let mut realm = Realm::new().expect("realm init");
        let val = realm.eval(src).expect("eval ok");
        realm.format_value(val)
    }

    #[test]
    fn unshift_prepends_in_order_and_returns_length() {
        assert_eq!(
            eval_str("const a = [2, 3]; const len = a.unshift(0, 1); len + ':' + a.join(',')"),
            "4:0,1,2,3"
        );
        assert_eq!(eval_str("const a = [1, 2]; a.unshift()"), "2");
        assert_eq!(
            eval_str("const a = []; a.unshift('x', 'y') + ':' + a.join(',')"),
            "2:x,y"
        );
    }

    #[test]
    fn shift_removes_first_or_returns_undefined() {
        assert_eq!(
            eval_str("const a = [10, 20, 30]; a.shift() + ':' + a.join(',')"),
            "10:20,30"
        );
        assert_eq!(eval_str("[].shift()"), "undefined");
    }

    #[test]
    fn to_string_joins_with_comma() {
        assert_eq!(eval_str("[1, null, undefined, 4].toString()"), "1,,,4");
    }

    #[test]
    fn last_index_of_searches_backward() {
        assert_eq!(eval_str("[1, 2, 3, 2, 1].lastIndexOf(2)"), "3");
        assert_eq!(eval_str("[1, 2, 3, 2, 1].lastIndexOf(2, 2)"), "1");
        assert_eq!(eval_str("[1, 2, 3, 2, 1].lastIndexOf(2, -3)"), "1");
        assert_eq!(eval_str("[1, 2, 3].lastIndexOf(9)"), "-1");
        assert_eq!(eval_str("[].lastIndexOf(1)"), "-1");
    }

    #[test]
    fn reduce_right_folds_from_end() {
        assert_eq!(
            eval_str("['a', 'b', 'c'].reduceRight((acc, x) => acc + x)"),
            "cba"
        );
        assert_eq!(
            eval_str("[1, 2, 3].reduceRight((acc, x) => acc + x, 10)"),
            "16"
        );
    }

    #[test]
    fn array_is_array_unwraps_proxies() {
        assert_eq!(eval_str("Array.isArray(new Proxy([], {}))"), "true");
        assert_eq!(
            eval_str("Array.isArray(new Proxy(new Proxy([], {}), {}))"),
            "true"
        );
        assert_eq!(eval_str("Array.isArray(new Proxy({}, {}))"), "false");
        assert_eq!(
            eval_str(
                r#"
                let res = "no-error";
                const r = Proxy.revocable([], {});
                r.revoke();
                try {
                    Array.isArray(r.proxy);
                } catch (e) {
                    res = e.name;
                }
                res;
                "#
            ),
            "TypeError"
        );
    }

    #[test]
    fn tagged_template_object_caching_and_gc() {
        let mut realm = crate::Realm::new().expect("create realm");
        let ok = realm
            .eval(
                r#"
                function f(x) { return ((s) => s)`a${x}b`; }
                function g1() { return ((s) => s)`hello`; }
                function g2() { return ((s) => s)`hello`; }
                const t1 = f(1);
                const t2 = f(2);
                globalThis.__t1 = t1;
                t1 === t2
                    && t1.raw === t2.raw
                    && t1.hasOwnProperty("raw")
                    && g1() !== g2()
                    && g1() === g1();
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
        let _ = realm.collect_garbage();
        let after_gc = realm
            .eval(
                r#"
                for (let i = 0; i < 50; i++) { const tmp = { a: i, b: [i, i + 1] }; }
                globalThis.__t1 === f(3) && globalThis.__t1.raw === f(4).raw;
                "#,
            )
            .expect("eval after gc");
        assert_eq!(after_gc.as_bool(), Some(true));
    }

    #[test]
    fn array_sort_stable_merge_and_partition() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                // Stability across >= 32 elements with comparator merge sort
                const items = [];
                for (let i = 0; i < 40; i++) {
                    items.push({ k: i % 5, id: i });
                }
                items.sort((a, b) => a.k - b.k);
                let stableOk = true;
                for (let i = 1; i < items.length; i++) {
                    if (items[i].k < items[i - 1].k) stableOk = false;
                    if (items[i].k === items[i - 1].k && items[i].id < items[i - 1].id) stableOk = false;
                }

                // Partition [defined] ++ [undefined] ++ [holes] for comparator sort
                const sparseCmp = [3, 0, undefined, 1, 0, 2, undefined];
                delete sparseCmp[1];
                delete sparseCmp[4];
                sparseCmp.sort((a, b) => a - b);
                const cmpPartOk = sparseCmp.length === 7
                    && sparseCmp[0] === 1 && sparseCmp[1] === 2 && sparseCmp[2] === 3
                    && sparseCmp[3] === undefined && sparseCmp[4] === undefined
                    && (3 in sparseCmp) && (4 in sparseCmp)
                    && !(5 in sparseCmp) && !(6 in sparseCmp);

                // Partition [defined] ++ [undefined] ++ [holes] for default ToString sort
                const sparseDef = [10, 0, undefined, 2, 0, 1, undefined];
                delete sparseDef[1];
                delete sparseDef[4];
                sparseDef.sort();
                const defPartOk = sparseDef.length === 7
                    && sparseDef[0] === 1 && sparseDef[1] === 10 && sparseDef[2] === 2
                    && sparseDef[3] === undefined && sparseDef[4] === undefined
                    && (3 in sparseDef) && (4 in sparseDef)
                    && !(5 in sparseDef) && !(6 in sparseDef);

                // Comparator throw propagates cleanly
                let threw = false;
                try {
                    [3, 1, 2].sort(() => { throw new RangeError("boom"); });
                } catch (e) {
                    threw = e instanceof RangeError;
                }

                stableOk && cmpPartOk && defPartOk && threw;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }

    #[test]
    fn array_hof_inherited_hole_and_mutation() {
        let mut realm = Realm::new().expect("realm");
        let ok = realm
            .eval(
                r#"
                Array.prototype[1] = 42;
                let protoOk = false;
                try {
                    const sparse = [10, 0, 30];
                    delete sparse[1];
                    const mapped = sparse.map(x => x + 1);
                    const sum = sparse.reduce((a, b) => a + b, 0);
                    const found = sparse.find(x => x === 42);
                    const foundIdx = sparse.findIndex(x => x === 42);
                    protoOk = mapped[0] === 11 && mapped[1] === 43 && mapped[2] === 31
                        && sum === 82
                        && found === 42
                        && foundIdx === 1;
                } finally {
                    delete Array.prototype[1];
                }

                // Callback shrinking this.length must not visit deleted trailing elements
                const shrink = [1, 2, 3, 4];
                const seen = [];
                shrink.forEach((v, i, a) => {
                    seen.push(v);
                    if (i === 0) a.length = 2;
                });
                const shrinkOk = seen.length === 2 && seen[0] === 1 && seen[1] === 2;

                protoOk && shrinkOk;
                "#,
            )
            .expect("eval");
        assert_eq!(ok.as_bool(), Some(true));
    }
}
