//! `Iterator.from` and ES2025 Iterator Helper methods on `Iterator.prototype`.

use crate::builtins::generator::make_iter_result;
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{HeapObject, IteratorSource, JsIterator};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Installs `Iterator` global, `Iterator.from`, and `Iterator.prototype` helpers.
pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 11] = [
        ("next", iter_next_method),
        ("map", iter_map),
        ("filter", iter_filter),
        ("take", iter_take),
        ("drop", iter_drop),
        ("flatMap", iter_flat_map),
        ("reduce", iter_reduce),
        ("toArray", iter_to_array),
        ("forEach", iter_for_each),
        ("some", iter_some),
        ("every", iter_every),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    let find_fn = vm.alloc_builtin(iter_find)?;
    let _ = vm
        .heap
        .set_property(proto, "find", find_fn, &mut vm.shapes)?;

    let ctor = vm.alloc_builtin(iterator_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let from_fn = vm.alloc_builtin(iterator_from)?;
        vm.set_native_prop(nid, "from", from_fn)?;
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(proto))?;
    }
    vm.globals.insert("Iterator".into(), ctor);
    Ok(())
}

fn iterator_ctor(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Err(EcmaError::TypeError(
        "Iterator is not directly constructible".into(),
    ))
}

/// Wraps any iterable or iterator into a `HeapObject::Iterator` handle.
pub(crate) fn make_iterator_handle(vm: &mut Vm, val: JsValue) -> EcmaResult<Handle> {
    let Some(h) = val.as_handle() else {
        return Err(EcmaError::TypeError("Value is not iterable".into()));
    };
    if h.kind() == HeapKind::Iterator {
        return Ok(h);
    }
    let source = match h.kind() {
        HeapKind::Array => IteratorSource::Array { array: h, index: 0 },
        HeapKind::TypedArray => IteratorSource::TypedArray { array: h, index: 0 },
        HeapKind::String => {
            let text = vm
                .heap
                .get_string(h)
                .map(std::borrow::Cow::into_owned)
                .unwrap_or_default();
            IteratorSource::String { text, index: 0 }
        }
        HeapKind::Map => IteratorSource::Map { map: h, index: 0 },
        HeapKind::Set => IteratorSource::Set { set: h, index: 0 },
        HeapKind::Generator => IteratorSource::Wrapped(val),
        HeapKind::Object | HeapKind::Proxy => {
            if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
                let Some(ih) = iter.as_handle() else {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                };
                if ih.kind() == HeapKind::Iterator {
                    return Ok(ih);
                }
                return vm.heap.alloc(HeapObject::Iterator(JsIterator {
                    source: IteratorSource::Wrapped(iter),
                }));
            }
            if h.kind() == HeapKind::Object
                && vm.heap.get_own_property(h, "next", &vm.shapes).is_some()
            {
                IteratorSource::Wrapped(val)
            } else {
                return Err(EcmaError::TypeError("Object is not iterable".into()));
            }
        }
        _ => return Err(EcmaError::TypeError("Value is not iterable".into())),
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

/// Advances a `HeapObject::Iterator` handle by one step, returning `Ok(Some(val))` or `Ok(None)`.
pub(crate) fn next_iterator_value(vm: &mut Vm, iter_h: Handle) -> EcmaResult<Option<JsValue>> {
    let src = match vm.heap.get(iter_h) {
        Some(HeapObject::Iterator(it)) => it.source.clone(),
        _ => return Ok(None),
    };
    match src {
        IteratorSource::Array { array, index } => {
            let elem = match vm.heap.get(array) {
                Some(HeapObject::Array(a)) => a.get(index).copied(),
                _ => None,
            };
            if let Some(v) = elem {
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                    it.source = IteratorSource::Array {
                        array,
                        index: index + 1,
                    };
                }
                Ok(Some(v))
            } else {
                Ok(None)
            }
        }
        IteratorSource::TypedArray { array, index } => {
            let len = match vm.heap.get(array) {
                Some(HeapObject::TypedArray(ta)) => ta.length,
                _ => 0,
            };
            if index < len {
                let v = crate::builtins::typed_array_get_mut(&mut vm.heap, array, index)
                    .unwrap_or_else(JsValue::undefined);
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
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
        IteratorSource::String { text, index } => {
            if let Some(ch) = text.chars().nth(index) {
                let s = vm.heap.alloc_string(ch.to_string())?;
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                    it.source = IteratorSource::String {
                        text,
                        index: index + 1,
                    };
                }
                Ok(Some(s))
            } else {
                Ok(None)
            }
        }
        IteratorSource::Map { map, index } => {
            let pair = match vm.heap.get(map) {
                Some(HeapObject::Map(m)) => m.entries.get(index).copied(),
                _ => None,
            };
            if let Some((k, v)) = pair {
                let arr = vm.heap.alloc_array(vec![k, v])?;
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                    it.source = IteratorSource::Map {
                        map,
                        index: index + 1,
                    };
                }
                Ok(Some(JsValue::from_handle(arr)))
            } else {
                Ok(None)
            }
        }
        IteratorSource::Set { set, index } => {
            let elem = match vm.heap.get(set) {
                Some(HeapObject::Set(s)) => s.entries.get(index).copied(),
                _ => None,
            };
            if let Some(v) = elem {
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                    it.source = IteratorSource::Set {
                        set,
                        index: index + 1,
                    };
                }
                Ok(Some(v))
            } else {
                Ok(None)
            }
        }
        IteratorSource::Wrapped(val) => {
            let Some(wh) = val.as_handle() else {
                return Ok(None);
            };
            let step = if wh.kind() == HeapKind::Generator {
                vm.resume_generator(wh, JsValue::undefined(), None)?
            } else {
                let next_fn = vm.get_prop_ic(val, "next", u32::MAX, 0)?;
                if next_fn.is_undefined() {
                    return Err(EcmaError::TypeError(
                        "Iterator missing next() method".into(),
                    ));
                }
                vm.call_value(next_fn, val, &[])?
            };
            let done = vm
                .get_prop_ic(step, "done", u32::MAX, 0)
                .map(|v| vm.is_truthy(v))
                .unwrap_or(true);
            if done {
                Ok(None)
            } else {
                Ok(Some(vm.get_prop_ic(step, "value", u32::MAX, 0)?))
            }
        }
        IteratorSource::MapOp {
            source,
            callback,
            index,
        } => {
            let Some(v) = next_iterator_value(vm, source)? else {
                return Ok(None);
            };
            if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                it.source = IteratorSource::MapOp {
                    source,
                    callback,
                    index: index + 1,
                };
            }
            let mapped = vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(index as i32)],
            )?;
            Ok(Some(mapped))
        }
        IteratorSource::FilterOp {
            source,
            callback,
            mut index,
        } => loop {
            let Some(v) = next_iterator_value(vm, source)? else {
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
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
            let keep = vm.call_value(
                callback,
                JsValue::undefined(),
                &[v, JsValue::from_int(cur_idx as i32)],
            )?;
            if vm.is_truthy(keep) {
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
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
                return Ok(None);
            }
            let Some(v) = next_iterator_value(vm, source)? else {
                return Ok(None);
            };
            if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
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
                if next_iterator_value(vm, source)?.is_none() {
                    if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                        it.source = IteratorSource::DropOp {
                            source,
                            remaining: 0,
                        };
                    }
                    return Ok(None);
                }
                remaining -= 1;
            }
            if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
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
        } => loop {
            if let Some(in_val) = inner {
                let in_h = make_iterator_handle(vm, in_val)?;
                if let Some(v) = next_iterator_value(vm, in_h)? {
                    if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                        it.source = IteratorSource::FlatMapOp {
                            source,
                            callback,
                            index,
                            inner: Some(JsValue::from_handle(in_h)),
                        };
                    }
                    return Ok(Some(v));
                }
            }
            let Some(outer_v) = next_iterator_value(vm, source)? else {
                if let Some(HeapObject::Iterator(it)) = vm.heap.get_mut(iter_h) {
                    it.source = IteratorSource::FlatMapOp {
                        source,
                        callback,
                        index,
                        inner: None,
                    };
                }
                return Ok(None);
            };
            let cur_idx = index;
            index += 1;
            let mapped = vm.call_value(
                callback,
                JsValue::undefined(),
                &[outer_v, JsValue::from_int(cur_idx as i32)],
            )?;
            let in_h = make_iterator_handle(vm, mapped)?;
            inner = Some(JsValue::from_handle(in_h));
        },
    }
}

fn require_iter_handle(vm: &mut Vm, this: JsValue) -> EcmaResult<Handle> {
    make_iterator_handle(vm, this)
}

fn iterator_from(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let h = make_iterator_handle(vm, val)?;
    Ok(JsValue::from_handle(h))
}

fn iter_next_method(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let h = require_iter_handle(vm, this)?;
    match next_iterator_value(vm, h)? {
        Some(v) => make_iter_result(vm, v, false),
        None => make_iter_result(vm, JsValue::undefined(), true),
    }
}

fn iter_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.map requires a callback".into()))?;
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::MapOp {
            source,
            callback,
            index: 0,
        },
    }))?;
    Ok(JsValue::from_handle(h))
}

fn iter_filter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.filter requires a callback".into()))?;
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::FilterOp {
            source,
            callback,
            index: 0,
        },
    }))?;
    Ok(JsValue::from_handle(h))
}

fn iter_take(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let n = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    if n.is_nan() || n < 0.0 {
        return Err(EcmaError::RangeError(
            "Iterator.take limit must be a non-negative number".into(),
        ));
    }
    let remaining = if n.is_infinite() {
        usize::MAX
    } else {
        n as usize
    };
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::TakeOp { source, remaining },
    }))?;
    Ok(JsValue::from_handle(h))
}

fn iter_drop(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let n = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    if n.is_nan() || n < 0.0 {
        return Err(EcmaError::RangeError(
            "Iterator.drop limit must be a non-negative number".into(),
        ));
    }
    let remaining = if n.is_infinite() {
        usize::MAX
    } else {
        n as usize
    };
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::DropOp { source, remaining },
    }))?;
    Ok(JsValue::from_handle(h))
}

fn iter_flat_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.flatMap requires a callback".into()))?;
    let h = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::FlatMapOp {
            source,
            callback,
            index: 0,
            inner: None,
        },
    }))?;
    Ok(JsValue::from_handle(h))
}

fn iter_reduce(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.reduce requires a callback".into()))?;
    let mut index = 0i32;
    let mut acc = if let Some(init) = args.get(1).copied() {
        init
    } else if let Some(first) = next_iterator_value(vm, source)? {
        index = 1;
        first
    } else {
        return Err(EcmaError::TypeError(
            "Reduce of empty iterator with no initial value".into(),
        ));
    };
    while let Some(v) = next_iterator_value(vm, source)? {
        acc = vm.call_value(
            callback,
            JsValue::undefined(),
            &[acc, v, JsValue::from_int(index)],
        )?;
        index += 1;
    }
    Ok(acc)
}

fn iter_to_array(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let items = collect_iterable(vm, this)?;
    let h = vm.heap.alloc_array(items)?;
    Ok(JsValue::from_handle(h))
}

fn iter_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.forEach requires a callback".into()))?;
    let mut index = 0i32;
    while let Some(v) = next_iterator_value(vm, source)? {
        let _ = vm.call_value(
            callback,
            JsValue::undefined(),
            &[v, JsValue::from_int(index)],
        )?;
        index += 1;
    }
    Ok(JsValue::undefined())
}

fn iter_some(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.some requires a callback".into()))?;
    let mut index = 0i32;
    while let Some(v) = next_iterator_value(vm, source)? {
        let ok = vm.call_value(
            callback,
            JsValue::undefined(),
            &[v, JsValue::from_int(index)],
        )?;
        if vm.is_truthy(ok) {
            return Ok(JsValue::from_bool(true));
        }
        index += 1;
    }
    Ok(JsValue::from_bool(false))
}

fn iter_every(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.every requires a callback".into()))?;
    let mut index = 0i32;
    while let Some(v) = next_iterator_value(vm, source)? {
        let ok = vm.call_value(
            callback,
            JsValue::undefined(),
            &[v, JsValue::from_int(index)],
        )?;
        if !vm.is_truthy(ok) {
            return Ok(JsValue::from_bool(false));
        }
        index += 1;
    }
    Ok(JsValue::from_bool(true))
}

fn iter_find(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let source = require_iter_handle(vm, this)?;
    let callback = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Iterator.find requires a callback".into()))?;
    let mut index = 0i32;
    while let Some(v) = next_iterator_value(vm, source)? {
        let ok = vm.call_value(
            callback,
            JsValue::undefined(),
            &[v, JsValue::from_int(index)],
        )?;
        if vm.is_truthy(ok) {
            return Ok(v);
        }
        index += 1;
    }
    Ok(JsValue::undefined())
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
