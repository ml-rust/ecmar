//! `Array.prototype` methods.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::HeapObject;
use crate::value::{Handle, JsValue};
use crate::vm::Vm;

pub(crate) fn install(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 10] = [
        ("push", arr_push),
        ("pop", arr_pop),
        ("map", arr_map),
        ("filter", arr_filter),
        ("reduce", arr_reduce),
        ("forEach", arr_for_each),
        ("slice", arr_slice),
        ("join", arr_join),
        ("includes", arr_includes),
        ("indexOf", arr_index_of),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }
    Ok(())
}

fn clone_elements(vm: &Vm, this: JsValue) -> EcmaResult<(Handle, Vec<JsValue>)> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected array receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::Array(elems)) => Ok((h, elems.clone())),
        _ => Err(EcmaError::TypeError("Expected array receiver".into())),
    }
}

fn arr_push(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, _) = clone_elements(vm, this)?;
    vm.heap.grow_accounting(args.len().saturating_mul(8))?;
    let len = if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(h) {
        elems.extend_from_slice(args);
        elems.len()
    } else {
        0
    };
    Ok(JsValue::from_int(len as i32))
}

fn arr_pop(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, _) = clone_elements(vm, this)?;
    let popped = if let Some(HeapObject::Array(elems)) = vm.heap.get_mut(h) {
        elems.pop()
    } else {
        None
    };
    if let Some(val) = popped {
        vm.heap.shrink_accounting(8);
        Ok(val)
    } else {
        Ok(JsValue::undefined())
    }
}

fn arr_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = clone_elements(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.map requires a callback".into()))?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    for elem in &elems {
        vm.push_root(*elem);
    }
    let mut out = Vec::with_capacity(elems.len());
    for (i, elem) in elems.iter().enumerate() {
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
        out.push(mapped);
    }
    let res = vm.heap.alloc_array(out).map(JsValue::from_handle);
    vm.restore_roots(root_mark);
    res
}

fn arr_filter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = clone_elements(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.filter requires a callback".into()))?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    for elem in &elems {
        vm.push_root(*elem);
    }
    let mut out = Vec::new();
    for (i, elem) in elems.iter().enumerate() {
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
    let (_, elems) = clone_elements(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.reduce requires a callback".into()))?;
    let (mut acc, start) = if let Some(init) = args.get(1).copied() {
        (init, 0)
    } else if let Some(first) = elems.first().copied() {
        (first, 1)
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

fn arr_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = clone_elements(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("Array.forEach requires a callback".into()))?;
    let root_mark = vm.save_roots();
    vm.push_root(this);
    vm.push_root(cb);
    for elem in &elems {
        vm.push_root(*elem);
    }
    for (i, elem) in elems.iter().enumerate() {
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
    let (_, elems) = clone_elements(vm, this)?;
    let len = elems.len() as isize;
    let resolve = |val: Option<&JsValue>, default: isize| -> usize {
        let Some(v) = val else {
            return default.max(0) as usize;
        };
        let n = vm.to_number(*v) as isize;
        let idx = if n < 0 { len + n } else { n };
        idx.clamp(0, len) as usize
    };
    let start = resolve(args.first(), 0);
    let end = resolve(args.get(1), len);
    let sliced = if start < end {
        elems[start..end].to_vec()
    } else {
        Vec::new()
    };
    let h = vm.heap.alloc_array(sliced)?;
    Ok(JsValue::from_handle(h))
}

fn arr_join(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = clone_elements(vm, this)?;
    let sep = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| vm.format_value(*v))
        .unwrap_or_else(|| ",".into());
    let joined = elems
        .iter()
        .map(|e| {
            if e.is_nullish() {
                String::new()
            } else {
                vm.format_value(*e)
            }
        })
        .collect::<Vec<_>>()
        .join(&sep);
    vm.heap.alloc_string(joined)
}

fn arr_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = clone_elements(vm, this)?;
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let found = elems.iter().any(|e| vm.strict_eq(*e, needle));
    Ok(JsValue::from_bool(found))
}

fn arr_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, elems) = clone_elements(vm, this)?;
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let pos = elems
        .iter()
        .position(|e| vm.strict_eq(*e, needle))
        .map(|i| i as i32)
        .unwrap_or(-1);
    Ok(JsValue::from_int(pos))
}
