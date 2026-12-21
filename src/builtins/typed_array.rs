//! `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Atomics`, and all 12 `TypedArray` views.

use crate::builtins::bigint::to_bigint_value;
use crate::builtins::iterator::{collect_iterable, next_iterator_value};
use crate::error::{EcmaError, EcmaResult};
use crate::heap::{
    Heap, HeapObject, IteratorSource, JsArrayBuffer, JsDataView, JsIterator, JsTypedArray,
    TypedArrayKind,
};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Decodes an IEEE-754 binary16 bit pattern into an `f64`.
#[inline]
pub(crate) fn f16_to_f64(bits: u16) -> f64 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f64::from(f32::from_bits(f32_bits))
}

/// Encodes an `f64` into an IEEE-754 binary16 bit pattern using round-to-nearest-even.
#[inline]
pub(crate) fn f64_to_f16(val: f64) -> u16 {
    let f = val as f32;
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        if frac != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | 0x80_0000;
        let shift = (14 - new_exp) as u32;
        let round_bit = 1u32 << (shift - 1);
        let sticky = mant & (round_bit - 1);
        let mut h = (mant >> shift) as u16;
        if (mant & round_bit) != 0 && (sticky != 0 || (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let round_bit = 0x1000u32;
    let sticky = frac & 0x0fff;
    let mut h = ((new_exp as u16) << 10) | ((frac >> 13) as u16);
    if (frac & round_bit) != 0 && (sticky != 0 || (h & 1) != 0) {
        h += 1;
    }
    sign | h
}

/// Installs `ArrayBuffer` (with resizable support) and `SharedArrayBuffer`.
pub(crate) fn install_array_buffer(vm: &mut Vm) -> EcmaResult<()> {
    let ab_proto = vm.heap.alloc_object(vm.object_proto)?;
    let resize_fn = vm.alloc_builtin(ab_resize)?;
    let _ = vm
        .heap
        .set_property(ab_proto, "resize", resize_fn, &mut vm.shapes)?;
    let slice_fn = vm.alloc_builtin(ab_slice)?;
    let _ = vm
        .heap
        .set_property(ab_proto, "slice", slice_fn, &mut vm.shapes)?;
    vm.array_buffer_proto = Some(ab_proto);
    let ctor = vm.alloc_builtin(array_buffer_ctor)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(ab_proto))?;
    }
    vm.globals.insert("ArrayBuffer".into(), ctor);

    let sab_proto = vm.heap.alloc_object(vm.object_proto)?;
    let sab_slice_fn = vm.alloc_builtin(ab_slice)?;
    let _ = vm
        .heap
        .set_property(sab_proto, "slice", sab_slice_fn, &mut vm.shapes)?;
    vm.shared_array_buffer_proto = Some(sab_proto);
    let sab_ctor = vm.alloc_builtin(shared_array_buffer_ctor)?;
    if let Some(nid) = sab_ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(sab_proto))?;
    }
    vm.globals.insert("SharedArrayBuffer".into(), sab_ctor);
    Ok(())
}

/// Installs all 12 `TypedArray` constructors and shared `TypedArray.prototype` methods.
pub(crate) fn install_typed_arrays(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn); 15] = [
        ("fill", typed_array_fill),
        ("subarray", typed_array_subarray),
        ("set", typed_array_set),
        ("slice", typed_array_slice),
        ("copyWithin", typed_array_copy_within),
        ("map", typed_array_map),
        ("filter", typed_array_filter),
        ("reduce", typed_array_reduce),
        ("forEach", typed_array_for_each),
        ("indexOf", typed_array_index_of),
        ("includes", typed_array_includes),
        ("join", typed_array_join),
        ("reverse", typed_array_reverse),
        ("sort", typed_array_sort),
        ("at", typed_array_at),
    ];
    for (name, f) in methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(proto, name, val, &mut vm.shapes)?;
    }

    let ctors: [(&str, TypedArrayKind, crate::vm::BuiltinFn); 12] = [
        ("Int8Array", TypedArrayKind::Int8, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Int8, a)
        }),
        ("Uint8Array", TypedArrayKind::Uint8, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Uint8, a)
        }),
        (
            "Uint8ClampedArray",
            TypedArrayKind::Uint8Clamped,
            |vm, _, a| construct_typed_array(vm, TypedArrayKind::Uint8Clamped, a),
        ),
        ("Int16Array", TypedArrayKind::Int16, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Int16, a)
        }),
        ("Uint16Array", TypedArrayKind::Uint16, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Uint16, a)
        }),
        ("Int32Array", TypedArrayKind::Int32, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Int32, a)
        }),
        ("Uint32Array", TypedArrayKind::Uint32, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Uint32, a)
        }),
        ("Float16Array", TypedArrayKind::Float16, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Float16, a)
        }),
        ("Float32Array", TypedArrayKind::Float32, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Float32, a)
        }),
        ("Float64Array", TypedArrayKind::Float64, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::Float64, a)
        }),
        ("BigInt64Array", TypedArrayKind::BigInt64, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::BigInt64, a)
        }),
        ("BigUint64Array", TypedArrayKind::BigUint64, |vm, _, a| {
            construct_typed_array(vm, TypedArrayKind::BigUint64, a)
        }),
    ];
    for (name, kind, f) in ctors {
        let ctor_proto = vm.heap.alloc_object(Some(proto))?;
        if let Some(slot) = vm.typed_array_protos.get_mut(kind as usize) {
            *slot = Some(ctor_proto);
        }
        let ctor = vm.alloc_builtin(f)?;
        if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => Some(id.0),
            _ => None,
        }) {
            vm.set_native_prop(nid, "prototype", JsValue::from_handle(ctor_proto))?;
            let from_fn = vm.alloc_builtin(typed_array_from_fn(kind))?;
            vm.set_native_prop(nid, "from", from_fn)?;
            let of_fn = vm.alloc_builtin(typed_array_of_fn(kind))?;
            vm.set_native_prop(nid, "of", of_fn)?;
        }
        vm.globals.insert(name.into(), ctor);
    }
    Ok(())
}

/// Installs `DataView` and `Atomics`.
pub(crate) fn install_data_view_and_atomics(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let dv_proto = vm.heap.alloc_object(Some(object_proto))?;
    let dv_methods: [(&str, crate::vm::BuiltinFn); 22] = [
        ("getInt8", |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Int8)),
        ("setInt8", |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Int8)),
        ("getUint8", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Uint8)
        }),
        ("setUint8", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Uint8)
        }),
        ("getInt16", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Int16)
        }),
        ("setInt16", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Int16)
        }),
        ("getUint16", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Uint16)
        }),
        ("setUint16", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Uint16)
        }),
        ("getInt32", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Int32)
        }),
        ("setInt32", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Int32)
        }),
        ("getUint32", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Uint32)
        }),
        ("setUint32", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Uint32)
        }),
        ("getFloat16", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Float16)
        }),
        ("setFloat16", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Float16)
        }),
        ("getFloat32", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Float32)
        }),
        ("setFloat32", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Float32)
        }),
        ("getFloat64", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::Float64)
        }),
        ("setFloat64", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::Float64)
        }),
        ("getBigInt64", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::BigInt64)
        }),
        ("setBigInt64", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::BigInt64)
        }),
        ("getBigUint64", |vm, t, a| {
            dv_get(vm, t, a, TypedArrayKind::BigUint64)
        }),
        ("setBigUint64", |vm, t, a| {
            dv_set(vm, t, a, TypedArrayKind::BigUint64)
        }),
    ];
    for (name, f) in dv_methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(dv_proto, name, val, &mut vm.shapes)?;
    }
    vm.data_view_proto = Some(dv_proto);
    let dv_ctor = vm.alloc_builtin(data_view_ctor)?;
    if let Some(nid) = dv_ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(dv_proto))?;
    }
    vm.globals.insert("DataView".into(), dv_ctor);

    let atomics = vm.heap.alloc_object(Some(object_proto))?;
    let a_methods: [(&str, crate::vm::BuiltinFn); 10] = [
        ("load", atomics_load),
        ("store", atomics_store),
        ("add", |vm, _, a| atomics_rmw(vm, a, 0)),
        ("sub", |vm, _, a| atomics_rmw(vm, a, 1)),
        ("and", |vm, _, a| atomics_rmw(vm, a, 2)),
        ("or", |vm, _, a| atomics_rmw(vm, a, 3)),
        ("xor", |vm, _, a| atomics_rmw(vm, a, 4)),
        ("exchange", |vm, _, a| atomics_rmw(vm, a, 5)),
        ("compareExchange", atomics_compare_exchange),
        ("isLockFree", atomics_is_lock_free),
    ];
    for (name, f) in a_methods {
        let val = vm.alloc_builtin(f)?;
        let _ = vm.heap.set_property(atomics, name, val, &mut vm.shapes)?;
    }
    vm.globals
        .insert("Atomics".into(), JsValue::from_handle(atomics));
    Ok(())
}

fn parse_byte_length(vm: &Vm, val: Option<JsValue>) -> EcmaResult<usize> {
    let Some(v) = val else {
        return Ok(0);
    };
    let n = vm.to_number(v);
    if !n.is_finite() || n < 0.0 || n >= (usize::MAX as f64) {
        return Err(EcmaError::RangeError("Invalid typed array length".into()));
    }
    Ok(n as usize)
}

fn array_buffer_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let byte_len = parse_byte_length(vm, args.first().copied())?;
    let max_byte_length = if let Some(opt) = args.get(1).copied()
        && let Some(oh) = opt.as_handle()
        && oh.kind() == HeapKind::Object
        && let Some(max_v) = vm.heap.get_own_property(oh, "maxByteLength", &vm.shapes)
        && !max_v.is_undefined()
    {
        let max_len = parse_byte_length(vm, Some(max_v))?;
        if max_len < byte_len {
            return Err(EcmaError::RangeError(
                "maxByteLength must be >= byteLength".into(),
            ));
        }
        Some(max_len)
    } else {
        None
    };
    vm.heap.check_budget(byte_len.saturating_add(32))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::OutOfMemory)?;
    data.resize(byte_len, 0);
    let h = vm
        .heap
        .alloc(HeapObject::ArrayBuffer(Box::new(JsArrayBuffer {
            data,
            max_byte_length,
            dirty: false,
            on_before_read: None,
        })))?;
    Ok(JsValue::from_handle(h))
}

fn ab_resize(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    let new_len = parse_byte_length(vm, args.first().copied())?;
    let (old_len, max_opt) = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => (b.data.len(), b.max_byte_length),
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let Some(max_len) = max_opt else {
        return Err(EcmaError::TypeError(
            "Cannot resize a fixed-length ArrayBuffer".into(),
        ));
    };
    if new_len > max_len {
        return Err(EcmaError::RangeError(
            "New length exceeds maxByteLength".into(),
        ));
    }
    if new_len > old_len {
        vm.heap.grow_accounting(new_len - old_len)?;
    } else if new_len < old_len {
        vm.heap.shrink_accounting(old_len - new_len);
    }
    if let Some(HeapObject::ArrayBuffer(b)) = vm.heap.get_mut(h) {
        b.data.resize(new_len, 0);
    }
    Ok(JsValue::undefined())
}

fn ab_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    let byte_len = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => b.data.len(),
        Some(HeapObject::SharedArrayBuffer(b)) => b.len(),
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), byte_len))
        .unwrap_or(0);
    let end = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), byte_len))
        .unwrap_or(byte_len);
    let new_len = end.saturating_sub(start);
    vm.heap.check_budget(new_len.saturating_add(32))?;
    let mut data = Vec::new();
    data.try_reserve_exact(new_len)
        .map_err(|_| EcmaError::OutOfMemory)?;
    if let Some(src) = vm.heap.buffer_bytes_synced(h)
        && let Some(slice) = src.get(start..start + new_len)
    {
        data.extend_from_slice(slice);
    } else {
        data.resize(new_len, 0);
    }
    let out = vm
        .heap
        .alloc(HeapObject::ArrayBuffer(Box::new(JsArrayBuffer {
            data,
            max_byte_length: None,
            dirty: false,
            on_before_read: None,
        })))?;
    Ok(JsValue::from_handle(out))
}

fn shared_array_buffer_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let byte_len = parse_byte_length(vm, args.first().copied())?;
    vm.heap.check_budget(byte_len.saturating_add(32))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::OutOfMemory)?;
    data.resize(byte_len, 0);
    let h = vm.heap.alloc(HeapObject::SharedArrayBuffer(data))?;
    Ok(JsValue::from_handle(h))
}

fn alloc_backed_typed_array(
    vm: &mut Vm,
    kind: TypedArrayKind,
    length: usize,
) -> EcmaResult<Handle> {
    let width = kind.byte_width();
    let byte_len = length
        .checked_mul(width)
        .ok_or_else(|| EcmaError::RangeError("Invalid typed array length".into()))?;
    vm.heap.check_budget(byte_len.saturating_add(64))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::OutOfMemory)?;
    data.resize(byte_len, 0);
    let buf_handle = vm
        .heap
        .alloc(HeapObject::ArrayBuffer(Box::new(JsArrayBuffer {
            data,
            max_byte_length: None,
            dirty: false,
            on_before_read: None,
        })))?;
    vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
        kind,
        buffer: buf_handle,
        byte_offset: 0,
        length,
    }))
}

fn construct_typed_array(
    vm: &mut Vm,
    kind: TypedArrayKind,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let width = kind.byte_width();
    let Some(first) = args.first().copied() else {
        let ta = alloc_backed_typed_array(vm, kind, 0)?;
        return Ok(JsValue::from_handle(ta));
    };

    if let Some(h) = first.as_handle() {
        match h.kind() {
            HeapKind::ArrayBuffer | HeapKind::SharedArrayBuffer => {
                let buf_len = vm.heap.buffer_bytes(h).map_or(0, <[u8]>::len);
                let byte_offset = if let Some(off_v) = args.get(1).copied()
                    && !off_v.is_undefined()
                {
                    parse_byte_length(vm, Some(off_v))?
                } else {
                    0
                };
                if byte_offset > buf_len || !byte_offset.is_multiple_of(width) {
                    return Err(EcmaError::RangeError("Invalid typed array offset".into()));
                }
                let length = if let Some(len_v) = args.get(2).copied()
                    && !len_v.is_undefined()
                {
                    let req = parse_byte_length(vm, Some(len_v))?;
                    if byte_offset + req.saturating_mul(width) > buf_len {
                        return Err(EcmaError::RangeError("Invalid typed array length".into()));
                    }
                    req
                } else {
                    (buf_len - byte_offset) / width
                };
                let ta = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
                    kind,
                    buffer: h,
                    byte_offset,
                    length,
                }))?;
                return Ok(JsValue::from_handle(ta));
            }
            HeapKind::Array => {
                let values = match vm.heap.get(h) {
                    Some(HeapObject::Array(a)) => a.clone(),
                    _ => Vec::new(),
                };
                let ta_handle = alloc_backed_typed_array(vm, kind, values.len())?;
                for (i, val) in values.into_iter().enumerate() {
                    write_element_value(vm, ta_handle, i, val)?;
                }
                return Ok(JsValue::from_handle(ta_handle));
            }
            HeapKind::TypedArray => {
                let src_len = match vm.heap.get(h) {
                    Some(HeapObject::TypedArray(ta)) => ta.length,
                    _ => 0,
                };
                let ta_handle = alloc_backed_typed_array(vm, kind, src_len)?;
                for i in 0..src_len {
                    if let Some(v) = typed_array_get(&vm.heap, h, i) {
                        write_element_value(vm, ta_handle, i, v)?;
                    }
                }
                return Ok(JsValue::from_handle(ta_handle));
            }
            _ => {}
        }
    }

    let length = parse_byte_length(vm, Some(first))?;
    let ta_handle = alloc_backed_typed_array(vm, kind, length)?;
    Ok(JsValue::from_handle(ta_handle))
}

fn typed_array_from_fn(kind: TypedArrayKind) -> crate::vm::BuiltinFn {
    match kind {
        TypedArrayKind::Int8 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Int8, a),
        TypedArrayKind::Uint8 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Uint8, a),
        TypedArrayKind::Uint8Clamped => {
            |vm, _, a| typed_array_from(vm, TypedArrayKind::Uint8Clamped, a)
        }
        TypedArrayKind::Int16 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Int16, a),
        TypedArrayKind::Uint16 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Uint16, a),
        TypedArrayKind::Int32 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Int32, a),
        TypedArrayKind::Uint32 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Uint32, a),
        TypedArrayKind::Float16 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Float16, a),
        TypedArrayKind::Float32 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Float32, a),
        TypedArrayKind::Float64 => |vm, _, a| typed_array_from(vm, TypedArrayKind::Float64, a),
        TypedArrayKind::BigInt64 => |vm, _, a| typed_array_from(vm, TypedArrayKind::BigInt64, a),
        TypedArrayKind::BigUint64 => |vm, _, a| typed_array_from(vm, TypedArrayKind::BigUint64, a),
    }
}

fn typed_array_of_fn(kind: TypedArrayKind) -> crate::vm::BuiltinFn {
    match kind {
        TypedArrayKind::Int8 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Int8, a),
        TypedArrayKind::Uint8 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Uint8, a),
        TypedArrayKind::Uint8Clamped => {
            |vm, _, a| typed_array_of(vm, TypedArrayKind::Uint8Clamped, a)
        }
        TypedArrayKind::Int16 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Int16, a),
        TypedArrayKind::Uint16 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Uint16, a),
        TypedArrayKind::Int32 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Int32, a),
        TypedArrayKind::Uint32 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Uint32, a),
        TypedArrayKind::Float16 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Float16, a),
        TypedArrayKind::Float32 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Float32, a),
        TypedArrayKind::Float64 => |vm, _, a| typed_array_of(vm, TypedArrayKind::Float64, a),
        TypedArrayKind::BigInt64 => |vm, _, a| typed_array_of(vm, TypedArrayKind::BigInt64, a),
        TypedArrayKind::BigUint64 => |vm, _, a| typed_array_of(vm, TypedArrayKind::BigUint64, a),
    }
}

fn to_length(num: f64) -> usize {
    if num.is_nan() || num <= 0.0 {
        return 0;
    }
    if num.is_infinite() || num >= (usize::MAX as f64) {
        return usize::MAX;
    }
    num.trunc() as usize
}

fn drain_iterator_handle(vm: &mut Vm, iter_h: Handle) -> EcmaResult<Vec<JsValue>> {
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

fn try_collect_iterable(vm: &mut Vm, val: JsValue) -> EcmaResult<Option<Vec<JsValue>>> {
    let Some(h) = val.as_handle() else {
        return Ok(None);
    };
    match h.kind() {
        HeapKind::Array
        | HeapKind::TypedArray
        | HeapKind::String
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::Iterator
        | HeapKind::Generator => Ok(Some(collect_iterable(vm, val)?)),
        HeapKind::Object | HeapKind::Proxy => {
            if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
                let Some(ih) = iter.as_handle() else {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                };
                let iter_h = if ih.kind() == HeapKind::Iterator {
                    ih
                } else {
                    vm.heap.alloc(HeapObject::Iterator(JsIterator {
                        source: IteratorSource::Wrapped(iter),
                    }))?
                };
                return Ok(Some(drain_iterator_handle(vm, iter_h)?));
            }
            if h.kind() == HeapKind::Object
                && vm.heap.get_own_property(h, "next", &vm.shapes).is_some()
            {
                return Ok(Some(collect_iterable(vm, val)?));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn typed_array_from(vm: &mut Vm, kind: TypedArrayKind, args: &[JsValue]) -> EcmaResult<JsValue> {
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    if let Some(mf) = map_fn
        && !Vm::is_callable_value(mf)
    {
        return Err(EcmaError::TypeError(
            "TypedArray.from mapfn is not a function".into(),
        ));
    }
    if src.is_nullish() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    let this_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);

    let items = if let Some(iter_items) = try_collect_iterable(vm, src)? {
        iter_items
    } else {
        let len_val = vm.get_prop_ic(src, "length", u32::MAX, 0)?;
        let len = to_length(vm.to_number(len_val));
        let ta_handle = alloc_backed_typed_array(vm, kind, len)?;
        let root_mark = vm.save_roots();
        vm.push_root(JsValue::from_handle(ta_handle));
        for i in 0..len {
            let elem = match vm.get_prop_ic(src, &i.to_string(), u32::MAX, 0) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(root_mark);
                    return Err(e);
                }
            };
            let mapped = if let Some(mf) = map_fn {
                match vm.call_value(mf, this_arg, &[elem, JsValue::from_int(i as i32)]) {
                    Ok(v) => v,
                    Err(e) => {
                        vm.restore_roots(root_mark);
                        return Err(e);
                    }
                }
            } else {
                elem
            };
            if let Err(e) = write_element_value(vm, ta_handle, i, mapped) {
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
        vm.restore_roots(root_mark);
        return Ok(JsValue::from_handle(ta_handle));
    };

    let ta_handle = alloc_backed_typed_array(vm, kind, items.len())?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(ta_handle));
    if map_fn.is_some() {
        for &item in &items {
            vm.push_root(item);
        }
    }
    for (i, val) in items.into_iter().enumerate() {
        let mapped = if let Some(mf) = map_fn {
            match vm.call_value(mf, this_arg, &[val, JsValue::from_int(i as i32)]) {
                Ok(v) => v,
                Err(e) => {
                    vm.restore_roots(root_mark);
                    return Err(e);
                }
            }
        } else {
            val
        };
        if let Err(e) = write_element_value(vm, ta_handle, i, mapped) {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::from_handle(ta_handle))
}

fn typed_array_of(vm: &mut Vm, kind: TypedArrayKind, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_handle = alloc_backed_typed_array(vm, kind, args.len())?;
    let root_mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(ta_handle));
    for (i, &val) in args.iter().enumerate() {
        if let Err(e) = write_element_value(vm, ta_handle, i, val) {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    }
    vm.restore_roots(root_mark);
    Ok(JsValue::from_handle(ta_handle))
}

fn require_ta(vm: &Vm, this: JsValue) -> EcmaResult<(Handle, JsTypedArray)> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected TypedArray receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::TypedArray(ta)) => Ok((h, *ta)),
        _ => Err(EcmaError::TypeError("Expected TypedArray receiver".into())),
    }
}

fn resolve_rel_idx(n: f64, len: usize) -> usize {
    if n.is_nan() || n == 0.0 {
        return 0;
    }
    if n.is_infinite() {
        return if n.is_sign_positive() { len } else { 0 };
    }
    let ilen = len as isize;
    let i = n.trunc() as isize;
    let resolved = if i < 0 { ilen + i } else { i };
    resolved.clamp(0, ilen) as usize
}

fn typed_array_fill(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let start = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(0);
    let end = args
        .get(2)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(ta.length);
    for i in start..end {
        write_element_value(vm, h, i, val)?;
    }
    Ok(this)
}

fn typed_array_subarray(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_, ta) = require_ta(vm, this)?;
    let begin = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(0);
    let end = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(ta.length);
    let new_len = end.saturating_sub(begin);
    let new_off = ta
        .byte_offset
        .saturating_add(begin.saturating_mul(ta.kind.byte_width()));
    let h = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
        kind: ta.kind,
        buffer: ta.buffer,
        byte_offset: new_off,
        length: new_len,
    }))?;
    Ok(JsValue::from_handle(h))
}

fn typed_array_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let offset = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| parse_byte_length(vm, Some(*v)))
        .transpose()?
        .unwrap_or(0);
    let items: Vec<JsValue> = match src.as_handle().and_then(|sh| vm.heap.get(sh)) {
        Some(HeapObject::Array(a)) => a.clone(),
        Some(HeapObject::TypedArray(src_ta)) => {
            let src_len = src_ta.length;
            let sh = src.as_handle();
            let mut v = Vec::with_capacity(src_len);
            if let Some(sh) = sh {
                for i in 0..src_len {
                    if let Some(e) = typed_array_get_mut(&mut vm.heap, sh, i) {
                        v.push(e);
                    }
                }
            }
            v
        }
        _ => return Err(EcmaError::TypeError("Expected array or TypedArray".into())),
    };
    if offset.saturating_add(items.len()) > ta.length {
        return Err(EcmaError::RangeError("Offset is out of bounds".into()));
    }
    for (i, val) in items.into_iter().enumerate() {
        write_element_value(vm, h, offset + i, val)?;
    }
    Ok(JsValue::undefined())
}

fn typed_array_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(0);
    let end = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(ta.length);
    let new_len = end.saturating_sub(start);
    let out = alloc_backed_typed_array(vm, ta.kind, new_len)?;
    for i in 0..new_len {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, start + i) {
            write_element_value(vm, out, i, v)?;
        }
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_copy_within(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let target = resolve_rel_idx(
        vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined)),
        ta.length,
    );
    let start = resolve_rel_idx(
        vm.to_number(args.get(1).copied().unwrap_or_else(JsValue::undefined)),
        ta.length,
    );
    let end = args
        .get(2)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(ta.length);
    let count = end
        .saturating_sub(start)
        .min(ta.length.saturating_sub(target));
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, start + i) {
            vals.push(v);
        }
    }
    for (i, v) in vals.into_iter().enumerate() {
        write_element_value(vm, h, target + i, v)?;
    }
    Ok(this)
}

fn typed_array_map(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.map requires a callback".into()))?;
    let out = alloc_backed_typed_array(vm, ta.kind, ta.length)?;
    for i in 0..ta.length {
        let elem = typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined);
        let mapped = vm.call_value(
            cb,
            JsValue::undefined(),
            &[elem, JsValue::from_int(i as i32), this],
        )?;
        write_element_value(vm, out, i, mapped)?;
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_filter(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.filter requires a callback".into()))?;
    let mut kept = Vec::new();
    for i in 0..ta.length {
        let elem = typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined);
        let ok = vm.call_value(
            cb,
            JsValue::undefined(),
            &[elem, JsValue::from_int(i as i32), this],
        )?;
        if vm.is_truthy(ok) {
            kept.push(elem);
        }
    }
    let out = alloc_backed_typed_array(vm, ta.kind, kept.len())?;
    for (i, v) in kept.into_iter().enumerate() {
        write_element_value(vm, out, i, v)?;
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_reduce(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.reduce requires a callback".into()))?;
    let (mut acc, start) = if let Some(init) = args.get(1).copied() {
        (init, 0)
    } else if ta.length > 0 {
        (
            typed_array_get_mut(&mut vm.heap, h, 0).unwrap_or_else(JsValue::undefined),
            1,
        )
    } else {
        return Err(EcmaError::TypeError(
            "Reduce of empty typed array with no initial value".into(),
        ));
    };
    for i in start..ta.length {
        let elem = typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined);
        acc = vm.call_value(
            cb,
            JsValue::undefined(),
            &[acc, elem, JsValue::from_int(i as i32), this],
        )?;
    }
    Ok(acc)
}

fn typed_array_for_each(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.forEach requires a callback".into()))?;
    for i in 0..ta.length {
        let elem = typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined);
        let _ = vm.call_value(
            cb,
            JsValue::undefined(),
            &[elem, JsValue::from_int(i as i32), this],
        )?;
    }
    Ok(JsValue::undefined())
}

fn typed_array_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let from = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(0);
    for i in from..ta.length {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i)
            && vm.strict_eq(v, needle)
        {
            return Ok(JsValue::from_int(i as i32));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn typed_array_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let from = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| resolve_rel_idx(vm.to_number(*v), ta.length))
        .unwrap_or(0);
    for i in from..ta.length {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i)
            && vm.same_value_zero(v, needle)
        {
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn typed_array_join(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let sep = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|v| vm.format_value(*v))
        .unwrap_or_else(|| ",".into());
    let mut parts = Vec::with_capacity(ta.length);
    for i in 0..ta.length {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i) {
            parts.push(vm.format_value(v));
        }
    }
    vm.heap.alloc_string(parts.join(&sep))
}

fn typed_array_reverse(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let mut vals = Vec::with_capacity(ta.length);
    for i in 0..ta.length {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i) {
            vals.push(v);
        }
    }
    vals.reverse();
    for (i, v) in vals.into_iter().enumerate() {
        write_element_value(vm, h, i, v)?;
    }
    Ok(this)
}

fn typed_array_sort(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let mut vals = Vec::with_capacity(ta.length);
    for i in 0..ta.length {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i) {
            vals.push(v);
        }
    }
    if let Some(cmp) = args.first().copied().filter(|v| !v.is_undefined()) {
        for i in 1..vals.len() {
            let mut j = i;
            while j > 0 {
                let res = vm.call_value(cmp, JsValue::undefined(), &[vals[j - 1], vals[j]])?;
                if vm.to_number(res) > 0.0 {
                    vals.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
    } else if ta.kind.is_bigint() {
        vals.sort_by_key(|v| vm.heap.as_bigint(*v).unwrap_or(0));
    } else {
        vals.sort_by(|a, b| {
            let x = vm.to_number(*a);
            let y = vm.to_number(*b);
            match (x.is_nan(), y.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => x.total_cmp(&y),
            }
        });
    }
    for (i, v) in vals.into_iter().enumerate() {
        write_element_value(vm, h, i, v)?;
    }
    Ok(this)
}

fn typed_array_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let raw = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    let ilen = ta.length as isize;
    let i = raw.trunc() as isize;
    let idx = if i < 0 { ilen + i } else { i };
    if idx < 0 || idx >= ilen {
        return Ok(JsValue::undefined());
    }
    Ok(typed_array_get_mut(&mut vm.heap, h, idx as usize).unwrap_or_else(JsValue::undefined))
}

fn read_bytes_typed(
    heap: &mut Heap,
    bytes: &[u8],
    kind: TypedArrayKind,
    le: bool,
) -> Option<JsValue> {
    match kind {
        TypedArrayKind::Int8 => Some(JsValue::from_int(i32::from(*bytes.first()? as i8))),
        TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
            Some(JsValue::from_int(i32::from(*bytes.first()?)))
        }
        TypedArrayKind::Int16 => {
            let a = [bytes[0], bytes[1]];
            let v = if le {
                i16::from_le_bytes(a)
            } else {
                i16::from_be_bytes(a)
            };
            Some(JsValue::from_int(i32::from(v)))
        }
        TypedArrayKind::Uint16 => {
            let a = [bytes[0], bytes[1]];
            let v = if le {
                u16::from_le_bytes(a)
            } else {
                u16::from_be_bytes(a)
            };
            Some(JsValue::from_int(i32::from(v)))
        }
        TypedArrayKind::Int32 => {
            let a = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let v = if le {
                i32::from_le_bytes(a)
            } else {
                i32::from_be_bytes(a)
            };
            Some(JsValue::from_int(v))
        }
        TypedArrayKind::Uint32 => {
            let a = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let v = if le {
                u32::from_le_bytes(a)
            } else {
                u32::from_be_bytes(a)
            };
            Some(Vm::number_to_value(f64::from(v)))
        }
        TypedArrayKind::Float16 => {
            let a = [bytes[0], bytes[1]];
            let bits = if le {
                u16::from_le_bytes(a)
            } else {
                u16::from_be_bytes(a)
            };
            Some(JsValue::from_f64(f16_to_f64(bits)))
        }
        TypedArrayKind::Float32 => {
            let a = [bytes[0], bytes[1], bytes[2], bytes[3]];
            let f = if le {
                f32::from_le_bytes(a)
            } else {
                f32::from_be_bytes(a)
            };
            Some(JsValue::from_f64(f64::from(f)))
        }
        TypedArrayKind::Float64 => {
            let a = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let f = if le {
                f64::from_le_bytes(a)
            } else {
                f64::from_be_bytes(a)
            };
            Some(JsValue::from_f64(f))
        }
        TypedArrayKind::BigInt64 => {
            let a = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let v = if le {
                i64::from_le_bytes(a)
            } else {
                i64::from_be_bytes(a)
            };
            heap.alloc_bigint(i128::from(v)).ok()
        }
        TypedArrayKind::BigUint64 => {
            let a = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            let v = if le {
                u64::from_le_bytes(a)
            } else {
                u64::from_be_bytes(a)
            };
            heap.alloc_bigint(i128::from(v)).ok()
        }
    }
}

fn read_bytes_typed_ro(bytes: &[u8], kind: TypedArrayKind, le: bool) -> Option<JsValue> {
    match kind {
        TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => None,
        _ => match kind {
            TypedArrayKind::Int8 => Some(JsValue::from_int(i32::from(*bytes.first()? as i8))),
            TypedArrayKind::Uint8 | TypedArrayKind::Uint8Clamped => {
                Some(JsValue::from_int(i32::from(*bytes.first()?)))
            }
            TypedArrayKind::Int16 => {
                let a = [bytes[0], bytes[1]];
                let v = if le {
                    i16::from_le_bytes(a)
                } else {
                    i16::from_be_bytes(a)
                };
                Some(JsValue::from_int(i32::from(v)))
            }
            TypedArrayKind::Uint16 => {
                let a = [bytes[0], bytes[1]];
                let v = if le {
                    u16::from_le_bytes(a)
                } else {
                    u16::from_be_bytes(a)
                };
                Some(JsValue::from_int(i32::from(v)))
            }
            TypedArrayKind::Int32 => {
                let a = [bytes[0], bytes[1], bytes[2], bytes[3]];
                let v = if le {
                    i32::from_le_bytes(a)
                } else {
                    i32::from_be_bytes(a)
                };
                Some(JsValue::from_int(v))
            }
            TypedArrayKind::Uint32 => {
                let a = [bytes[0], bytes[1], bytes[2], bytes[3]];
                let v = if le {
                    u32::from_le_bytes(a)
                } else {
                    u32::from_be_bytes(a)
                };
                Some(Vm::number_to_value(f64::from(v)))
            }
            TypedArrayKind::Float16 => {
                let a = [bytes[0], bytes[1]];
                let bits = if le {
                    u16::from_le_bytes(a)
                } else {
                    u16::from_be_bytes(a)
                };
                Some(JsValue::from_f64(f16_to_f64(bits)))
            }
            TypedArrayKind::Float32 => {
                let a = [bytes[0], bytes[1], bytes[2], bytes[3]];
                let f = if le {
                    f32::from_le_bytes(a)
                } else {
                    f32::from_be_bytes(a)
                };
                Some(JsValue::from_f64(f64::from(f)))
            }
            TypedArrayKind::Float64 => {
                let a = [
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ];
                let f = if le {
                    f64::from_le_bytes(a)
                } else {
                    f64::from_be_bytes(a)
                };
                Some(JsValue::from_f64(f))
            }
            TypedArrayKind::BigInt64 | TypedArrayKind::BigUint64 => None,
        },
    }
}

fn write_bytes_typed(slice: &mut [u8], kind: TypedArrayKind, num: f64, bi: i128, le: bool) {
    match kind {
        TypedArrayKind::Int8 => {
            if let Some(s) = slice.first_mut() {
                *s = to_int32(num) as i8 as u8;
            }
        }
        TypedArrayKind::Uint8 => {
            if let Some(s) = slice.first_mut() {
                *s = to_uint8(num);
            }
        }
        TypedArrayKind::Uint8Clamped => {
            if let Some(s) = slice.first_mut() {
                *s = to_uint8_clamped(num);
            }
        }
        TypedArrayKind::Int16 => {
            let v = to_int32(num) as i16;
            slice.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        TypedArrayKind::Uint16 => {
            let v = to_uint32(num) as u16;
            slice.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        TypedArrayKind::Int32 => {
            let v = to_int32(num);
            slice.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        TypedArrayKind::Uint32 => {
            let v = to_uint32(num);
            slice.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        TypedArrayKind::Float16 => {
            let bits = f64_to_f16(num);
            slice.copy_from_slice(&if le {
                bits.to_le_bytes()
            } else {
                bits.to_be_bytes()
            });
        }
        TypedArrayKind::Float32 => {
            let f = num as f32;
            slice.copy_from_slice(&if le { f.to_le_bytes() } else { f.to_be_bytes() });
        }
        TypedArrayKind::Float64 => {
            slice.copy_from_slice(&if le {
                num.to_le_bytes()
            } else {
                num.to_be_bytes()
            });
        }
        TypedArrayKind::BigInt64 => {
            let v = bi as i64;
            slice.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
        TypedArrayKind::BigUint64 => {
            let v = bi as u64;
            slice.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
        }
    }
}

/// Reads element `idx` from a [`HeapObject::TypedArray`], returning `None` if out of bounds.
pub(crate) fn typed_array_get(heap: &Heap, handle: Handle, idx: usize) -> Option<JsValue> {
    let ta = match heap.get(handle)? {
        HeapObject::TypedArray(ta) => *ta,
        _ => return None,
    };
    if idx >= ta.length {
        return None;
    }
    let width = ta.kind.byte_width();
    let start = ta.byte_offset.checked_add(idx.checked_mul(width)?)?;
    let bytes = heap.buffer_bytes(ta.buffer)?;
    let slice = bytes.get(start..start.checked_add(width)?)?;
    read_bytes_typed_ro(slice, ta.kind, true)
}

/// Reads element `idx` from a [`HeapObject::TypedArray`], allocating a `BigInt` if needed.
pub(crate) fn typed_array_get_mut(heap: &mut Heap, handle: Handle, idx: usize) -> Option<JsValue> {
    let ta = match heap.get(handle)? {
        HeapObject::TypedArray(ta) => *ta,
        _ => return None,
    };
    if idx >= ta.length {
        return None;
    }
    let width = ta.kind.byte_width();
    let start = ta.byte_offset.checked_add(idx.checked_mul(width)?)?;
    let mut tmp = [0u8; 8];
    {
        let bytes = heap.buffer_bytes_synced(ta.buffer)?;
        let slice = bytes.get(start..start.checked_add(width)?)?;
        tmp[..width].copy_from_slice(slice);
    }
    read_bytes_typed(heap, &tmp[..width], ta.kind, true)
}

/// Writes numeric value `num` at element `idx` of a [`HeapObject::TypedArray`].
pub(crate) fn typed_array_set_num(heap: &mut Heap, handle: Handle, idx: usize, num: f64) {
    let ta = match heap.get(handle) {
        Some(HeapObject::TypedArray(ta)) => *ta,
        _ => return,
    };
    if idx >= ta.length {
        return;
    }
    let width = ta.kind.byte_width();
    let Some(start) = idx
        .checked_mul(width)
        .and_then(|off| ta.byte_offset.checked_add(off))
    else {
        return;
    };
    if let Some(bytes) = heap.buffer_bytes_mut(ta.buffer)
        && let Some(end) = start.checked_add(width)
        && let Some(slice) = bytes.get_mut(start..end)
    {
        write_bytes_typed(slice, ta.kind, num, num as i128, true);
    }
}

/// Writes a [`JsValue`] (handling `BigInt` for `BigInt64Array`/`BigUint64Array`) into a TypedArray.
pub(crate) fn write_element_value(
    vm: &mut Vm,
    handle: Handle,
    idx: usize,
    val: JsValue,
) -> EcmaResult<()> {
    let ta = match vm.heap.get(handle) {
        Some(HeapObject::TypedArray(ta)) => *ta,
        _ => return Ok(()),
    };
    if idx >= ta.length {
        return Ok(());
    }
    let width = ta.kind.byte_width();
    let Some(start) = idx
        .checked_mul(width)
        .and_then(|off| ta.byte_offset.checked_add(off))
    else {
        return Ok(());
    };
    let (num, bi) = if ta.kind.is_bigint() {
        (0.0, to_bigint_value(vm, val)?)
    } else {
        (vm.to_number(val), 0)
    };
    if let Some(bytes) = vm.heap.buffer_bytes_mut(ta.buffer)
        && let Some(end) = start.checked_add(width)
        && let Some(slice) = bytes.get_mut(start..end)
    {
        write_bytes_typed(slice, ta.kind, num, bi, true);
    }
    Ok(())
}

fn data_view_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let buf_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let Some(buf_h) = buf_val.as_handle().filter(|h| {
        matches!(
            h.kind(),
            HeapKind::ArrayBuffer | HeapKind::SharedArrayBuffer
        )
    }) else {
        return Err(EcmaError::TypeError(
            "First argument to DataView constructor must be an ArrayBuffer".into(),
        ));
    };
    let buf_len = vm.heap.buffer_bytes(buf_h).map_or(0, <[u8]>::len);
    let byte_offset = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| parse_byte_length(vm, Some(*v)))
        .transpose()?
        .unwrap_or(0);
    if byte_offset > buf_len {
        return Err(EcmaError::RangeError(
            "Start offset is outside bounds".into(),
        ));
    }
    let byte_length = if let Some(len_v) = args.get(2).copied()
        && !len_v.is_undefined()
    {
        let req = parse_byte_length(vm, Some(len_v))?;
        if byte_offset.saturating_add(req) > buf_len {
            return Err(EcmaError::RangeError("Invalid DataView length".into()));
        }
        req
    } else {
        buf_len - byte_offset
    };
    let h = vm.heap.alloc(HeapObject::DataView(JsDataView {
        buffer: buf_h,
        byte_offset,
        byte_length,
    }))?;
    Ok(JsValue::from_handle(h))
}

fn dv_get(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    kind: TypedArrayKind,
) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected DataView receiver".into()));
    };
    let dv = match vm.heap.get(h) {
        Some(HeapObject::DataView(dv)) => *dv,
        _ => return Err(EcmaError::TypeError("Expected DataView receiver".into())),
    };
    let offset = parse_byte_length(vm, args.first().copied())?;
    let le = args.get(1).is_some_and(|v| vm.is_truthy(*v));
    let width = kind.byte_width();
    let mut tmp = [0u8; 8];
    {
        let bytes = vm
            .heap
            .buffer_bytes_synced(dv.buffer)
            .ok_or_else(|| EcmaError::TypeError("Detached DataView buffer".into()))?;
        let buf_len = bytes.len();
        if dv
            .byte_offset
            .checked_add(dv.byte_length)
            .is_none_or(|e| e > buf_len)
        {
            return Err(EcmaError::TypeError(
                "DataView buffer is out of bounds".into(),
            ));
        }
        if offset.checked_add(width).is_none_or(|e| e > dv.byte_length) {
            return Err(EcmaError::RangeError(
                "Offset is outside DataView bounds".into(),
            ));
        }
        let start = dv.byte_offset + offset;
        let slice = bytes
            .get(start..start + width)
            .ok_or_else(|| EcmaError::RangeError("Offset is outside DataView bounds".into()))?;
        tmp[..width].copy_from_slice(slice);
    }
    read_bytes_typed(&mut vm.heap, &tmp[..width], kind, le)
        .ok_or_else(|| EcmaError::RangeError("Offset is outside DataView bounds".into()))
}

fn dv_set(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    kind: TypedArrayKind,
) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected DataView receiver".into()));
    };
    let dv = match vm.heap.get(h) {
        Some(HeapObject::DataView(dv)) => *dv,
        _ => return Err(EcmaError::TypeError("Expected DataView receiver".into())),
    };
    let offset = parse_byte_length(vm, args.first().copied())?;
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let le = args.get(2).is_some_and(|v| vm.is_truthy(*v));
    let width = kind.byte_width();
    let buf_len = vm
        .heap
        .buffer_bytes(dv.buffer)
        .ok_or_else(|| EcmaError::TypeError("Detached DataView buffer".into()))?
        .len();
    if dv
        .byte_offset
        .checked_add(dv.byte_length)
        .is_none_or(|e| e > buf_len)
    {
        return Err(EcmaError::TypeError(
            "DataView buffer is out of bounds".into(),
        ));
    }
    if offset.checked_add(width).is_none_or(|e| e > dv.byte_length) {
        return Err(EcmaError::RangeError(
            "Offset is outside DataView bounds".into(),
        ));
    }
    let (num, bi) = if kind.is_bigint() {
        (0.0, to_bigint_value(vm, val)?)
    } else {
        (vm.to_number(val), 0)
    };
    let start = dv.byte_offset + offset;
    if let Some(bytes) = vm.heap.buffer_bytes_mut(dv.buffer)
        && let Some(slice) = bytes.get_mut(start..start + width)
    {
        write_bytes_typed(slice, kind, num, bi, le);
    }
    Ok(JsValue::undefined())
}

fn require_atomics_ta(vm: &Vm, val: JsValue) -> EcmaResult<(Handle, JsTypedArray)> {
    let (h, ta) = require_ta(vm, val)?;
    if matches!(
        ta.kind,
        TypedArrayKind::Float16
            | TypedArrayKind::Float32
            | TypedArrayKind::Float64
            | TypedArrayKind::Uint8Clamped
    ) {
        return Err(EcmaError::TypeError(
            "Atomics requires an integer TypedArray".into(),
        ));
    }
    Ok((h, ta))
}

fn atomics_load(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta) = require_atomics_ta(vm, ta_val)?;
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= ta.length {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    typed_array_get_mut(&mut vm.heap, h, idx)
        .ok_or_else(|| EcmaError::RangeError("Atomics index out of bounds".into()))
}

fn atomics_store(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta) = require_atomics_ta(vm, ta_val)?;
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= ta.length {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    let val = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    write_element_value(vm, h, idx, val)?;
    Ok(val)
}

fn atomics_rmw(vm: &mut Vm, args: &[JsValue], op: u8) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta) = require_atomics_ta(vm, ta_val)?;
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= ta.length {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    let old = typed_array_get_mut(&mut vm.heap, h, idx)
        .ok_or_else(|| EcmaError::RangeError("Atomics index out of bounds".into()))?;
    let rhs_v = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if ta.kind.is_bigint() {
        let a = to_bigint_value(vm, old)?;
        let b = to_bigint_value(vm, rhs_v)?;
        let next = match op {
            0 => a.wrapping_add(b),
            1 => a.wrapping_sub(b),
            2 => a & b,
            3 => a | b,
            4 => a ^ b,
            _ => b,
        };
        let next_v = vm.heap.alloc_bigint(next)?;
        write_element_value(vm, h, idx, next_v)?;
        Ok(old)
    } else {
        let a = to_int32(vm.to_number(old));
        let b = to_int32(vm.to_number(rhs_v));
        let next = match op {
            0 => a.wrapping_add(b),
            1 => a.wrapping_sub(b),
            2 => a & b,
            3 => a | b,
            4 => a ^ b,
            _ => b,
        };
        typed_array_set_num(&mut vm.heap, h, idx, f64::from(next));
        Ok(old)
    }
}

fn atomics_compare_exchange(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta) = require_atomics_ta(vm, ta_val)?;
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= ta.length {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    let old = typed_array_get_mut(&mut vm.heap, h, idx)
        .ok_or_else(|| EcmaError::RangeError("Atomics index out of bounds".into()))?;
    let expected = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let replacement = args.get(3).copied().unwrap_or_else(JsValue::undefined);
    let matches = if ta.kind.is_bigint() {
        to_bigint_value(vm, old)? == to_bigint_value(vm, expected)?
    } else {
        to_int32(vm.to_number(old)) == to_int32(vm.to_number(expected))
    };
    if matches {
        write_element_value(vm, h, idx, replacement)?;
    }
    Ok(old)
}

fn atomics_is_lock_free(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = to_int32(vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined)));
    Ok(JsValue::from_bool(matches!(n, 1 | 2 | 4 | 8)))
}

fn to_uint8(num: f64) -> u8 {
    if !num.is_finite() || num == 0.0 {
        return 0;
    }
    num.trunc().rem_euclid(256.0) as u8
}

fn to_uint8_clamped(num: f64) -> u8 {
    if num.is_nan() || num <= 0.0 {
        return 0;
    }
    if num >= 255.0 {
        return 255;
    }
    num.round_ties_even() as u8
}

fn to_int32(num: f64) -> i32 {
    if !num.is_finite() || num == 0.0 {
        return 0;
    }
    (num.trunc().rem_euclid(4_294_967_296.0) as u32) as i32
}

fn to_uint32(num: f64) -> u32 {
    if !num.is_finite() || num == 0.0 {
        return 0;
    }
    num.trunc().rem_euclid(4_294_967_296.0) as u32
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
    fn typed_array_from_array() {
        assert_eq!(eval_str("Uint32Array.from([1, 2, 3]).join(',')"), "1,2,3");
    }

    #[test]
    fn typed_array_from_array_like_with_map() {
        assert_eq!(
            eval_str("Uint32Array.from({ length: 4 }, (_, i) => i * 2).join(',')"),
            "0,2,4,6"
        );
    }

    #[test]
    fn typed_array_from_set() {
        assert_eq!(
            eval_str("Float64Array.from(new Set([1.5, 2.5])).join(',')"),
            "1.5,2.5"
        );
    }

    #[test]
    fn typed_array_of() {
        assert_eq!(
            eval_str("Int32Array.of(10, -20, 30).join(',')"),
            "10,-20,30"
        );
    }

    #[test]
    fn typed_array_from_clamped() {
        assert_eq!(
            eval_str("Uint8ClampedArray.from([-5, 300]).join(',')"),
            "0,255"
        );
    }

    #[test]
    fn typed_array_from_rejects_non_callable_mapfn() {
        let mut realm = Realm::new().expect("realm");
        assert!(realm.eval("Uint32Array.from([1, 2], 123)").is_err());
    }

    #[test]
    fn typed_array_from_rejects_null_and_undefined() {
        let mut realm = Realm::new().expect("realm");
        assert!(realm.eval("Uint32Array.from(null)").is_err());
        assert!(realm.eval("Uint32Array.from(undefined)").is_err());
    }

    #[test]
    fn typed_array_from_custom_iterable_called_once() {
        let script = r#"
            let calls = 0;
            const src = {
                [Symbol.iterator]() {
                    calls++;
                    let i = 0;
                    return {
                        next() {
                            return i < 3 ? { value: i++ * 10, done: false } : { done: true };
                        }
                    };
                }
            };
            const arr = Int32Array.from(src);
            arr.join(',') + '|' + calls;
        "#;
        assert_eq!(eval_str(script), "0,10,20|1");
    }

    #[test]
    fn array_buffer_lazy_sync_and_dirty_flag() {
        use std::cell::Cell;
        use std::rc::Rc;

        let mut realm = Realm::new().expect("realm");
        let buf_val = realm
            .eval("var buf = new ArrayBuffer(4); var u8 = new Uint8Array(buf); buf;")
            .expect("setup");
        let buf_handle = buf_val.as_handle().expect("ArrayBuffer handle");

        assert!(!realm.vm().heap.is_buffer_dirty(buf_handle));

        let hook_calls = Rc::new(Cell::new(0usize));
        let hook_calls_clone = Rc::clone(&hook_calls);
        realm.vm_mut().heap.set_buffer_read_hook(
            buf_handle,
            Some(Rc::new(move |data: &mut Vec<u8>| {
                hook_calls_clone.set(hook_calls_clone.get() + 1);
                if let Some(first) = data.get_mut(0) {
                    *first = 77;
                }
            })),
        );

        let read_val = realm.eval("u8[0]").expect("read u8[0]");
        assert_eq!(realm.format_value(read_val), "77");
        assert!(hook_calls.get() >= 1);
        assert!(!realm.vm().heap.is_buffer_dirty(buf_handle));

        realm.vm_mut().heap.set_buffer_read_hook(buf_handle, None);
        realm.eval("u8[0] = 42").expect("write u8[0]");
        assert!(realm.vm().heap.is_buffer_dirty(buf_handle));

        realm.vm_mut().heap.clear_buffer_dirty(buf_handle);
        assert!(!realm.vm().heap.is_buffer_dirty(buf_handle));
    }
}
