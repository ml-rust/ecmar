//! `ArrayBuffer`, `Uint8Array`, and `Float32Array` constructors and view helpers.

use crate::error::{EcmaError, EcmaResult};
use crate::heap::{Heap, HeapObject, JsTypedArray, TypedArrayKind};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::Vm;

/// Installs the global `ArrayBuffer` constructor.
pub(crate) fn install_array_buffer(vm: &mut Vm) -> EcmaResult<()> {
    let ctor = vm.alloc_builtin(array_buffer_ctor)?;
    vm.globals.insert("ArrayBuffer".into(), ctor);
    Ok(())
}

/// Installs `TypedArray` prototype methods and global `Uint8Array` / `Float32Array` constructors.
pub(crate) fn install_typed_arrays(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let fill_fn = vm.alloc_builtin(typed_array_fill)?;
    let _ = vm
        .heap
        .set_property(proto, "fill", fill_fn, &mut vm.shapes)?;

    let u8_ctor = vm.alloc_builtin(uint8_array_ctor)?;
    vm.globals.insert("Uint8Array".into(), u8_ctor);

    let f32_ctor = vm.alloc_builtin(float32_array_ctor)?;
    vm.globals.insert("Float32Array".into(), f32_ctor);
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
    // Check heap budget before allocating backing Vec<u8> so hostile sizes fail fast.
    vm.heap.check_budget(byte_len.saturating_add(32))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::OutOfMemory)?;
    buf.resize(byte_len, 0);
    let h = vm.heap.alloc(HeapObject::ArrayBuffer(buf))?;
    Ok(JsValue::from_handle(h))
}

fn uint8_array_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    construct_typed_array(vm, TypedArrayKind::Uint8, args)
}

fn float32_array_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    construct_typed_array(vm, TypedArrayKind::Float32, args)
}

fn construct_typed_array(
    vm: &mut Vm,
    kind: TypedArrayKind,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let width = kind.byte_width();
    let Some(first) = args.first().copied() else {
        let buf = vm.heap.alloc(HeapObject::ArrayBuffer(Vec::new()))?;
        let ta = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
            kind,
            buffer: buf,
            byte_offset: 0,
            length: 0,
        }))?;
        return Ok(JsValue::from_handle(ta));
    };

    if let Some(h) = first.as_handle() {
        match h.kind() {
            HeapKind::ArrayBuffer => {
                let buf_len = match vm.heap.get(h) {
                    Some(HeapObject::ArrayBuffer(b)) => b.len(),
                    _ => 0,
                };
                let length = buf_len / width;
                let ta = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
                    kind,
                    buffer: h,
                    byte_offset: 0,
                    length,
                }))?;
                return Ok(JsValue::from_handle(ta));
            }
            HeapKind::Array => {
                let length = match vm.heap.get(h) {
                    Some(HeapObject::Array(a)) => a.len(),
                    _ => 0,
                };
                let byte_len = length
                    .checked_mul(width)
                    .ok_or_else(|| EcmaError::RangeError("Invalid typed array length".into()))?;
                vm.heap.check_budget(byte_len.saturating_add(64))?;
                let values = match vm.heap.get(h) {
                    Some(HeapObject::Array(a)) => a.clone(),
                    _ => Vec::new(),
                };
                let mut buf = Vec::new();
                buf.try_reserve_exact(byte_len)
                    .map_err(|_| EcmaError::OutOfMemory)?;
                buf.resize(byte_len, 0);
                let buf_handle = vm.heap.alloc(HeapObject::ArrayBuffer(buf))?;
                let ta_handle = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
                    kind,
                    buffer: buf_handle,
                    byte_offset: 0,
                    length,
                }))?;
                for (i, val) in values.into_iter().enumerate() {
                    let num = vm.to_number(val);
                    typed_array_set_num(&mut vm.heap, ta_handle, i, num);
                }
                return Ok(JsValue::from_handle(ta_handle));
            }
            HeapKind::TypedArray => {
                let src_len = match vm.heap.get(h) {
                    Some(HeapObject::TypedArray(ta)) => ta.length,
                    _ => 0,
                };
                let byte_len = src_len
                    .checked_mul(width)
                    .ok_or_else(|| EcmaError::RangeError("Invalid typed array length".into()))?;
                vm.heap.check_budget(byte_len.saturating_add(64))?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(byte_len)
                    .map_err(|_| EcmaError::OutOfMemory)?;
                buf.resize(byte_len, 0);
                let buf_handle = vm.heap.alloc(HeapObject::ArrayBuffer(buf))?;
                let ta_handle = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
                    kind,
                    buffer: buf_handle,
                    byte_offset: 0,
                    length: src_len,
                }))?;
                for i in 0..src_len {
                    if let Some(v) = typed_array_get(&vm.heap, h, i) {
                        let num = vm.to_number(v);
                        typed_array_set_num(&mut vm.heap, ta_handle, i, num);
                    }
                }
                return Ok(JsValue::from_handle(ta_handle));
            }
            _ => {}
        }
    }

    let length = parse_byte_length(vm, Some(first))?;
    let byte_len = length
        .checked_mul(width)
        .ok_or_else(|| EcmaError::RangeError("Invalid typed array length".into()))?;
    vm.heap.check_budget(byte_len.saturating_add(64))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::OutOfMemory)?;
    buf.resize(byte_len, 0);
    let buf_handle = vm.heap.alloc(HeapObject::ArrayBuffer(buf))?;
    let ta_handle = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
        kind,
        buffer: buf_handle,
        byte_offset: 0,
        length,
    }))?;
    Ok(JsValue::from_handle(ta_handle))
}

fn typed_array_fill(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected TypedArray receiver".into()));
    };
    let len = match vm.heap.get(h) {
        Some(HeapObject::TypedArray(ta)) => ta.length,
        _ => return Err(EcmaError::TypeError("Expected TypedArray receiver".into())),
    };
    let num = vm.to_number(args.first().copied().unwrap_or_else(JsValue::undefined));
    for i in 0..len {
        typed_array_set_num(&mut vm.heap, h, i, num);
    }
    Ok(this)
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
    let bytes = match heap.get(ta.buffer)? {
        HeapObject::ArrayBuffer(b) => b.as_slice(),
        _ => return None,
    };
    let start = ta
        .byte_offset
        .checked_add(idx.checked_mul(ta.kind.byte_width())?)?;
    match ta.kind {
        TypedArrayKind::Uint8 => {
            let b = *bytes.get(start)?;
            Some(JsValue::from_int(i32::from(b)))
        }
        TypedArrayKind::Float32 => {
            let slice = bytes.get(start..start.checked_add(4)?)?;
            let arr = [slice[0], slice[1], slice[2], slice[3]];
            let f = f32::from_le_bytes(arr);
            Some(JsValue::from_f64(f64::from(f)))
        }
    }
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
    let Some(start) = idx
        .checked_mul(ta.kind.byte_width())
        .and_then(|off| ta.byte_offset.checked_add(off))
    else {
        return;
    };
    if let Some(HeapObject::ArrayBuffer(bytes)) = heap.get_mut(ta.buffer) {
        match ta.kind {
            TypedArrayKind::Uint8 => {
                if let Some(slot) = bytes.get_mut(start) {
                    *slot = to_uint8(num);
                }
            }
            TypedArrayKind::Float32 => {
                if let Some(end) = start.checked_add(4)
                    && let Some(slice) = bytes.get_mut(start..end)
                {
                    let f = num as f32;
                    slice.copy_from_slice(&f.to_le_bytes());
                }
            }
        }
    }
}

/// ECMAScript `ToUint8` conversion helper.
fn to_uint8(num: f64) -> u8 {
    if !num.is_finite() || num == 0.0 {
        return 0;
    }
    let truncated = num.trunc();
    let modulo = truncated.rem_euclid(256.0);
    modulo as u8
}
