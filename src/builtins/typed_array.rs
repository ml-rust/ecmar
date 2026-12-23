//! `ArrayBuffer`, `SharedArrayBuffer`, `DataView`, `Atomics`, and all 12 `TypedArray` views.

use crate::builtins::bigint::to_bigint_value;
use crate::builtins::iterator::{collect_iterable, next_iterator_value};
use crate::error::{EcmaError, EcmaResult};
use std::cell::RefCell;

use crate::heap::{
    ArrayIterKind, Heap, HeapObject, IteratorSource, JsArrayBuffer, JsDataView, JsIterator,
    JsTypedArray, PromiseState, TypedArrayKind,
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
    let bits = val.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        if frac != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }
    let new_exp = exp - 1023 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = frac | (1u64 << 52);
        let shift = (43 - new_exp) as u32;
        let round_bit = 1u64 << (shift - 1);
        let sticky = mant & (round_bit - 1);
        let mut h = (mant >> shift) as u16;
        if (mant & round_bit) != 0 && (sticky != 0 || (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let round_bit = 1u64 << 41;
    let sticky = frac & (round_bit - 1);
    let mut h = ((new_exp as u16) << 10) | ((frac >> 42) as u16);
    if (frac & round_bit) != 0 && (sticky != 0 || (h & 1) != 0) {
        h += 1;
    }
    sign | h
}

fn set_getter_meta(vm: &mut Vm, getter: JsValue, name: &str) -> EcmaResult<()> {
    let Some(h) = getter.as_handle() else {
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
    let _ = vm
        .heap
        .define_property(bag, "length", JsValue::from_int(0), desc, &mut vm.shapes)?;
    Ok(())
}

fn install_getter(
    vm: &mut Vm,
    target: Handle,
    name: &str,
    getter_fn: crate::vm::BuiltinFn,
) -> EcmaResult<()> {
    let attrs = crate::property::PropertyAttributes::new(false, false, true);
    let getter = vm.alloc_builtin(getter_fn)?;
    set_getter_meta(vm, getter, &format!("get {name}"))?;
    vm.define_accessor(target, name, Some(getter), None, attrs)
}

fn install_species_getter(vm: &mut Vm, ctor_h: Handle) -> EcmaResult<()> {
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
        && species_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let species_key = vm.to_property_key(species_sym).into_owned();
        let species_getter = vm.alloc_builtin(ta_get_species)?;
        set_getter_meta(vm, species_getter, "get [Symbol.species]")?;
        let attrs = crate::property::PropertyAttributes::new(false, false, true);
        vm.define_accessor(ctor_h, &species_key, Some(species_getter), None, attrs)?;
    }
    Ok(())
}

fn ta_get_species(_vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(this)
}

fn typed_array_abstract_ctor(
    _vm: &mut Vm,
    _this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    Err(EcmaError::TypeError(
        "Abstract class TypedArray not directly constructable".into(),
    ))
}

fn ab_get_byte_length(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => Ok(JsValue::from_f64(if b.detached {
            0.0
        } else {
            b.data.len() as f64
        })),
        _ => Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    }
}

fn ab_get_max_byte_length(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => Ok(JsValue::from_f64(if b.detached {
            0.0
        } else {
            b.max_byte_length.unwrap_or(b.data.len()) as f64
        })),
        _ => Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    }
}

fn ab_get_resizable(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => Ok(JsValue::from_bool(b.max_byte_length.is_some())),
        _ => Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    }
}

fn ab_get_detached(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => Ok(JsValue::from_bool(b.detached)),
        _ => Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    }
}

fn ab_get_immutable(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => Ok(JsValue::from_bool(b.immutable)),
        _ => Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    }
}

fn sab_get_byte_length(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        ));
    };
    match vm.heap.get(h) {
        Some(HeapObject::SharedArrayBuffer(b)) => Ok(JsValue::from_f64(b.len() as f64)),
        _ => Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        )),
    }
}

fn sab_get_max_byte_length(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        ));
    };
    match vm.heap.get(h) {
        Some(HeapObject::SharedArrayBuffer(b)) => Ok(JsValue::from_f64(
            vm.heap.sab_max_byte_length(h).unwrap_or(b.len()) as f64,
        )),
        _ => Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        )),
    }
}

fn sab_get_growable(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        ));
    };
    match vm.heap.get(h) {
        Some(HeapObject::SharedArrayBuffer(_)) => {
            Ok(JsValue::from_bool(vm.heap.sab_max_byte_length(h).is_some()))
        }
        _ => Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        )),
    }
}

fn dv_get_buffer(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected DataView receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::DataView(dv)) => Ok(JsValue::from_handle(dv.buffer)),
        _ => Err(EcmaError::TypeError("Expected DataView receiver".into())),
    }
}

fn dv_effective_byte_length(dv: &JsDataView, buf_len: usize) -> Option<usize> {
    if dv.auto_length {
        if dv.byte_offset > buf_len {
            return None;
        }
        return Some(buf_len - dv.byte_offset);
    }
    if dv
        .byte_offset
        .checked_add(dv.byte_length)
        .is_none_or(|e| e > buf_len)
    {
        return None;
    }
    Some(dv.byte_length)
}

fn dv_get_byte_length(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected DataView receiver".into()));
    };
    let dv = match vm.heap.get(h) {
        Some(HeapObject::DataView(dv)) => *dv,
        _ => return Err(EcmaError::TypeError("Expected DataView receiver".into())),
    };
    if typed_array_buffer_detached(&vm.heap, dv.buffer) {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    }
    let buf_len = vm.heap.buffer_bytes(dv.buffer).map_or(0, <[u8]>::len);
    Ok(JsValue::from_f64(
        dv_effective_byte_length(&dv, buf_len).unwrap_or(0) as f64,
    ))
}

fn dv_get_byte_offset(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected DataView receiver".into()));
    };
    let dv = match vm.heap.get(h) {
        Some(HeapObject::DataView(dv)) => *dv,
        _ => return Err(EcmaError::TypeError("Expected DataView receiver".into())),
    };
    if typed_array_buffer_detached(&vm.heap, dv.buffer) {
        return Ok(JsValue::from_f64(0.0));
    }
    let buf_len = vm.heap.buffer_bytes(dv.buffer).map_or(0, <[u8]>::len);
    if dv_effective_byte_length(&dv, buf_len).is_none() {
        return Ok(JsValue::from_f64(0.0));
    }
    Ok(JsValue::from_f64(dv.byte_offset as f64))
}

fn set_fn_meta(vm: &mut Vm, fn_val: JsValue, name: &str, length: i32) -> EcmaResult<()> {
    let Some(nid) = fn_val.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) else {
        return Ok(());
    };
    let bag = match vm.native_props.get(&nid).copied() {
        Some(h) => h,
        None => {
            let h = vm.heap.alloc_object(vm.object_proto)?;
            vm.native_props.insert(nid, h);
            vm.bump_proto_epoch();
            h
        }
    };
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

fn ab_is_view(_vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_view = args
        .first()
        .and_then(|v| v.as_handle())
        .is_some_and(|h| matches!(h.kind(), HeapKind::TypedArray | HeapKind::DataView));
    Ok(JsValue::from_bool(is_view))
}

/// Installs `ArrayBuffer` (with resizable support) and `SharedArrayBuffer`.
pub(crate) fn install_array_buffer(vm: &mut Vm) -> EcmaResult<()> {
    let proto_fn_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let tag_desc = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, true),
    );
    let tag_key = vm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|sym_ctor| vm.get_property(sym_ctor, "toStringTag").ok())
        .filter(|sym| {
            sym.as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
        })
        .map(|sym| vm.to_property_key(sym).into_owned());

    let ab_proto = vm.heap.alloc_object(vm.object_proto)?;
    let resize_fn = vm.alloc_builtin(ab_resize)?;
    set_fn_meta(vm, resize_fn, "resize", 1)?;
    let _ =
        vm.heap
            .define_property(ab_proto, "resize", resize_fn, proto_fn_desc, &mut vm.shapes)?;
    let slice_fn = vm.alloc_builtin(ab_slice)?;
    set_fn_meta(vm, slice_fn, "slice", 2)?;
    let _ = vm
        .heap
        .define_property(ab_proto, "slice", slice_fn, proto_fn_desc, &mut vm.shapes)?;
    let transfer_fn = vm.alloc_builtin(ab_transfer)?;
    set_fn_meta(vm, transfer_fn, "transfer", 0)?;
    let _ = vm.heap.define_property(
        ab_proto,
        "transfer",
        transfer_fn,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    let transfer_fixed_fn = vm.alloc_builtin(ab_transfer_to_fixed_length)?;
    set_fn_meta(vm, transfer_fixed_fn, "transferToFixedLength", 0)?;
    let _ = vm.heap.define_property(
        ab_proto,
        "transferToFixedLength",
        transfer_fixed_fn,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    let transfer_immutable_fn = vm.alloc_builtin(ab_transfer_to_immutable)?;
    set_fn_meta(vm, transfer_immutable_fn, "transferToImmutable", 0)?;
    let _ = vm.heap.define_property(
        ab_proto,
        "transferToImmutable",
        transfer_immutable_fn,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    let slice_immutable_fn = vm.alloc_builtin(ab_slice_to_immutable)?;
    set_fn_meta(vm, slice_immutable_fn, "sliceToImmutable", 2)?;
    let _ = vm.heap.define_property(
        ab_proto,
        "sliceToImmutable",
        slice_immutable_fn,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    install_getter(vm, ab_proto, "byteLength", ab_get_byte_length)?;
    install_getter(vm, ab_proto, "maxByteLength", ab_get_max_byte_length)?;
    install_getter(vm, ab_proto, "resizable", ab_get_resizable)?;
    install_getter(vm, ab_proto, "detached", ab_get_detached)?;
    install_getter(vm, ab_proto, "immutable", ab_get_immutable)?;
    vm.array_buffer_proto = Some(ab_proto);
    let ab_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: array_buffer_ctor,
        prototype: ab_proto,
    });
    let ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(ab_ctor_id))?);
    set_fn_meta(vm, ctor, "ArrayBuffer", 1)?;
    let _ =
        vm.heap
            .define_property(ab_proto, "constructor", ctor, proto_fn_desc, &mut vm.shapes)?;
    if let Some(tk) = &tag_key {
        let ab_tag = vm.heap.alloc_string("ArrayBuffer")?;
        let _ = vm
            .heap
            .define_property(ab_proto, tk, ab_tag, tag_desc, &mut vm.shapes)?;
    }
    let is_view_fn = vm.alloc_builtin(ab_is_view)?;
    set_fn_meta(vm, is_view_fn, "isView", 1)?;
    if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(ab_proto))?;
        vm.set_native_prop(nid, "isView", is_view_fn)?;
    }
    if let Some(ctor_h) = ctor.as_handle() {
        install_species_getter(vm, ctor_h)?;
    }
    vm.globals.insert("ArrayBuffer".into(), ctor);

    let sab_proto = vm.heap.alloc_object(vm.object_proto)?;
    let sab_grow_fn = vm.alloc_builtin(sab_grow)?;
    set_fn_meta(vm, sab_grow_fn, "grow", 1)?;
    let _ = vm.heap.define_property(
        sab_proto,
        "grow",
        sab_grow_fn,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    let sab_slice_fn = vm.alloc_builtin(sab_slice)?;
    set_fn_meta(vm, sab_slice_fn, "slice", 2)?;
    let _ = vm.heap.define_property(
        sab_proto,
        "slice",
        sab_slice_fn,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    install_getter(vm, sab_proto, "byteLength", sab_get_byte_length)?;
    install_getter(vm, sab_proto, "maxByteLength", sab_get_max_byte_length)?;
    install_getter(vm, sab_proto, "growable", sab_get_growable)?;
    vm.shared_array_buffer_proto = Some(sab_proto);
    let sab_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: shared_array_buffer_ctor,
        prototype: sab_proto,
    });
    let sab_ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(sab_ctor_id))?);
    set_fn_meta(vm, sab_ctor, "SharedArrayBuffer", 1)?;
    let _ = vm.heap.define_property(
        sab_proto,
        "constructor",
        sab_ctor,
        proto_fn_desc,
        &mut vm.shapes,
    )?;
    if let Some(tk) = &tag_key {
        let sab_tag = vm.heap.alloc_string("SharedArrayBuffer")?;
        let _ = vm
            .heap
            .define_property(sab_proto, tk, sab_tag, tag_desc, &mut vm.shapes)?;
    }
    if let Some(nid) = sab_ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        vm.set_native_prop(nid, "prototype", JsValue::from_handle(sab_proto))?;
        if let Some(bag) = vm.native_props.get(&nid).copied() {
            let _ = vm.heap.define_property(
                bag,
                "prototype",
                JsValue::from_handle(sab_proto),
                crate::property::PropertyDescriptor::data(
                    crate::property::PropertyAttributes::new(false, false, false),
                ),
                &mut vm.shapes,
            )?;
        }
    }
    if let Some(sab_ctor_h) = sab_ctor.as_handle() {
        install_species_getter(vm, sab_ctor_h)?;
    }
    vm.globals.insert("SharedArrayBuffer".into(), sab_ctor);
    Ok(())
}

/// Installs all 12 `TypedArray` constructors and shared `TypedArray.prototype` methods.
pub(crate) fn install_typed_arrays(vm: &mut Vm, proto: Handle) -> EcmaResult<()> {
    let methods: [(&str, crate::vm::BuiltinFn, i32); 29] = [
        ("fill", typed_array_fill, 1),
        ("subarray", typed_array_subarray, 2),
        ("set", typed_array_set, 1),
        ("slice", typed_array_slice, 2),
        ("copyWithin", typed_array_copy_within, 2),
        ("map", typed_array_map, 1),
        ("filter", typed_array_filter, 1),
        ("reduce", typed_array_reduce, 1),
        ("reduceRight", typed_array_reduce_right, 1),
        ("forEach", typed_array_for_each, 1),
        ("every", typed_array_every, 1),
        ("some", typed_array_some, 1),
        ("entries", typed_array_entries, 0),
        ("keys", typed_array_keys, 0),
        ("indexOf", typed_array_index_of, 1),
        ("lastIndexOf", typed_array_last_index_of, 1),
        ("find", typed_array_find, 1),
        ("findIndex", typed_array_find_index, 1),
        ("findLast", typed_array_find_last, 1),
        ("findLastIndex", typed_array_find_last_index, 1),
        ("includes", typed_array_includes, 1),
        ("join", typed_array_join, 1),
        ("toLocaleString", typed_array_to_locale_string, 0),
        ("reverse", typed_array_reverse, 0),
        ("toReversed", typed_array_to_reversed, 0),
        ("sort", typed_array_sort, 1),
        ("toSorted", typed_array_to_sorted, 1),
        ("with", typed_array_with, 2),
        ("at", typed_array_at, 1),
    ];
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    for (name, f, len) in methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(proto, name, val, non_enum, &mut vm.shapes)?;
    }
    if let Some(arr_proto) = vm.array_proto
        && let Ok(to_str) = vm.get_property(JsValue::from_handle(arr_proto), "toString")
        && Vm::is_callable_value(to_str)
    {
        let _ = vm
            .heap
            .define_property(proto, "toString", to_str, non_enum, &mut vm.shapes)?;
    }
    let values_fn = vm.alloc_builtin(typed_array_values)?;
    set_fn_meta(vm, values_fn, "values", 0)?;
    let _ = vm
        .heap
        .define_property(proto, "values", values_fn, non_enum, &mut vm.shapes)?;
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(iter_sym) = vm.get_property(sym_ctor, "iterator")
        && iter_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let iter_key = vm.to_property_key(iter_sym).into_owned();
        let _ = vm
            .heap
            .define_property(proto, &iter_key, values_fn, non_enum, &mut vm.shapes)?;
    }

    let accessor_attrs = crate::property::PropertyAttributes::new(false, false, true);
    let accessors: [(&str, crate::vm::BuiltinFn); 4] = [
        ("buffer", typed_array_get_buffer),
        ("byteLength", typed_array_get_byte_length),
        ("byteOffset", typed_array_get_byte_offset),
        ("length", typed_array_get_length),
    ];
    for (name, getter_fn) in accessors {
        let getter = vm.alloc_builtin(getter_fn)?;
        set_getter_meta(vm, getter, &format!("get {name}"))?;
        vm.define_accessor(proto, name, Some(getter), None, accessor_attrs)?;
    }
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
        && tag_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let tag_key = vm.to_property_key(tag_sym).into_owned();
        let getter = vm.alloc_builtin(typed_array_get_to_string_tag)?;
        set_getter_meta(vm, getter, "get [Symbol.toStringTag]")?;
        vm.define_accessor(proto, &tag_key, Some(getter), None, accessor_attrs)?;
    }

    let readonly_non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(false, false, false),
    );
    let ta_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: typed_array_abstract_ctor,
        prototype: proto,
    });
    let ta_ctor_h = Some(vm.heap.alloc(HeapObject::NativeFn(ta_id))?);
    let ta_ctor = ta_ctor_h.map_or(JsValue::undefined(), JsValue::from_handle);
    set_fn_meta(vm, ta_ctor, "TypedArray", 0)?;
    if let Some(h) = ta_ctor_h {
        let bag = vm.resolve_prop_target(h)?;
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(proto),
            readonly_non_enum,
            &mut vm.shapes,
        )?;
    }
    if let Some(nid) = ta_ctor_h.and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let from_fn = vm.alloc_builtin(typed_array_static_from)?;
        set_fn_meta(vm, from_fn, "from", 1)?;
        vm.set_native_prop(nid, "from", from_fn)?;
        let of_fn = vm.alloc_builtin(typed_array_static_of)?;
        set_fn_meta(vm, of_fn, "of", 0)?;
        vm.set_native_prop(nid, "of", of_fn)?;
    }
    if let Some(h) = ta_ctor_h {
        install_species_getter(vm, h)?;
    }
    let _ = vm
        .heap
        .define_property(proto, "constructor", ta_ctor, non_enum, &mut vm.shapes)?;

    let ctors: [(&str, TypedArrayKind, crate::vm::BuiltinFn); 12] = [
        ("Int8Array", TypedArrayKind::Int8, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Int8, t, a)
        }),
        ("Uint8Array", TypedArrayKind::Uint8, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Uint8, t, a)
        }),
        (
            "Uint8ClampedArray",
            TypedArrayKind::Uint8Clamped,
            |vm, t, a| construct_typed_array(vm, TypedArrayKind::Uint8Clamped, t, a),
        ),
        ("Int16Array", TypedArrayKind::Int16, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Int16, t, a)
        }),
        ("Uint16Array", TypedArrayKind::Uint16, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Uint16, t, a)
        }),
        ("Int32Array", TypedArrayKind::Int32, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Int32, t, a)
        }),
        ("Uint32Array", TypedArrayKind::Uint32, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Uint32, t, a)
        }),
        ("Float16Array", TypedArrayKind::Float16, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Float16, t, a)
        }),
        ("Float32Array", TypedArrayKind::Float32, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Float32, t, a)
        }),
        ("Float64Array", TypedArrayKind::Float64, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::Float64, t, a)
        }),
        ("BigInt64Array", TypedArrayKind::BigInt64, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::BigInt64, t, a)
        }),
        ("BigUint64Array", TypedArrayKind::BigUint64, |vm, t, a| {
            construct_typed_array(vm, TypedArrayKind::BigUint64, t, a)
        }),
    ];
    for (name, kind, f) in ctors {
        let ctor_proto = vm.heap.alloc_object(Some(proto))?;
        let bpe = JsValue::from_int(kind.byte_width() as i32);
        let _ = vm.heap.define_property(
            ctor_proto,
            "BYTES_PER_ELEMENT",
            bpe,
            readonly_non_enum,
            &mut vm.shapes,
        )?;
        if let Some(slot) = vm.typed_array_protos.get_mut(kind as usize) {
            *slot = Some(ctor_proto);
        }
        let id = crate::heap::NativeFnId(vm.natives.len() as u32);
        vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
            ctor: f,
            prototype: ctor_proto,
        });
        let ctor_h = vm.heap.alloc(HeapObject::NativeFn(id))?;
        let ctor = JsValue::from_handle(ctor_h);
        set_fn_meta(vm, ctor, name, 3)?;
        let _ =
            vm.heap
                .define_property(ctor_proto, "constructor", ctor, non_enum, &mut vm.shapes)?;
        let bag = vm.resolve_prop_target(ctor_h)?;
        let _ = vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(ctor_proto),
            readonly_non_enum,
            &mut vm.shapes,
        )?;
        let _ = vm.heap.define_property(
            bag,
            "BYTES_PER_ELEMENT",
            bpe,
            readonly_non_enum,
            &mut vm.shapes,
        )?;
        if let Some(nid) = ctor.as_handle().and_then(|h| match vm.heap.get(h) {
            Some(HeapObject::NativeFn(id)) => Some(id.0),
            _ => None,
        }) && let Some(ta_h) = ta_ctor_h
        {
            vm.native_protos.insert(nid, ta_h);
        }
        if kind == TypedArrayKind::Uint8 {
            let from_b64_fn = vm.alloc_builtin(uint8_from_base64)?;
            set_fn_meta(vm, from_b64_fn, "fromBase64", 1)?;
            let _ = vm.heap.define_property(
                bag,
                "fromBase64",
                from_b64_fn,
                non_enum,
                &mut vm.shapes,
            )?;
            let from_hex_fn = vm.alloc_builtin(uint8_from_hex)?;
            set_fn_meta(vm, from_hex_fn, "fromHex", 1)?;
            let _ =
                vm.heap
                    .define_property(bag, "fromHex", from_hex_fn, non_enum, &mut vm.shapes)?;
            let to_b64_fn = vm.alloc_builtin(uint8_to_base64)?;
            set_fn_meta(vm, to_b64_fn, "toBase64", 0)?;
            let _ = vm.heap.define_property(
                ctor_proto,
                "toBase64",
                to_b64_fn,
                non_enum,
                &mut vm.shapes,
            )?;
            let to_hex_fn = vm.alloc_builtin(uint8_to_hex)?;
            set_fn_meta(vm, to_hex_fn, "toHex", 0)?;
            let _ = vm.heap.define_property(
                ctor_proto,
                "toHex",
                to_hex_fn,
                non_enum,
                &mut vm.shapes,
            )?;
            let set_b64_fn = vm.alloc_builtin(uint8_set_from_base64)?;
            set_fn_meta(vm, set_b64_fn, "setFromBase64", 1)?;
            let _ = vm.heap.define_property(
                ctor_proto,
                "setFromBase64",
                set_b64_fn,
                non_enum,
                &mut vm.shapes,
            )?;
            let set_hex_fn = vm.alloc_builtin(uint8_set_from_hex)?;
            set_fn_meta(vm, set_hex_fn, "setFromHex", 1)?;
            let _ = vm.heap.define_property(
                ctor_proto,
                "setFromHex",
                set_hex_fn,
                non_enum,
                &mut vm.shapes,
            )?;
        }
        if let Some(ctor_h) = ctor.as_handle() {
            install_species_getter(vm, ctor_h)?;
        }
        vm.globals.insert(name.into(), ctor);
    }
    Ok(())
}

/// Installs `DataView` and `Atomics`.
pub(crate) fn install_data_view_and_atomics(vm: &mut Vm, object_proto: Handle) -> EcmaResult<()> {
    let dv_proto = vm.heap.alloc_object(Some(object_proto))?;
    let non_enum = crate::property::PropertyDescriptor::data(
        crate::property::PropertyAttributes::new(true, false, true),
    );
    let dv_methods: [(&str, crate::vm::BuiltinFn, i32); 22] = [
        (
            "getInt8",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Int8),
            1,
        ),
        (
            "setInt8",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Int8),
            2,
        ),
        (
            "getUint8",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Uint8),
            1,
        ),
        (
            "setUint8",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Uint8),
            2,
        ),
        (
            "getInt16",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Int16),
            1,
        ),
        (
            "setInt16",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Int16),
            2,
        ),
        (
            "getUint16",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Uint16),
            1,
        ),
        (
            "setUint16",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Uint16),
            2,
        ),
        (
            "getInt32",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Int32),
            1,
        ),
        (
            "setInt32",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Int32),
            2,
        ),
        (
            "getUint32",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Uint32),
            1,
        ),
        (
            "setUint32",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Uint32),
            2,
        ),
        (
            "getFloat16",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Float16),
            1,
        ),
        (
            "setFloat16",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Float16),
            2,
        ),
        (
            "getFloat32",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Float32),
            1,
        ),
        (
            "setFloat32",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Float32),
            2,
        ),
        (
            "getFloat64",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::Float64),
            1,
        ),
        (
            "setFloat64",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::Float64),
            2,
        ),
        (
            "getBigInt64",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::BigInt64),
            1,
        ),
        (
            "setBigInt64",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::BigInt64),
            2,
        ),
        (
            "getBigUint64",
            |vm, t, a| dv_get(vm, t, a, TypedArrayKind::BigUint64),
            1,
        ),
        (
            "setBigUint64",
            |vm, t, a| dv_set(vm, t, a, TypedArrayKind::BigUint64),
            2,
        ),
    ];
    for (name, f, len) in dv_methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(dv_proto, name, val, non_enum, &mut vm.shapes)?;
    }
    install_getter(vm, dv_proto, "buffer", dv_get_buffer)?;
    install_getter(vm, dv_proto, "byteLength", dv_get_byte_length)?;
    install_getter(vm, dv_proto, "byteOffset", dv_get_byte_offset)?;
    vm.data_view_proto = Some(dv_proto);
    let dv_ctor_id = crate::heap::NativeFnId(vm.natives.len() as u32);
    vm.natives.push(crate::vm::NativeCallable::BuiltinCtor {
        ctor: data_view_ctor,
        prototype: dv_proto,
    });
    let dv_ctor = JsValue::from_handle(vm.heap.alloc(HeapObject::NativeFn(dv_ctor_id))?);
    set_fn_meta(vm, dv_ctor, "DataView", 1)?;
    let _ = vm
        .heap
        .define_property(dv_proto, "constructor", dv_ctor, non_enum, &mut vm.shapes)?;
    let tag_key = vm
        .globals
        .get("Symbol")
        .copied()
        .and_then(|sym_ctor| vm.get_property(sym_ctor, "toStringTag").ok())
        .filter(|sym| {
            sym.as_handle()
                .is_some_and(|h| h.kind() == HeapKind::Symbol)
        })
        .map(|sym| vm.to_property_key(sym).into_owned());
    if let Some(tk) = &tag_key {
        let dv_tag = vm.heap.alloc_string("DataView")?;
        let tag_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = vm
            .heap
            .define_property(dv_proto, tk, dv_tag, tag_desc, &mut vm.shapes)?;
    }
    if let Some(nid) = dv_ctor.as_handle().and_then(|h| match vm.heap.get(h) {
        Some(HeapObject::NativeFn(id)) => Some(id.0),
        _ => None,
    }) {
        let bag = match vm.native_props.get(&nid).copied() {
            Some(h) => h,
            None => {
                let h = vm.heap.alloc_object(vm.object_proto)?;
                vm.native_props.insert(nid, h);
                vm.bump_proto_epoch();
                h
            }
        };
        let proto_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, false),
        );
        vm.heap.define_property(
            bag,
            "prototype",
            JsValue::from_handle(dv_proto),
            proto_desc,
            &mut vm.shapes,
        )?;
    }
    vm.globals.insert("DataView".into(), dv_ctor);

    let atomics = vm.heap.alloc_object(Some(object_proto))?;
    let a_methods: [(&str, crate::vm::BuiltinFn, i32); 14] = [
        ("load", atomics_load, 2),
        ("store", atomics_store, 3),
        ("add", |vm, _, a| atomics_rmw(vm, a, 0), 3),
        ("sub", |vm, _, a| atomics_rmw(vm, a, 1), 3),
        ("and", |vm, _, a| atomics_rmw(vm, a, 2), 3),
        ("or", |vm, _, a| atomics_rmw(vm, a, 3), 3),
        ("xor", |vm, _, a| atomics_rmw(vm, a, 4), 3),
        ("exchange", |vm, _, a| atomics_rmw(vm, a, 5), 3),
        ("compareExchange", atomics_compare_exchange, 4),
        ("isLockFree", atomics_is_lock_free, 1),
        ("notify", atomics_notify, 3),
        ("pause", atomics_pause, 0),
        ("wait", atomics_wait, 4),
        ("waitAsync", atomics_wait_async, 4),
    ];
    for (name, f, len) in a_methods {
        let val = vm.alloc_builtin(f)?;
        set_fn_meta(vm, val, name, len)?;
        let _ = vm
            .heap
            .define_property(atomics, name, val, non_enum, &mut vm.shapes)?;
    }
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(tag_sym) = vm.get_property(sym_ctor, "toStringTag")
        && tag_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let tag_key = vm.to_property_key(tag_sym).into_owned();
        let tag_val = vm.heap.alloc_string("Atomics")?;
        let tag_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(false, false, true),
        );
        let _ = vm
            .heap
            .define_property(atomics, &tag_key, tag_val, tag_desc, &mut vm.shapes)?;
    }
    vm.globals
        .insert("Atomics".into(), JsValue::from_handle(atomics));
    Ok(())
}

fn parse_byte_length(vm: &mut Vm, val: Option<JsValue>) -> EcmaResult<usize> {
    let Some(v) = val else {
        return Ok(0);
    };
    if v.is_undefined() {
        return Ok(0);
    }
    let integer = to_integer_or_infinity(vm, v)?;
    if integer == 0.0 {
        return Ok(0);
    }
    if !integer.is_finite() || integer < 0.0 || integer > 9_007_199_254_740_991.0 {
        return Err(EcmaError::RangeError("Invalid typed array length".into()));
    }
    Ok(integer as usize)
}

fn get_max_byte_length_option(vm: &mut Vm, options: Option<JsValue>) -> EcmaResult<Option<usize>> {
    let Some(opt) = options else {
        return Ok(None);
    };
    if !opt.as_handle().is_some_and(|h| {
        !matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) {
        return Ok(None);
    }
    let max_v = vm.get_property(opt, "maxByteLength")?;
    if max_v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(parse_byte_length(vm, Some(max_v))?))
}

const MAX_BUFFER_BYTE_LENGTH: u64 = 1u64 << 32;

fn array_buffer_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this
        .as_handle()
        .is_none_or(|h| h.kind() != HeapKind::Object)
    {
        return Err(EcmaError::TypeError(
            "Constructor ArrayBuffer requires 'new'".into(),
        ));
    }
    let byte_len = parse_byte_length(vm, args.first().copied())?;
    let max_byte_length = get_max_byte_length_option(vm, args.get(1).copied())?;
    if let Some(max_len) = max_byte_length {
        if max_len < byte_len {
            return Err(EcmaError::RangeError(
                "maxByteLength must be >= byteLength".into(),
            ));
        }
        if (max_len as u64) > MAX_BUFFER_BYTE_LENGTH {
            return Err(EcmaError::RangeError(
                "Array buffer allocation failed".into(),
            ));
        }
    }
    vm.heap
        .check_budget(byte_len.saturating_add(32))
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    data.resize(byte_len, 0);
    let h = vm
        .heap
        .alloc(HeapObject::ArrayBuffer(Box::new(JsArrayBuffer {
            data,
            max_byte_length,
            dirty: false,
            on_before_read: None,
            detached: false,
            immutable: false,
        })))?;
    Ok(JsValue::from_handle(h))
}

fn ab_resize(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    let max_opt = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => {
            if b.immutable {
                return Err(EcmaError::TypeError("ArrayBuffer is immutable".into()));
            }
            b.max_byte_length
        }
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let Some(max_len) = max_opt else {
        return Err(EcmaError::TypeError(
            "Cannot resize a fixed-length ArrayBuffer".into(),
        ));
    };
    let new_len = parse_byte_length(vm, args.first().copied())?;
    let old_len = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => {
            if b.detached {
                return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
            }
            b.data.len()
        }
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    if new_len > max_len {
        return Err(EcmaError::RangeError(
            "New length exceeds maxByteLength".into(),
        ));
    }
    if new_len > old_len {
        vm.heap
            .grow_accounting(new_len - old_len)
            .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    } else if new_len < old_len {
        vm.heap.shrink_accounting(old_len - new_len);
    }
    if let Some(HeapObject::ArrayBuffer(b)) = vm.heap.get_mut(h) {
        b.data.resize(new_len, 0);
    }
    Ok(JsValue::undefined())
}

fn ab_transfer_impl(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
    preserve_max: bool,
    immutable: bool,
) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    let initial_len = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => b.data.len(),
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let new_len = match args.first().copied() {
        None => initial_len,
        Some(v) if v.is_undefined() => initial_len,
        Some(v) => parse_byte_length(vm, Some(v))?,
    };
    let (old_len, old_max) = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => {
            if b.detached {
                return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
            }
            if b.immutable {
                return Err(EcmaError::TypeError("ArrayBuffer is immutable".into()));
            }
            (b.data.len(), b.max_byte_length)
        }
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let new_max = if preserve_max {
        old_max.map(|m| m.max(new_len))
    } else {
        None
    };
    let copy_len = new_len.min(old_len);
    let mut data = Vec::new();
    data.try_reserve_exact(new_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    if let Some(HeapObject::ArrayBuffer(b)) = vm.heap.get_mut(h) {
        if b.detached {
            return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
        }
        if let Some(src) = b.data.get(..copy_len) {
            data.extend_from_slice(src);
        }
        data.resize(new_len, 0);
        b.data.clear();
        b.detached = true;
    }
    let out = vm
        .heap
        .alloc(HeapObject::ArrayBuffer(Box::new(JsArrayBuffer {
            data,
            max_byte_length: new_max,
            dirty: false,
            on_before_read: None,
            detached: false,
            immutable,
        })))?;
    Ok(JsValue::from_handle(out))
}

fn ab_transfer(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    ab_transfer_impl(vm, this, args, true, false)
}

fn ab_transfer_to_fixed_length(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    ab_transfer_impl(vm, this, args, false, false)
}

fn ab_transfer_to_immutable(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    ab_transfer_impl(vm, this, args, false, true)
}

fn ab_slice_to_immutable(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    let len = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => {
            if b.detached {
                return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
            }
            b.data.len()
        }
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let start_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
    let rel_start = to_integer_or_infinity(vm, start_arg)?;
    let from = resolve_rel_idx(rel_start, len);
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let rel_end = if end_arg.is_undefined() {
        len as f64
    } else {
        to_integer_or_infinity(vm, end_arg)?
    };
    let to = resolve_rel_idx(rel_end, len);
    let new_len = to.saturating_sub(from);
    // Re-check detachment before final bounds check (steps 11 and 14).
    let current_len = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => {
            if b.detached {
                return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
            }
            b.data.len()
        }
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    if current_len < to {
        return Err(EcmaError::RangeError(
            "ArrayBuffer shrunk below slice end".into(),
        ));
    }
    vm.heap
        .check_budget(new_len.saturating_add(32))
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(new_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    if let Some(src) = vm.heap.buffer_bytes_synced(h)
        && let Some(slice) = src.get(from..from + new_len)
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
            detached: false,
            immutable: true,
        })))?;
    Ok(JsValue::from_handle(out))
}

fn sab_grow(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        ));
    };
    if !matches!(vm.heap.get(h), Some(HeapObject::SharedArrayBuffer(_))) {
        return Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        ));
    }
    let Some(max_len) = vm.heap.sab_max_byte_length(h) else {
        return Err(EcmaError::TypeError(
            "Cannot grow a fixed-length SharedArrayBuffer".into(),
        ));
    };
    let new_len = parse_byte_length(vm, args.first().copied())?;
    let old_len = match vm.heap.get(h) {
        Some(HeapObject::SharedArrayBuffer(b)) => b.len(),
        _ => {
            return Err(EcmaError::TypeError(
                "Expected SharedArrayBuffer receiver".into(),
            ));
        }
    };
    if new_len < old_len || new_len > max_len {
        return Err(EcmaError::RangeError(
            "Invalid SharedArrayBuffer grow length".into(),
        ));
    }
    if new_len > old_len {
        vm.heap
            .grow_accounting(new_len - old_len)
            .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
        if let Some(HeapObject::SharedArrayBuffer(b)) = vm.heap.get_mut(h) {
            b.resize(new_len, 0);
        }
    }
    Ok(JsValue::undefined())
}

fn typed_array_get_to_string_tag(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Ok(JsValue::undefined());
    };
    let Some(HeapObject::TypedArray(ta)) = vm.heap.get(h) else {
        return Ok(JsValue::undefined());
    };
    let name = ta.kind.ctor_name();
    let s = vm.heap.alloc_string(name)?;
    Ok(s)
}

fn ab_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into()));
    };
    let byte_len = match vm.heap.get(h) {
        Some(HeapObject::ArrayBuffer(b)) => {
            if b.detached {
                return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
            }
            b.data.len()
        }
        _ => return Err(EcmaError::TypeError("Expected ArrayBuffer receiver".into())),
    };
    let start = match args.first().copied() {
        Some(v) => resolve_rel_idx(to_integer_or_infinity(vm, v)?, byte_len),
        None => 0,
    };
    let end = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => resolve_rel_idx(to_integer_or_infinity(vm, v)?, byte_len),
        _ => byte_len,
    };
    let new_len = end.saturating_sub(start);
    if let Ok(ctor_val) = vm.get_property(this, "constructor")
        && !ctor_val.is_undefined()
    {
        if !ctor_val.as_handle().is_some_and(|ch| {
            !matches!(
                ch.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) {
            return Err(EcmaError::TypeError(
                "ArrayBuffer constructor is not an object".into(),
            ));
        }
        let species = if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
            && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
            && species_sym
                .as_handle()
                .is_some_and(|sh| sh.kind() == HeapKind::Symbol)
        {
            let species_key = vm.to_property_key(species_sym).into_owned();
            vm.get_property(ctor_val, &species_key)?
        } else {
            JsValue::undefined()
        };
        if !species.is_nullish() {
            let new_val =
                vm.exec_new_with_target(species, &[JsValue::from_f64(new_len as f64)], None)?;
            let Some(new_h) = new_val.as_handle() else {
                return Err(EcmaError::TypeError(
                    "Species constructor did not return an ArrayBuffer".into(),
                ));
            };
            if new_h == h {
                return Err(EcmaError::TypeError(
                    "Species constructor returned same ArrayBuffer".into(),
                ));
            }
            match vm.heap.get(new_h) {
                Some(HeapObject::ArrayBuffer(b)) => {
                    if b.detached {
                        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
                    }
                    if b.immutable {
                        return Err(EcmaError::TypeError("ArrayBuffer is immutable".into()));
                    }
                    if b.data.len() < new_len {
                        return Err(EcmaError::TypeError(
                            "Species ArrayBuffer is too small".into(),
                        ));
                    }
                }
                _ => {
                    return Err(EcmaError::TypeError(
                        "Species constructor did not return an ArrayBuffer".into(),
                    ));
                }
            }
            if matches!(vm.heap.get(h), Some(HeapObject::ArrayBuffer(b)) if b.detached) {
                return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
            }
            let copied = vm
                .heap
                .buffer_bytes_synced(h)
                .and_then(|src| src.get(start..start + new_len))
                .map(|s| s.to_vec());
            if let Some(bytes) = copied
                && let Some(HeapObject::ArrayBuffer(dst)) = vm.heap.get_mut(new_h)
                && let Some(out_slice) = dst.data.get_mut(..bytes.len())
            {
                out_slice.copy_from_slice(&bytes);
                dst.dirty = true;
            }
            return Ok(new_val);
        }
    }
    vm.heap
        .check_budget(new_len.saturating_add(32))
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(new_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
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
            detached: false,
            immutable: false,
        })))?;
    Ok(JsValue::from_handle(out))
}

fn sab_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(
            "Expected SharedArrayBuffer receiver".into(),
        ));
    };
    let byte_len = match vm.heap.get(h) {
        Some(HeapObject::SharedArrayBuffer(b)) => b.len(),
        _ => {
            return Err(EcmaError::TypeError(
                "Expected SharedArrayBuffer receiver".into(),
            ));
        }
    };
    let start = match args.first().copied() {
        Some(v) => resolve_rel_idx(to_integer_or_infinity(vm, v)?, byte_len),
        None => 0,
    };
    let end = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => resolve_rel_idx(to_integer_or_infinity(vm, v)?, byte_len),
        _ => byte_len,
    };
    let new_len = end.saturating_sub(start);
    let ctor_val = vm.get_property(this, "constructor")?;
    if !ctor_val.is_undefined() {
        if !ctor_val.as_handle().is_some_and(|ch| {
            !matches!(
                ch.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        }) {
            return Err(EcmaError::TypeError(
                "SharedArrayBuffer constructor is not an object".into(),
            ));
        }
        let species = if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
            && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
            && species_sym
                .as_handle()
                .is_some_and(|sh| sh.kind() == HeapKind::Symbol)
        {
            let species_key = vm.to_property_key(species_sym).into_owned();
            vm.get_property(ctor_val, &species_key)?
        } else {
            JsValue::undefined()
        };
        if !species.is_nullish() {
            if !species.as_handle().is_some_and(|sh| {
                !matches!(
                    sh.kind(),
                    HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                )
            }) {
                return Err(EcmaError::TypeError(
                    "Species constructor is not a constructor".into(),
                ));
            }
            let new_val =
                vm.exec_new_with_target(species, &[JsValue::from_f64(new_len as f64)], None)?;
            let Some(new_h) = new_val.as_handle() else {
                return Err(EcmaError::TypeError(
                    "Species constructor did not return a SharedArrayBuffer".into(),
                ));
            };
            if new_h == h {
                return Err(EcmaError::TypeError(
                    "Species constructor returned same SharedArrayBuffer".into(),
                ));
            }
            match vm.heap.get(new_h) {
                Some(HeapObject::SharedArrayBuffer(b)) => {
                    if b.len() < new_len {
                        return Err(EcmaError::TypeError(
                            "Species SharedArrayBuffer is too small".into(),
                        ));
                    }
                }
                _ => {
                    return Err(EcmaError::TypeError(
                        "Species constructor did not return a SharedArrayBuffer".into(),
                    ));
                }
            }
            let copied = vm
                .heap
                .buffer_bytes_synced(h)
                .and_then(|src| src.get(start..start + new_len))
                .map(|s| s.to_vec());
            if let Some(bytes) = copied
                && let Some(HeapObject::SharedArrayBuffer(dst)) = vm.heap.get_mut(new_h)
                && let Some(out_slice) = dst.get_mut(..bytes.len())
            {
                out_slice.copy_from_slice(&bytes);
            }
            return Ok(new_val);
        }
    }
    vm.heap
        .check_budget(new_len.saturating_add(32))
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(new_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    if let Some(src) = vm.heap.buffer_bytes_synced(h)
        && let Some(slice) = src.get(start..start + new_len)
    {
        data.extend_from_slice(slice);
    } else {
        data.resize(new_len, 0);
    }
    let out = vm.heap.alloc(HeapObject::SharedArrayBuffer(data))?;
    Ok(JsValue::from_handle(out))
}

fn shared_array_buffer_ctor(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if this
        .as_handle()
        .is_none_or(|h| h.kind() != HeapKind::Object)
    {
        return Err(EcmaError::TypeError(
            "Constructor SharedArrayBuffer requires 'new'".into(),
        ));
    }
    let byte_len = parse_byte_length(vm, args.first().copied())?;
    let max_byte_length = get_max_byte_length_option(vm, args.get(1).copied())?;
    if let Some(max_len) = max_byte_length {
        if max_len < byte_len {
            return Err(EcmaError::RangeError(
                "maxByteLength must be >= byteLength".into(),
            ));
        }
        if (max_len as u64) > MAX_BUFFER_BYTE_LENGTH {
            return Err(EcmaError::RangeError(
                "Array buffer allocation failed".into(),
            ));
        }
    }
    vm.heap
        .check_budget(byte_len.saturating_add(32))
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    data.resize(byte_len, 0);
    let h = vm.heap.alloc(HeapObject::SharedArrayBuffer(data))?;
    if let Some(max_len) = max_byte_length {
        vm.heap.set_sab_max_byte_length(h, max_len);
    }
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
    vm.heap
        .check_budget(byte_len.saturating_add(64))
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len)
        .map_err(|_| EcmaError::RangeError("Array buffer allocation failed".into()))?;
    data.resize(byte_len, 0);
    let buf_handle = vm
        .heap
        .alloc(HeapObject::ArrayBuffer(Box::new(JsArrayBuffer {
            data,
            max_byte_length: None,
            dirty: false,
            on_before_read: None,
            detached: false,
            immutable: false,
        })))?;
    vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
        kind,
        buffer: buf_handle,
        byte_offset: 0,
        length,
        auto_length: false,
    }))
}

fn construct_typed_array(
    vm: &mut Vm,
    kind: TypedArrayKind,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    if this
        .as_handle()
        .is_none_or(|h| h.kind() != HeapKind::Object)
    {
        return Err(EcmaError::TypeError(
            "Constructor TypedArray requires 'new'".into(),
        ));
    }
    let width = kind.byte_width();
    let Some(first) = args.first().copied() else {
        let ta = alloc_backed_typed_array(vm, kind, 0)?;
        return Ok(JsValue::from_handle(ta));
    };

    if let Some(h) = first.as_handle() {
        match h.kind() {
            HeapKind::ArrayBuffer | HeapKind::SharedArrayBuffer => {
                let byte_offset = if let Some(off_v) = args.get(1).copied()
                    && !off_v.is_undefined()
                {
                    parse_byte_length(vm, Some(off_v))?
                } else {
                    0
                };
                if !byte_offset.is_multiple_of(width) {
                    return Err(EcmaError::RangeError("Invalid typed array offset".into()));
                }
                let req_len = if let Some(len_v) = args.get(2).copied()
                    && !len_v.is_undefined()
                {
                    Some(parse_byte_length(vm, Some(len_v))?)
                } else {
                    None
                };
                if typed_array_buffer_detached(&vm.heap, h) {
                    return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
                }
                let buf_len = vm.heap.buffer_bytes(h).map_or(0, <[u8]>::len);
                let is_resizable = matches!(
                    vm.heap.get(h),
                    Some(HeapObject::ArrayBuffer(b)) if b.max_byte_length.is_some()
                );
                let auto_length = req_len.is_none() && is_resizable;
                let length = if let Some(req) = req_len {
                    let new_byte_length = req.checked_mul(width).ok_or_else(|| {
                        EcmaError::RangeError("Invalid typed array length".into())
                    })?;
                    if byte_offset
                        .checked_add(new_byte_length)
                        .is_none_or(|end| end > buf_len)
                    {
                        return Err(EcmaError::RangeError("Invalid typed array length".into()));
                    }
                    req
                } else {
                    if !auto_length && !buf_len.is_multiple_of(width) {
                        return Err(EcmaError::RangeError("Invalid typed array length".into()));
                    }
                    if byte_offset > buf_len {
                        return Err(EcmaError::RangeError("Invalid typed array offset".into()));
                    }
                    (buf_len - byte_offset) / width
                };
                let ta = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
                    kind,
                    buffer: h,
                    byte_offset,
                    length,
                    auto_length,
                }))?;
                return Ok(JsValue::from_handle(ta));
            }
            HeapKind::TypedArray => {
                let Some(src_ta) = (match vm.heap.get(h) {
                    Some(HeapObject::TypedArray(ta)) => Some(*ta),
                    _ => None,
                }) else {
                    return Err(EcmaError::TypeError("Invalid TypedArray".into()));
                };
                if src_ta.kind.is_bigint() != kind.is_bigint() {
                    return Err(EcmaError::TypeError(
                        "Cannot mix BigInt and other TypedArray types".into(),
                    ));
                }
                let Some(src_len) = typed_array_current_length(&vm.heap, src_ta) else {
                    return Err(EcmaError::TypeError(
                        "Cannot construct TypedArray from detached or out-of-bounds TypedArray"
                            .into(),
                    ));
                };
                let ta_handle = alloc_backed_typed_array(vm, kind, src_len)?;
                for i in 0..src_len {
                    if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i) {
                        write_element_value(vm, ta_handle, i, v)?;
                    }
                }
                return Ok(JsValue::from_handle(ta_handle));
            }
            HeapKind::Array
            | HeapKind::Object
            | HeapKind::Proxy
            | HeapKind::Function
            | HeapKind::NativeFn
            | HeapKind::Generator
            | HeapKind::Iterator
            | HeapKind::Map
            | HeapKind::Set => {
                let items = if let Some(iter_items) = try_collect_iterable(vm, first)? {
                    iter_items
                } else {
                    let len_val = vm.get_prop_ic(first, "length", u32::MAX, 0)?;
                    let len = to_length(to_number_checked(vm, len_val)?);
                    let ta_handle = alloc_backed_typed_array(vm, kind, len)?;
                    let root_mark = vm.save_roots();
                    vm.push_root(JsValue::from_handle(ta_handle));
                    for i in 0..len {
                        let elem = match vm.get_prop_ic(first, &i.to_string(), u32::MAX, 0) {
                            Ok(v) => v,
                            Err(e) => {
                                vm.restore_roots(root_mark);
                                return Err(e);
                            }
                        };
                        if let Err(e) = write_element_value(vm, ta_handle, i, elem) {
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
                for (i, val) in items.into_iter().enumerate() {
                    if let Err(e) = write_element_value(vm, ta_handle, i, val) {
                        vm.restore_roots(root_mark);
                        return Err(e);
                    }
                }
                vm.restore_roots(root_mark);
                return Ok(JsValue::from_handle(ta_handle));
            }
            _ => {}
        }
    }

    let length = parse_byte_length(vm, Some(first))?;
    let ta_handle = alloc_backed_typed_array(vm, kind, length)?;
    Ok(JsValue::from_handle(ta_handle))
}

fn typed_array_buffer_detached(heap: &Heap, buf: Handle) -> bool {
    matches!(heap.get(buf), Some(HeapObject::ArrayBuffer(b)) if b.detached)
}

fn typed_array_current_length(heap: &Heap, ta: JsTypedArray) -> Option<usize> {
    if typed_array_buffer_detached(heap, ta.buffer) {
        return None;
    }
    let buf_len = heap.buffer_bytes(ta.buffer).map(<[u8]>::len)?;
    let width = ta.kind.byte_width();
    if ta.auto_length {
        if ta.byte_offset > buf_len {
            return None;
        }
        return Some((buf_len - ta.byte_offset) / width);
    }
    let end = ta.byte_offset.checked_add(ta.length.checked_mul(width)?)?;
    if end > buf_len {
        return None;
    }
    Some(ta.length)
}

fn typed_array_ctor_name(kind: TypedArrayKind) -> &'static str {
    match kind {
        TypedArrayKind::Int8 => "Int8Array",
        TypedArrayKind::Uint8 => "Uint8Array",
        TypedArrayKind::Uint8Clamped => "Uint8ClampedArray",
        TypedArrayKind::Int16 => "Int16Array",
        TypedArrayKind::Uint16 => "Uint16Array",
        TypedArrayKind::Int32 => "Int32Array",
        TypedArrayKind::Uint32 => "Uint32Array",
        TypedArrayKind::Float16 => "Float16Array",
        TypedArrayKind::Float32 => "Float32Array",
        TypedArrayKind::Float64 => "Float64Array",
        TypedArrayKind::BigInt64 => "BigInt64Array",
        TypedArrayKind::BigUint64 => "BigUint64Array",
    }
}

fn resolve_typed_array_species_ctor(
    vm: &mut Vm,
    exemplar_val: JsValue,
    exemplar: JsTypedArray,
) -> EcmaResult<(JsValue, JsValue)> {
    let default_ctor = vm
        .globals
        .get(typed_array_ctor_name(exemplar.kind))
        .copied()
        .unwrap_or_else(JsValue::undefined);
    let ctor_prop = vm.get_property(exemplar_val, "constructor")?;
    let abstract_ctor = vm
        .typed_array_proto
        .and_then(|p| vm.heap.get_own_property(p, "constructor", &vm.shapes));
    let ctor_prop = if abstract_ctor.is_some_and(|ac| ac.as_handle() == ctor_prop.as_handle()) {
        if let Some(concrete_proto) = vm
            .typed_array_protos
            .get(exemplar.kind as usize)
            .copied()
            .flatten()
        {
            vm.get_property(JsValue::from_handle(concrete_proto), "constructor")?
        } else {
            default_ctor
        }
    } else {
        ctor_prop
    };
    let ctor = if ctor_prop.is_undefined() {
        default_ctor
    } else if ctor_prop.as_handle().is_none_or(|h| {
        matches!(
            h.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) {
        return Err(EcmaError::TypeError(
            "TypedArray constructor property is not an object".into(),
        ));
    } else if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(species_sym) = vm.get_property(sym_ctor, "species")
        && species_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let species_key = vm.to_property_key(species_sym).into_owned();
        let sp = vm.get_property(ctor_prop, &species_key)?;
        if sp.is_undefined() || sp.is_null() {
            default_ctor
        } else if Vm::is_callable_value(sp) {
            sp
        } else {
            return Err(EcmaError::TypeError(
                "TypedArray Symbol.species is not a constructor".into(),
            ));
        }
    } else {
        default_ctor
    };
    Ok((default_ctor, ctor))
}

fn typed_array_species_create(
    vm: &mut Vm,
    exemplar_val: JsValue,
    exemplar: JsTypedArray,
    length: usize,
) -> EcmaResult<Handle> {
    let (default_ctor, ctor) = resolve_typed_array_species_ctor(vm, exemplar_val, exemplar)?;

    if default_ctor.as_handle().is_some() && ctor.as_handle() == default_ctor.as_handle() {
        return alloc_backed_typed_array(vm, exemplar.kind, length);
    }

    let len_val = JsValue::from_f64(length as f64);
    let result = vm.exec_new_with_target(ctor, &[len_val], None)?;
    let Some(res_h) = result.as_handle() else {
        return Err(EcmaError::TypeError(
            "Species constructor did not return a TypedArray".into(),
        ));
    };
    let res_ta = match vm.heap.get(res_h) {
        Some(HeapObject::TypedArray(ta)) => *ta,
        _ => {
            return Err(EcmaError::TypeError(
                "Species constructor did not return a TypedArray".into(),
            ));
        }
    };
    if matches!(
        vm.heap.get(res_ta.buffer),
        Some(HeapObject::ArrayBuffer(b)) if b.immutable
    ) {
        return Err(EcmaError::TypeError(
            "Cannot write to immutable ArrayBuffer".into(),
        ));
    }
    let Some(res_len) = typed_array_current_length(&vm.heap, res_ta) else {
        return Err(EcmaError::TypeError(
            "Species constructor returned a detached or out-of-bounds TypedArray".into(),
        ));
    };
    if res_len < length {
        return Err(EcmaError::TypeError(
            "Derived TypedArray constructor created an array which was too small".into(),
        ));
    }
    if res_ta.kind.is_bigint() != exemplar.kind.is_bigint() {
        return Err(EcmaError::TypeError(
            "Derived TypedArray constructor returned incompatible content type".into(),
        ));
    }
    Ok(res_h)
}

fn typed_array_values(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_h, _ta) = require_ta(vm, this)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::ArrayLike {
            target: this,
            next_index: 0,
            kind: ArrayIterKind::Values,
            exhausted: false,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

fn require_typed_array(vm: &Vm, this: JsValue, method: &str) -> EcmaResult<JsTypedArray> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError(format!(
            "Method %TypedArray%.prototype.{method} called on incompatible receiver"
        )));
    };
    match vm.heap.get(h) {
        Some(HeapObject::TypedArray(ta)) => Ok(*ta),
        _ => Err(EcmaError::TypeError(format!(
            "Method %TypedArray%.prototype.{method} called on incompatible receiver"
        ))),
    }
}

fn typed_array_get_buffer(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta = require_typed_array(vm, this, "buffer")?;
    Ok(JsValue::from_handle(ta.buffer))
}

fn typed_array_get_byte_length(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let ta = require_typed_array(vm, this, "byteLength")?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    Ok(JsValue::from_f64((len * ta.kind.byte_width()) as f64))
}

fn typed_array_get_byte_offset(
    vm: &mut Vm,
    this: JsValue,
    _args: &[JsValue],
) -> EcmaResult<JsValue> {
    let ta = require_typed_array(vm, this, "byteOffset")?;
    if typed_array_current_length(&vm.heap, ta).is_none() {
        return Ok(JsValue::from_int(0));
    }
    Ok(JsValue::from_f64(ta.byte_offset as f64))
}

fn typed_array_get_length(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta = require_typed_array(vm, this, "length")?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    Ok(JsValue::from_f64(len as f64))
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

fn drain_wrapped_iterator(vm: &mut Vm, iter: JsValue) -> EcmaResult<Vec<JsValue>> {
    let root_mark = vm.save_roots();
    vm.push_root(iter);
    let res = (|| -> EcmaResult<Vec<JsValue>> {
        let next_fn = vm.get_property(iter, "next")?;
        vm.push_root(next_fn);
        let mut out = Vec::new();
        loop {
            vm.consume_fuel()?;
            vm.check_watchdog()?;
            let step = vm.call_value(next_fn, iter, &[])?;
            if step.as_handle().is_none_or(|h| {
                matches!(
                    h.kind(),
                    HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                )
            }) {
                return Err(EcmaError::TypeError(
                    "Iterator result is not an object".into(),
                ));
            }
            let step_mark = vm.save_roots();
            vm.push_root(step);
            let done_val = vm.get_property(step, "done")?;
            let done = vm.is_truthy(done_val);
            if done {
                vm.restore_roots(step_mark);
                break;
            }
            let val = vm.get_property(step, "value")?;
            vm.restore_roots(step_mark);
            vm.push_root(val);
            out.push(val);
        }
        Ok(out)
    })();
    vm.restore_roots(root_mark);
    res
}

fn try_collect_iterable(vm: &mut Vm, val: JsValue) -> EcmaResult<Option<Vec<JsValue>>> {
    let Some(h) = val.as_handle() else {
        return Ok(None);
    };
    match h.kind() {
        HeapKind::Array | HeapKind::String => {
            if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
                let Some(ih) = iter.as_handle() else {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                };
                if ih.kind() == HeapKind::Iterator {
                    let next_overridden =
                        vm.get_property(iter, "next")?
                            .as_handle()
                            .is_some_and(|nh| {
                                matches!(nh.kind(), HeapKind::Function | HeapKind::Proxy)
                            });
                    if !next_overridden {
                        return Ok(Some(drain_iterator_handle(vm, ih)?));
                    }
                }
                return Ok(Some(drain_wrapped_iterator(vm, iter)?));
            }
            Ok(None)
        }
        HeapKind::TypedArray
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::Iterator
        | HeapKind::Generator => Ok(Some(collect_iterable(vm, val)?)),
        HeapKind::Object | HeapKind::Proxy | HeapKind::Function | HeapKind::NativeFn => {
            if let Some(iter) = vm.lookup_symbol_iterator(val, false)? {
                let Some(ih) = iter.as_handle() else {
                    return Err(EcmaError::TypeError(
                        "Iterator result is not an object".into(),
                    ));
                };
                if ih.kind() == HeapKind::Iterator {
                    let next_overridden =
                        vm.get_property(iter, "next")?
                            .as_handle()
                            .is_some_and(|nh| {
                                matches!(nh.kind(), HeapKind::Function | HeapKind::Proxy)
                            });
                    if !next_overridden {
                        return Ok(Some(drain_iterator_handle(vm, ih)?));
                    }
                }
                return Ok(Some(drain_wrapped_iterator(vm, iter)?));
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

fn typed_array_static_from(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !Vm::is_callable_value(this) {
        return Err(EcmaError::TypeError(
            "TypedArray.from requires a constructor".into(),
        ));
    }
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
        let str_units: Option<Vec<u16>> = vm.heap.as_str(src).map(|s| s.encode_utf16().collect());
        let len = if let Some(units) = &str_units {
            units.len()
        } else {
            let len_val = vm.get_prop_ic(src, "length", u32::MAX, 0)?;
            to_length(to_number_checked(vm, len_val)?)
        };
        let target = vm.exec_new_with_target(this, &[JsValue::from_f64(len as f64)], None)?;
        let (target_h, target_ta) = require_ta(vm, target)?;
        ensure_ta_writable(vm, target_ta)?;
        if target_ta.length < len {
            return Err(EcmaError::TypeError(
                "Derived TypedArray constructor created an array which was too small".into(),
            ));
        }
        let root_mark = vm.save_roots();
        vm.push_root(target);
        for i in 0..len {
            let elem = match if let Some(units) = &str_units {
                vm.heap.alloc_string(String::from_utf16_lossy(&[units[i]]))
            } else {
                vm.get_prop_ic(src, &i.to_string(), u32::MAX, 0)
            } {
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
            if let Err(e) = write_element_value(vm, target_h, i, mapped) {
                vm.restore_roots(root_mark);
                return Err(e);
            }
        }
        vm.restore_roots(root_mark);
        return Ok(target);
    };

    let target = vm.exec_new_with_target(this, &[JsValue::from_f64(items.len() as f64)], None)?;
    let (target_h, target_ta) = require_ta(vm, target)?;
    ensure_ta_writable(vm, target_ta)?;
    if target_ta.length < items.len() {
        return Err(EcmaError::TypeError(
            "Derived TypedArray constructor created an array which was too small".into(),
        ));
    }
    let root_mark = vm.save_roots();
    vm.push_root(target);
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
        if let Err(e) = write_element_value(vm, target_h, i, mapped) {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    }
    vm.restore_roots(root_mark);
    Ok(target)
}

fn typed_array_static_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if !Vm::is_callable_value(this) {
        return Err(EcmaError::TypeError(
            "TypedArray.of requires a constructor".into(),
        ));
    }
    let target = vm.exec_new_with_target(this, &[JsValue::from_f64(args.len() as f64)], None)?;
    let (target_h, target_ta) = require_ta(vm, target)?;
    ensure_ta_writable(vm, target_ta)?;
    if target_ta.length < args.len() {
        return Err(EcmaError::TypeError(
            "Derived TypedArray constructor created an array which was too small".into(),
        ));
    }
    let root_mark = vm.save_roots();
    vm.push_root(target);
    for (i, &val) in args.iter().enumerate() {
        if let Err(e) = write_element_value(vm, target_h, i, val) {
            vm.restore_roots(root_mark);
            return Err(e);
        }
    }
    vm.restore_roots(root_mark);
    Ok(target)
}

fn require_ta_raw(vm: &Vm, this: JsValue) -> EcmaResult<(Handle, JsTypedArray)> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected TypedArray receiver".into()));
    };
    match vm.heap.get(h) {
        Some(HeapObject::TypedArray(ta)) => Ok((h, *ta)),
        _ => Err(EcmaError::TypeError("Expected TypedArray receiver".into())),
    }
}

fn require_ta(vm: &Vm, this: JsValue) -> EcmaResult<(Handle, JsTypedArray)> {
    let (h, ta) = require_ta_raw(vm, this)?;
    if typed_array_buffer_detached(&vm.heap, ta.buffer) {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    }
    if typed_array_current_length(&vm.heap, ta).is_none() {
        return Err(EcmaError::TypeError("TypedArray is out of bounds".into()));
    }
    Ok((h, ta))
}

fn is_primitive_value(val: JsValue) -> bool {
    let Some(h) = val.as_handle() else {
        return true;
    };
    matches!(
        h.kind(),
        HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
    )
}

fn to_number_primitive(vm: &Vm, val: JsValue) -> EcmaResult<f64> {
    if let Some(h) = val.as_handle() {
        match h.kind() {
            HeapKind::Symbol => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a Symbol value to a number".into(),
                ));
            }
            HeapKind::BigInt => {
                return Err(EcmaError::TypeError(
                    "Cannot convert a BigInt value to a number".into(),
                ));
            }
            HeapKind::String => {
                if let Some(s) = vm.heap.as_str(val) {
                    let t = s.trim_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}');
                    if t.is_empty() {
                        return Ok(0.0);
                    }
                    if let Some(bits) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
                        if !bits.is_empty() && bits.bytes().all(|b| b == b'0' || b == b'1') {
                            let mut acc = 0.0_f64;
                            for b in bits.bytes() {
                                acc = acc * 2.0 + f64::from(b - b'0');
                            }
                            return Ok(acc);
                        }
                        return Ok(f64::NAN);
                    }
                    if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
                        if !oct.is_empty() && oct.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
                            let mut acc = 0.0_f64;
                            for b in oct.bytes() {
                                acc = acc * 8.0 + f64::from(b - b'0');
                            }
                            return Ok(acc);
                        }
                        return Ok(f64::NAN);
                    }
                    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                        if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                            let mut acc = 0.0_f64;
                            for b in hex.bytes() {
                                let d = match b {
                                    b'0'..=b'9' => b - b'0',
                                    b'a'..=b'f' => b - b'a' + 10,
                                    b'A'..=b'F' => b - b'A' + 10,
                                    _ => return Ok(f64::NAN),
                                };
                                acc = acc * 16.0 + f64::from(d);
                            }
                            return Ok(acc);
                        }
                        return Ok(f64::NAN);
                    }
                    if t.len() != s.len() && s.contains('\u{FEFF}') {
                        return Ok(match t {
                            "Infinity" | "+Infinity" => f64::INFINITY,
                            "-Infinity" => f64::NEG_INFINITY,
                            _ if t.bytes().all(|b| {
                                b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E')
                            }) =>
                            {
                                t.parse::<f64>().unwrap_or(f64::NAN)
                            }
                            _ => f64::NAN,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    Ok(vm.to_number(val))
}

fn to_primitive_number(vm: &mut Vm, val: JsValue) -> EcmaResult<JsValue> {
    if is_primitive_value(val) {
        return Ok(val);
    }
    if let Some(sym_ctor) = vm.globals.get("Symbol").copied()
        && let Ok(to_prim_sym) = vm.get_property(sym_ctor, "toPrimitive")
        && to_prim_sym
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        let key = vm.to_property_key(to_prim_sym).into_owned();
        let method = vm.get_property(val, &key)?;
        if !method.is_undefined() && !method.is_null() {
            if !Vm::is_callable_value(method) {
                return Err(EcmaError::TypeError(
                    "Symbol.toPrimitive is not a function".into(),
                ));
            }
            let hint = vm.heap.alloc_string("number")?;
            let res = vm.call_value(method, val, &[hint])?;
            if !is_primitive_value(res) {
                return Err(EcmaError::TypeError(
                    "Cannot convert object to primitive value".into(),
                ));
            }
            return Ok(res);
        }
    }
    for method_name in ["valueOf", "toString"] {
        let method = vm.get_property(val, method_name)?;
        if Vm::is_callable_value(method) {
            let res = vm.call_value(method, val, &[])?;
            if is_primitive_value(res) {
                return Ok(res);
            }
        }
    }
    Err(EcmaError::TypeError(
        "Cannot convert object to primitive value".into(),
    ))
}

fn to_string_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<String> {
    let prim = vm.to_primitive_hint(val, "string")?;
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a string".into(),
        ));
    }
    Ok(vm.format_value(prim))
}

fn to_number_checked(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    let prim = to_primitive_number(vm, val)?;
    to_number_primitive(vm, prim)
}

fn to_bigint_strict(vm: &mut Vm, val: JsValue) -> EcmaResult<i128> {
    let prim = to_primitive_number(vm, val)?;
    if prim.is_undefined() || prim.is_null() || prim.as_int().is_some() || prim.as_f64().is_some() {
        return Err(EcmaError::TypeError(
            "Cannot convert value to a BigInt".into(),
        ));
    }
    if prim
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Symbol)
    {
        return Err(EcmaError::TypeError(
            "Cannot convert a Symbol value to a BigInt".into(),
        ));
    }
    to_bigint_value(vm, prim)
}

fn to_integer_or_infinity(vm: &mut Vm, val: JsValue) -> EcmaResult<f64> {
    let n = to_number_checked(vm, val)?;
    if n.is_nan() || n == 0.0 {
        return Ok(0.0);
    }
    if n.is_infinite() {
        return Ok(n);
    }
    Ok(n.trunc())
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

fn ensure_ta_writable(vm: &Vm, ta: JsTypedArray) -> EcmaResult<()> {
    if matches!(
        vm.heap.get(ta.buffer),
        Some(HeapObject::ArrayBuffer(b)) if b.immutable
    ) {
        return Err(EcmaError::TypeError(
            "Cannot write to immutable ArrayBuffer".into(),
        ));
    }
    Ok(())
}

fn typed_array_fill(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_h, ta) = require_ta(vm, this)?;
    ensure_ta_writable(vm, ta)?;
    let Some(len) = typed_array_current_length(&vm.heap, ta) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    let raw_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (num, bi) = if ta.kind.is_bigint() {
        (0.0, to_bigint_strict(vm, raw_val)?)
    } else {
        (to_number_checked(vm, raw_val)?, 0)
    };
    let start = if let Some(v) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        0
    };
    let end = if let Some(v) = args.get(2).copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        len
    };
    let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    let end = end.min(cur_len);
    let width = ta.kind.byte_width();
    if let Some(bytes) = vm.heap.buffer_bytes_mut(ta.buffer) {
        for i in start..end {
            if let Some(off) = i
                .checked_mul(width)
                .and_then(|off| ta.byte_offset.checked_add(off))
                && let Some(slice_end) = off.checked_add(width)
                && let Some(slice) = bytes.get_mut(off..slice_end)
            {
                write_bytes_typed(slice, ta.kind, num, bi, true);
            }
        }
    }
    Ok(this)
}

fn typed_array_subarray(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta = require_typed_array(vm, this, "subarray")?;
    let src_len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let begin = if let Some(v) = args.first().copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, src_len)
    } else {
        0
    };
    let end_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let end = if !end_arg.is_undefined() {
        resolve_rel_idx(to_integer_or_infinity(vm, end_arg)?, src_len)
    } else {
        src_len
    };
    let auto_length = ta.auto_length && end_arg.is_undefined();
    let new_len = end.saturating_sub(begin);
    let width = ta.kind.byte_width();
    let new_off = ta.byte_offset.saturating_add(begin.saturating_mul(width));
    let (default_ctor, ctor) = resolve_typed_array_species_ctor(vm, this, ta)?;
    if default_ctor.as_handle().is_some() && ctor.as_handle() == default_ctor.as_handle() {
        if typed_array_buffer_detached(&vm.heap, ta.buffer) {
            return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
        }
        let buf_len = vm.heap.buffer_bytes(ta.buffer).map_or(0, <[u8]>::len);
        let final_len = if auto_length {
            if new_off > buf_len {
                return Err(EcmaError::RangeError("Invalid typed array offset".into()));
            }
            (buf_len - new_off) / width
        } else {
            let new_byte_length = new_len
                .checked_mul(width)
                .ok_or_else(|| EcmaError::RangeError("Invalid typed array length".into()))?;
            if new_off
                .checked_add(new_byte_length)
                .is_none_or(|end_b| end_b > buf_len)
            {
                return Err(EcmaError::RangeError("Invalid typed array length".into()));
            }
            new_len
        };
        let h = vm.heap.alloc(HeapObject::TypedArray(JsTypedArray {
            kind: ta.kind,
            buffer: ta.buffer,
            byte_offset: new_off,
            length: final_len,
            auto_length,
        }))?;
        return Ok(JsValue::from_handle(h));
    }
    let ctor_args_buf = [
        JsValue::from_handle(ta.buffer),
        JsValue::from_f64(new_off as f64),
        JsValue::from_f64(new_len as f64),
    ];
    let ctor_args: &[JsValue] = if auto_length {
        &ctor_args_buf[..2]
    } else {
        &ctor_args_buf[..]
    };
    let result = vm.exec_new_with_target(ctor, ctor_args, None)?;
    let Some(res_h) = result.as_handle() else {
        return Err(EcmaError::TypeError(
            "Species constructor did not return a TypedArray".into(),
        ));
    };
    let res_ta = match vm.heap.get(res_h) {
        Some(HeapObject::TypedArray(ta)) => *ta,
        _ => {
            return Err(EcmaError::TypeError(
                "Species constructor did not return a TypedArray".into(),
            ));
        }
    };
    if typed_array_current_length(&vm.heap, res_ta).is_none() {
        return Err(EcmaError::TypeError(
            "Species constructor returned a detached or out-of-bounds TypedArray".into(),
        ));
    }
    Ok(JsValue::from_handle(res_h))
}

fn typed_array_set(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta_raw(vm, this)?;
    ensure_ta_writable(vm, ta)?;
    let src = args.first().copied().unwrap_or_else(JsValue::undefined);
    let offset = if let Some(v) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        let n = to_integer_or_infinity(vm, v)?;
        if n < 0.0 {
            return Err(EcmaError::RangeError("Invalid typed array offset".into()));
        }
        if n.is_infinite() || n > 9_007_199_254_740_991.0 {
            return Err(EcmaError::RangeError("Offset is out of bounds".into()));
        }
        n as usize
    } else {
        0
    };
    let Some(target_len) = typed_array_current_length(&vm.heap, ta) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    if let Some(sh) = src.as_handle()
        && let Some(src_ta) = match vm.heap.get(sh) {
            Some(HeapObject::TypedArray(src_ta)) => Some(*src_ta),
            _ => None,
        }
    {
        let Some(src_len) = typed_array_current_length(&vm.heap, src_ta) else {
            return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
        };
        if ta.kind.is_bigint() != src_ta.kind.is_bigint() {
            return Err(EcmaError::TypeError(
                "Cannot mix BigInt and other types".into(),
            ));
        }
        if offset
            .checked_add(src_len)
            .is_none_or(|end| end > target_len)
        {
            return Err(EcmaError::RangeError("Offset is out of bounds".into()));
        }
        let mut items = Vec::with_capacity(src_len);
        for i in 0..src_len {
            if let Some(e) = typed_array_get_mut(&mut vm.heap, sh, i) {
                items.push(e);
            }
        }
        for (i, val) in items.into_iter().enumerate() {
            write_element_value(vm, h, offset + i, val)?;
        }
        return Ok(JsValue::undefined());
    }
    if src.is_undefined() || src.is_null() {
        return Err(EcmaError::TypeError(
            "Cannot convert undefined or null to object".into(),
        ));
    }
    if let Some(s) = vm.heap.as_str(src) {
        let units: Vec<u16> = s.encode_utf16().collect();
        if offset
            .checked_add(units.len())
            .is_none_or(|end| end > target_len)
        {
            return Err(EcmaError::RangeError("Offset is out of bounds".into()));
        }
        for (i, u) in units.into_iter().enumerate() {
            let ch_str = String::from_utf16_lossy(&[u]);
            let ch_val = vm.heap.alloc_string(&ch_str)?;
            write_element_value(vm, h, offset + i, ch_val)?;
        }
        return Ok(JsValue::undefined());
    }
    let len_val = vm.get_property(src, "length")?;
    let src_len = to_length(to_number_checked(vm, len_val)?);
    if offset
        .checked_add(src_len)
        .is_none_or(|end| end > target_len)
    {
        return Err(EcmaError::RangeError("Offset is out of bounds".into()));
    }
    for i in 0..src_len {
        let val = vm.get_property(src, &i.to_string())?;
        write_element_value(vm, h, offset + i, val)?;
    }
    Ok(JsValue::undefined())
}

fn typed_array_slice(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let start = if let Some(v) = args.first().copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        0
    };
    let end = if let Some(v) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        len
    };
    let new_len = end.saturating_sub(start);
    let out = typed_array_species_create(vm, this, ta, new_len)?;
    if new_len > 0 {
        let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
            return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
        };
        let copy_end = end.min(cur_len);
        for i in 0..copy_end.saturating_sub(start) {
            if let Some(v) = typed_array_get_mut(&mut vm.heap, h, start + i) {
                write_element_value(vm, out, i, v)?;
            }
        }
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_copy_within(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    ensure_ta_writable(vm, ta)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let target = resolve_rel_idx(
        to_integer_or_infinity(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?,
        len,
    );
    let start = resolve_rel_idx(
        to_integer_or_infinity(vm, args.get(1).copied().unwrap_or_else(JsValue::undefined))?,
        len,
    );
    let end = if let Some(v) = args.get(2).copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        len
    };
    let count = end.saturating_sub(start).min(len.saturating_sub(target));
    if count == 0 {
        return Ok(this);
    }
    let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    let count = count
        .min(cur_len.saturating_sub(start))
        .min(cur_len.saturating_sub(target));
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
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.map callback is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let out = typed_array_species_create(vm, this, ta, len)?;
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let mapped = vm.call_value(cb, this_arg, &[elem, JsValue::from_f64(i as f64), this])?;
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
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.filter callback is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let mut kept = Vec::new();
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let ok = vm.call_value(cb, this_arg, &[elem, JsValue::from_f64(i as f64), this])?;
        if vm.is_truthy(ok) {
            kept.push(elem);
        }
    }
    let out = typed_array_species_create(vm, this, ta, kept.len())?;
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
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.reduce callback is not a function".into(),
        ));
    }
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let (mut acc, start) = if let Some(init) = args.get(1).copied() {
        (init, 0)
    } else if len > 0 {
        (
            typed_array_get_mut(&mut vm.heap, h, 0).unwrap_or_else(JsValue::undefined),
            1,
        )
    } else {
        return Err(EcmaError::TypeError(
            "Reduce of empty typed array with no initial value".into(),
        ));
    };
    for i in start..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        acc = vm.call_value(
            cb,
            JsValue::undefined(),
            &[acc, elem, JsValue::from_f64(i as f64), this],
        )?;
    }
    Ok(acc)
}

fn typed_array_reduce_right(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.reduceRight requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.reduceRight callback is not a function".into(),
        ));
    }
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let (mut acc, start_exclusive) = if let Some(init) = args.get(1).copied() {
        (init, len)
    } else if len > 0 {
        let last = len - 1;
        (
            typed_array_get_mut(&mut vm.heap, h, last).unwrap_or_else(JsValue::undefined),
            last,
        )
    } else {
        return Err(EcmaError::TypeError(
            "Reduce of empty typed array with no initial value".into(),
        ));
    };
    for i in (0..start_exclusive).rev() {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        acc = vm.call_value(
            cb,
            JsValue::undefined(),
            &[acc, elem, JsValue::from_f64(i as f64), this],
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
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.forEach callback is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let _ = vm.call_value(cb, this_arg, &[elem, JsValue::from_f64(i as f64), this])?;
    }
    Ok(JsValue::undefined())
}

fn typed_array_every(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.every requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.every callback is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let ok = vm.call_value(cb, this_arg, &[elem, JsValue::from_f64(i as f64), this])?;
        if !vm.is_truthy(ok) {
            return Ok(JsValue::from_bool(false));
        }
    }
    Ok(JsValue::from_bool(true))
}

fn typed_array_some(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cb = args
        .first()
        .copied()
        .ok_or_else(|| EcmaError::TypeError("TypedArray.some requires a callback".into()))?;
    if !Vm::is_callable_value(cb) {
        return Err(EcmaError::TypeError(
            "TypedArray.some callback is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let ok = vm.call_value(cb, this_arg, &[elem, JsValue::from_f64(i as f64), this])?;
        if vm.is_truthy(ok) {
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn typed_array_entries(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_h, _ta) = require_ta(vm, this)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::ArrayLike {
            target: this,
            next_index: 0,
            kind: ArrayIterKind::Entries,
            exhausted: false,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

fn typed_array_keys(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_h, _ta) = require_ta(vm, this)?;
    let it = vm.heap.alloc(HeapObject::Iterator(JsIterator {
        source: IteratorSource::ArrayLike {
            target: this,
            next_index: 0,
            kind: ArrayIterKind::Keys,
            exhausted: false,
        },
    }))?;
    Ok(JsValue::from_handle(it))
}

fn typed_array_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    if len == 0 {
        return Ok(JsValue::from_int(-1));
    }
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let from = if let Some(v) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        0
    };
    let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
        return Ok(JsValue::from_int(-1));
    };
    let end = len.min(cur_len);
    for i in from..end {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i)
            && vm.strict_eq(v, needle)
        {
            return Ok(JsValue::from_f64(i as f64));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn typed_array_last_index_of(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    if len == 0 {
        return Ok(JsValue::from_int(-1));
    }
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let n = if let Some(from) = args.get(1).copied() {
        to_integer_or_infinity(vm, from)?
    } else {
        (len - 1) as f64
    };
    if n.is_infinite() && n.is_sign_negative() {
        return Ok(JsValue::from_int(-1));
    }
    let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
        return Ok(JsValue::from_int(-1));
    };
    let mut k = if n >= 0.0 {
        if n.is_infinite() {
            (len - 1) as isize
        } else {
            (n as isize).min((len - 1) as isize)
        }
    } else {
        (len as isize).saturating_add(n as isize)
    };
    while k >= 0 {
        let idx = k as usize;
        if idx < cur_len
            && let Some(v) = typed_array_get_mut(&mut vm.heap, h, idx)
            && vm.strict_eq(v, needle)
        {
            return Ok(JsValue::from_f64(idx as f64));
        }
        k -= 1;
    }
    Ok(JsValue::from_int(-1))
}

fn typed_array_find(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let predicate = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(predicate) {
        return Err(EcmaError::TypeError(
            "TypedArray.find predicate is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    for i in 0..len {
        let val = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let test = vm.call_value(
            predicate,
            this_arg,
            &[val, JsValue::from_f64(i as f64), this],
        )?;
        if vm.is_truthy(test) {
            return Ok(val);
        }
    }
    Ok(JsValue::undefined())
}

fn typed_array_find_index(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let predicate = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(predicate) {
        return Err(EcmaError::TypeError(
            "TypedArray.findIndex predicate is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    for i in 0..len {
        let val = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let test = vm.call_value(
            predicate,
            this_arg,
            &[val, JsValue::from_f64(i as f64), this],
        )?;
        if vm.is_truthy(test) {
            return Ok(JsValue::from_f64(i as f64));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn typed_array_find_last(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let predicate = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(predicate) {
        return Err(EcmaError::TypeError(
            "TypedArray.findLast predicate is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    for i in (0..len).rev() {
        let val = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let test = vm.call_value(
            predicate,
            this_arg,
            &[val, JsValue::from_f64(i as f64), this],
        )?;
        if vm.is_truthy(test) {
            return Ok(val);
        }
    }
    Ok(JsValue::undefined())
}

fn typed_array_find_last_index(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let predicate = args.first().copied().unwrap_or_else(JsValue::undefined);
    if !Vm::is_callable_value(predicate) {
        return Err(EcmaError::TypeError(
            "TypedArray.findLastIndex predicate is not a function".into(),
        ));
    }
    let this_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    for i in (0..len).rev() {
        let val = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        let test = vm.call_value(
            predicate,
            this_arg,
            &[val, JsValue::from_f64(i as f64), this],
        )?;
        if vm.is_truthy(test) {
            return Ok(JsValue::from_f64(i as f64));
        }
    }
    Ok(JsValue::from_int(-1))
}

fn typed_array_includes(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    if len == 0 {
        return Ok(JsValue::from_bool(false));
    }
    let needle = args.first().copied().unwrap_or_else(JsValue::undefined);
    let from = if let Some(v) = args.get(1).copied().filter(|v| !v.is_undefined()) {
        resolve_rel_idx(to_integer_or_infinity(vm, v)?, len)
    } else {
        0
    };
    for i in from..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined)
        } else {
            JsValue::undefined()
        };
        if vm.same_value_zero(elem, needle) {
            return Ok(JsValue::from_bool(true));
        }
    }
    Ok(JsValue::from_bool(false))
}

fn typed_array_join(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let sep = match args.first().copied() {
        Some(v) if !v.is_undefined() => to_string_checked(vm, v)?,
        _ => ",".into(),
    };
    if len == 0 {
        return vm.heap.alloc_string(String::new());
    }
    let mut parts = Vec::with_capacity(len);
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i)
        } else {
            None
        };
        match elem {
            Some(v) if !v.is_nullish() => parts.push(to_string_checked(vm, v)?),
            _ => parts.push(String::new()),
        }
    }
    vm.heap.alloc_string(parts.join(&sep))
}

fn typed_array_reverse(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    ensure_ta_writable(vm, ta)?;
    let Some(len) = typed_array_current_length(&vm.heap, ta) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    let mut vals = Vec::with_capacity(len);
    for i in 0..len {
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
    let cmp_arg = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cmp) = cmp_arg
        && !Vm::is_callable_value(cmp)
    {
        return Err(EcmaError::TypeError(
            "TypedArray.sort comparefn is not a function".into(),
        ));
    }
    ensure_ta_writable(vm, ta)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let mut vals = Vec::with_capacity(len);
    for i in 0..len {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i) {
            vals.push(v);
        }
    }
    if let Some(cmp) = cmp_arg {
        for i in 1..vals.len() {
            let mut j = i;
            while j > 0 {
                let res = vm.call_value(cmp, JsValue::undefined(), &[vals[j - 1], vals[j]])?;
                if to_number_checked(vm, res)? > 0.0 {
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
    let cur_len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    for (i, v) in vals.into_iter().take(cur_len).enumerate() {
        write_element_value(vm, h, i, v)?;
    }
    Ok(this)
}

fn typed_array_to_locale_string(
    vm: &mut Vm,
    this: JsValue,
    args: &[JsValue],
) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let Some(len) = typed_array_current_length(&vm.heap, ta) else {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    };
    if len == 0 {
        return vm.heap.alloc_string(String::new());
    }
    let locales = args.first().copied().unwrap_or_else(JsValue::undefined);
    let options = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let mut parts = Vec::with_capacity(len);
    for i in 0..len {
        let elem = if typed_array_current_length(&vm.heap, ta).is_some_and(|cur| i < cur) {
            typed_array_get_mut(&mut vm.heap, h, i)
        } else {
            None
        };
        match elem {
            Some(v) if !v.is_nullish() => {
                let s = vm.get_property(v, "toLocaleString")?;
                if !Vm::is_callable_value(s) {
                    return Err(EcmaError::TypeError(
                        "toLocaleString is not a function".into(),
                    ));
                }
                let res = vm.call_value(s, v, &[locales, options])?;
                parts.push(to_string_checked(vm, res)?);
            }
            _ => parts.push(String::new()),
        }
    }
    vm.heap.alloc_string(parts.join(","))
}

fn typed_array_to_reversed(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = ta.length;
    let out = alloc_backed_typed_array(vm, ta.kind, len)?;
    for i in 0..len {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, len - 1 - i) {
            write_element_value(vm, out, i, v)?;
        }
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_to_sorted(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let cmp_arg = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cmp) = cmp_arg
        && !Vm::is_callable_value(cmp)
    {
        return Err(EcmaError::TypeError(
            "TypedArray.toSorted comparefn is not a function".into(),
        ));
    }
    let len = ta.length;
    let mut vals = Vec::with_capacity(len);
    for i in 0..len {
        if let Some(v) = typed_array_get_mut(&mut vm.heap, h, i) {
            vals.push(v);
        }
    }
    if let Some(cmp) = cmp_arg {
        for i in 1..vals.len() {
            let mut j = i;
            while j > 0 {
                let res = vm.call_value(cmp, JsValue::undefined(), &[vals[j - 1], vals[j]])?;
                if to_number_checked(vm, res)? > 0.0 {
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
    let out = alloc_backed_typed_array(vm, ta.kind, vals.len())?;
    for (i, v) in vals.into_iter().enumerate() {
        write_element_value(vm, out, i, v)?;
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_with(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let rel = to_integer_or_infinity(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let val_arg = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let converted = if ta.kind.is_bigint() {
        let bi = to_bigint_strict(vm, val_arg)?;
        vm.heap.alloc_bigint(bi)?
    } else {
        JsValue::from_f64(to_number_checked(vm, val_arg)?)
    };
    let ilen = len as isize;
    let idx = if rel.is_infinite() {
        if rel.is_sign_positive() { ilen } else { -1 }
    } else {
        let i = rel as isize;
        if i < 0 { ilen + i } else { i }
    };
    let cur_len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    if idx < 0 || (idx as usize) >= cur_len {
        return Err(EcmaError::RangeError("Invalid typed array index".into()));
    }
    let target_idx = idx as usize;
    let out = alloc_backed_typed_array(vm, ta.kind, len)?;
    for i in 0..len {
        if i == target_idx {
            write_element_value(vm, out, i, converted)?;
        } else {
            let v = typed_array_get_mut(&mut vm.heap, h, i).unwrap_or_else(JsValue::undefined);
            write_element_value(vm, out, i, v)?;
        }
    }
    Ok(JsValue::from_handle(out))
}

fn typed_array_at(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (h, ta) = require_ta(vm, this)?;
    let len = typed_array_current_length(&vm.heap, ta).unwrap_or(0);
    let raw = to_integer_or_infinity(vm, args.first().copied().unwrap_or_else(JsValue::undefined))?;
    let ilen = len as isize;
    let idx = if raw.is_infinite() {
        if raw.is_sign_positive() { ilen } else { -1 }
    } else {
        let i = raw as isize;
        if i < 0 { ilen + i } else { i }
    };
    let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
        return Ok(JsValue::undefined());
    };
    if idx < 0 || idx >= ilen || (idx as usize) >= cur_len {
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
    let cur_len = typed_array_current_length(heap, ta)?;
    if idx >= cur_len {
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
    let cur_len = typed_array_current_length(heap, ta)?;
    if idx >= cur_len {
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
    let Some(cur_len) = typed_array_current_length(heap, ta) else {
        return;
    };
    if idx >= cur_len {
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
    if matches!(
        vm.heap.get(ta.buffer),
        Some(HeapObject::ArrayBuffer(b)) if b.immutable
    ) {
        return Err(EcmaError::TypeError(
            "Cannot write to immutable ArrayBuffer".into(),
        ));
    }
    let (num, bi) = if ta.kind.is_bigint() {
        (0.0, to_bigint_strict(vm, val)?)
    } else {
        (to_number_checked(vm, val)?, 0)
    };
    let Some(cur_len) = typed_array_current_length(&vm.heap, ta) else {
        return Ok(());
    };
    if idx >= cur_len {
        return Ok(());
    }
    let width = ta.kind.byte_width();
    let Some(start) = idx
        .checked_mul(width)
        .and_then(|off| ta.byte_offset.checked_add(off))
    else {
        return Ok(());
    };
    if let Some(bytes) = vm.heap.buffer_bytes_mut(ta.buffer)
        && let Some(end) = start.checked_add(width)
        && let Some(slice) = bytes.get_mut(start..end)
    {
        write_bytes_typed(slice, ta.kind, num, bi, true);
    }
    Ok(())
}

fn is_detached_buffer(vm: &Vm, buf_h: Handle) -> bool {
    matches!(
        vm.heap.get(buf_h),
        Some(HeapObject::ArrayBuffer(b)) if b.detached
    )
}

fn data_view_ctor(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    if vm.active_new_target.is_none_or(|nt| nt.is_undefined()) {
        return Err(EcmaError::TypeError(
            "Constructor DataView requires 'new'".into(),
        ));
    }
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
    let byte_offset = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|v| parse_byte_length(vm, Some(*v)))
        .transpose()?
        .unwrap_or(0);
    if is_detached_buffer(vm, buf_h) {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    }
    let buf_len = vm.heap.buffer_bytes(buf_h).map_or(0, <[u8]>::len);
    if byte_offset > buf_len {
        return Err(EcmaError::RangeError(
            "Start offset is outside bounds".into(),
        ));
    }
    let (byte_length, auto_length) = if let Some(len_v) = args.get(2).copied()
        && !len_v.is_undefined()
    {
        let req = parse_byte_length(vm, Some(len_v))?;
        if is_detached_buffer(vm, buf_h) {
            return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
        }
        let buf_len_after = vm.heap.buffer_bytes(buf_h).map_or(0, <[u8]>::len);
        if byte_offset
            .checked_add(req)
            .is_none_or(|end| end > buf_len_after)
        {
            return Err(EcmaError::RangeError("Invalid DataView length".into()));
        }
        (req, false)
    } else {
        (buf_len - byte_offset, true)
    };
    let h = vm.heap.alloc(HeapObject::DataView(JsDataView {
        buffer: buf_h,
        byte_offset,
        byte_length,
        auto_length,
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
    if matches!(
        vm.heap.get(dv.buffer),
        Some(HeapObject::ArrayBuffer(b)) if b.detached
    ) {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    }
    {
        let bytes = vm
            .heap
            .buffer_bytes_synced(dv.buffer)
            .ok_or_else(|| EcmaError::TypeError("Detached DataView buffer".into()))?;
        let buf_len = bytes.len();
        let Some(view_len) = dv_effective_byte_length(&dv, buf_len) else {
            return Err(EcmaError::TypeError(
                "DataView buffer is out of bounds".into(),
            ));
        };
        if offset.checked_add(width).is_none_or(|e| e > view_len) {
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
    if matches!(
        vm.heap.get(dv.buffer),
        Some(HeapObject::ArrayBuffer(b)) if b.immutable
    ) {
        return Err(EcmaError::TypeError("ArrayBuffer is immutable".into()));
    }
    let offset = parse_byte_length(vm, args.first().copied())?;
    let val = args.get(1).copied().unwrap_or_else(JsValue::undefined);
    let (num, bi) = if kind.is_bigint() {
        (0.0, to_bigint_strict(vm, val)?)
    } else {
        (to_number_checked(vm, val)?, 0)
    };
    let le = args.get(2).is_some_and(|v| vm.is_truthy(*v));
    let width = kind.byte_width();
    if matches!(
        vm.heap.get(dv.buffer),
        Some(HeapObject::ArrayBuffer(b)) if b.detached
    ) {
        return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
    }
    let buf_len = vm
        .heap
        .buffer_bytes(dv.buffer)
        .ok_or_else(|| EcmaError::TypeError("Detached DataView buffer".into()))?
        .len();
    let Some(view_len) = dv_effective_byte_length(&dv, buf_len) else {
        return Err(EcmaError::TypeError(
            "DataView buffer is out of bounds".into(),
        ));
    };
    if offset.checked_add(width).is_none_or(|e| e > view_len) {
        return Err(EcmaError::RangeError(
            "Offset is outside DataView bounds".into(),
        ));
    }
    let start = dv.byte_offset + offset;
    if let Some(bytes) = vm.heap.buffer_bytes_mut(dv.buffer)
        && let Some(slice) = bytes.get_mut(start..start + width)
    {
        write_bytes_typed(slice, kind, num, bi, le);
    }
    Ok(JsValue::undefined())
}

fn validate_atomics_ta_access(
    vm: &mut Vm,
    ta_val: JsValue,
    idx_val: Option<JsValue>,
    write: bool,
) -> EcmaResult<(Handle, JsTypedArray, usize)> {
    let (h, ta) = require_ta(vm, ta_val)?;
    if write {
        ensure_ta_writable(vm, ta)?;
    }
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
    let _ = typed_array_current_length(&vm.heap, ta).ok_or_else(|| {
        EcmaError::TypeError("TypedArray buffer is detached or out of bounds".into())
    })?;
    let idx = parse_byte_length(vm, idx_val)?;
    let len = typed_array_current_length(&vm.heap, ta).ok_or_else(|| {
        EcmaError::TypeError("TypedArray buffer is detached or out of bounds".into())
    })?;
    if idx >= len {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    Ok((h, ta, idx))
}

fn revalidate_atomics_slot(heap: &Heap, ta: JsTypedArray, idx: usize) -> EcmaResult<usize> {
    let cur_len = typed_array_current_length(heap, ta).ok_or_else(|| {
        EcmaError::TypeError("TypedArray buffer is detached or out of bounds".into())
    })?;
    if idx >= cur_len {
        return Err(EcmaError::TypeError("Atomics index out of bounds".into()));
    }
    let width = ta.kind.byte_width();
    idx.checked_mul(width)
        .and_then(|off| ta.byte_offset.checked_add(off))
        .ok_or_else(|| EcmaError::TypeError("Atomics index out of bounds".into()))
}

fn write_atomics_raw(heap: &mut Heap, ta: JsTypedArray, start: usize, num: f64, bi: i128) {
    let width = ta.kind.byte_width();
    if let Some(bytes) = heap.buffer_bytes_mut(ta.buffer)
        && let Some(end) = start.checked_add(width)
        && let Some(slice) = bytes.get_mut(start..end)
    {
        write_bytes_typed(slice, ta.kind, num, bi, true);
    }
}

fn atomics_values_equal_num(kind: TypedArrayKind, a: f64, b: f64) -> bool {
    match kind {
        TypedArrayKind::Int8 => to_int32(a) as i8 == to_int32(b) as i8,
        TypedArrayKind::Uint8 => to_uint8(a) == to_uint8(b),
        TypedArrayKind::Int16 => to_int32(a) as i16 == to_int32(b) as i16,
        TypedArrayKind::Uint16 => to_uint32(a) as u16 == to_uint32(b) as u16,
        TypedArrayKind::Int32 => to_int32(a) == to_int32(b),
        TypedArrayKind::Uint32 => to_uint32(a) == to_uint32(b),
        _ => false,
    }
}

fn atomics_pause(_vm: &mut Vm, _this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    Ok(JsValue::undefined())
}

fn atomics_load(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta, idx) = validate_atomics_ta_access(vm, ta_val, args.get(1).copied(), false)?;
    let _start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
    typed_array_get_mut(&mut vm.heap, h, idx)
        .ok_or_else(|| EcmaError::TypeError("Atomics index out of bounds".into()))
}

fn atomics_store(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (_h, ta, idx) = validate_atomics_ta_access(vm, ta_val, args.get(1).copied(), true)?;
    let val = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if ta.kind.is_bigint() {
        let bi = to_bigint_strict(vm, val)?;
        let start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
        write_atomics_raw(&mut vm.heap, ta, start, 0.0, bi);
        vm.heap.alloc_bigint(bi)
    } else {
        let num = to_integer_or_infinity(vm, val)?;
        let start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
        write_atomics_raw(&mut vm.heap, ta, start, num, 0);
        Ok(JsValue::from_f64(num))
    }
}

fn atomics_rmw(vm: &mut Vm, args: &[JsValue], op: u8) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta, idx) = validate_atomics_ta_access(vm, ta_val, args.get(1).copied(), true)?;
    let rhs_v = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    if ta.kind.is_bigint() {
        let b = to_bigint_strict(vm, rhs_v)?;
        let start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
        let old = typed_array_get_mut(&mut vm.heap, h, idx)
            .ok_or_else(|| EcmaError::TypeError("Atomics index out of bounds".into()))?;
        let a = to_bigint_value(vm, old)?;
        let next = match op {
            0 => a.wrapping_add(b),
            1 => a.wrapping_sub(b),
            2 => a & b,
            3 => a | b,
            4 => a ^ b,
            _ => b,
        };
        write_atomics_raw(&mut vm.heap, ta, start, 0.0, next);
        Ok(old)
    } else {
        let b = to_int32(to_number_checked(vm, rhs_v)?);
        let start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
        let old = typed_array_get_mut(&mut vm.heap, h, idx)
            .ok_or_else(|| EcmaError::TypeError("Atomics index out of bounds".into()))?;
        let a = to_int32(vm.to_number(old));
        let next = match op {
            0 => a.wrapping_add(b),
            1 => a.wrapping_sub(b),
            2 => a & b,
            3 => a | b,
            4 => a ^ b,
            _ => b,
        };
        write_atomics_raw(&mut vm.heap, ta, start, f64::from(next), 0);
        Ok(old)
    }
}

fn atomics_compare_exchange(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta, idx) = validate_atomics_ta_access(vm, ta_val, args.get(1).copied(), true)?;
    let expected_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let replacement_arg = args.get(3).copied().unwrap_or_else(JsValue::undefined);
    if ta.kind.is_bigint() {
        let expected = to_bigint_strict(vm, expected_arg)?;
        let replacement = to_bigint_strict(vm, replacement_arg)?;
        let start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
        let old = typed_array_get_mut(&mut vm.heap, h, idx)
            .ok_or_else(|| EcmaError::TypeError("Atomics index out of bounds".into()))?;
        let old_bi = to_bigint_value(vm, old)?;
        let matches = match ta.kind {
            TypedArrayKind::BigUint64 => (old_bi as u64) == (expected as u64),
            _ => (old_bi as i64) == (expected as i64),
        };
        if matches {
            write_atomics_raw(&mut vm.heap, ta, start, 0.0, replacement);
        }
        Ok(old)
    } else {
        let expected = to_integer_or_infinity(vm, expected_arg)?;
        let replacement = to_integer_or_infinity(vm, replacement_arg)?;
        let start = revalidate_atomics_slot(&vm.heap, ta, idx)?;
        let old = typed_array_get_mut(&mut vm.heap, h, idx)
            .ok_or_else(|| EcmaError::TypeError("Atomics index out of bounds".into()))?;
        if atomics_values_equal_num(ta.kind, vm.to_number(old), expected) {
            write_atomics_raw(&mut vm.heap, ta, start, replacement, 0);
        }
        Ok(old)
    }
}

fn atomics_is_lock_free(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let n = to_int32(to_number_checked(
        vm,
        args.first().copied().unwrap_or_else(JsValue::undefined),
    )?);
    Ok(JsValue::from_bool(matches!(n, 1 | 2 | 4 | 8)))
}

fn require_waitable_atomics_ta(vm: &Vm, val: JsValue) -> EcmaResult<(Handle, JsTypedArray, usize)> {
    let (h, ta) = require_ta(vm, val)?;
    if !matches!(ta.kind, TypedArrayKind::Int32 | TypedArrayKind::BigInt64) {
        return Err(EcmaError::TypeError(
            "Atomics operation requires an Int32Array or BigInt64Array".into(),
        ));
    }
    let len = typed_array_current_length(&vm.heap, ta).ok_or_else(|| {
        EcmaError::TypeError("TypedArray buffer is detached or out of bounds".into())
    })?;
    Ok((h, ta, len))
}

struct WaitAsyncEntry {
    vm_addr: usize,
    buffer: Handle,
    byte_pos: usize,
    promise: Handle,
}

thread_local! {
    static WAIT_ASYNC_WAITERS: RefCell<Vec<WaitAsyncEntry>> = const { RefCell::new(Vec::new()) };
}

fn atomics_notify(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (_h, ta, len) = require_waitable_atomics_ta(vm, ta_val)?;
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= len {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    let count_val = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let c = if count_val.is_undefined() {
        f64::INFINITY
    } else {
        to_integer_or_infinity(vm, count_val)?.max(0.0)
    };
    if !matches!(
        vm.heap.get(ta.buffer),
        Some(HeapObject::SharedArrayBuffer(_))
    ) {
        return Ok(JsValue::from_int(0));
    }
    let max_wake = if c <= 0.0 {
        0usize
    } else if c.is_infinite() {
        usize::MAX
    } else {
        c.min(usize::MAX as f64) as usize
    };
    if max_wake == 0 {
        return Ok(JsValue::from_int(0));
    }
    let vm_addr = (vm as *const Vm) as usize;
    let byte_pos = ta.byte_offset + idx * ta.kind.byte_width();
    let to_wake: Vec<Handle> = WAIT_ASYNC_WAITERS.with(|cell| {
        let mut waiters = cell.borrow_mut();
        let mut woken = Vec::new();
        let mut remaining = max_wake;
        let mut i = 0;
        while i < waiters.len() && remaining > 0 {
            if waiters[i].vm_addr == vm_addr
                && waiters[i].buffer == ta.buffer
                && waiters[i].byte_pos == byte_pos
            {
                let entry = waiters.remove(i);
                woken.push(entry.promise);
                remaining -= 1;
            } else {
                i += 1;
            }
        }
        woken
    });
    let mut woken_count = 0usize;
    for ph in to_wake {
        let is_pending = matches!(
            vm.heap.get(ph),
            Some(HeapObject::Promise(p)) if matches!(p.state, PromiseState::Pending)
        );
        if is_pending {
            let ok_str = vm.heap.alloc_string("ok")?;
            vm.fulfill_promise(ph, ok_str);
            woken_count += 1;
        }
    }
    Ok(JsValue::from_f64(woken_count as f64))
}

fn atomics_wait(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta, len) = require_waitable_atomics_ta(vm, ta_val)?;
    if !matches!(
        vm.heap.get(ta.buffer),
        Some(HeapObject::SharedArrayBuffer(_))
    ) {
        return Err(EcmaError::TypeError(
            "Atomics.wait requires a SharedArrayBuffer".into(),
        ));
    }
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= len {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    let val_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let is_bigint = ta.kind == TypedArrayKind::BigInt64;
    let (expected_i32, expected_i64) = if is_bigint {
        (0, to_bigint_strict(vm, val_arg)? as i64)
    } else {
        (to_int32(to_number_checked(vm, val_arg)?), 0)
    };
    let timeout_arg = args.get(3).copied().unwrap_or_else(JsValue::undefined);
    let q = to_number_checked(vm, timeout_arg)?;
    let t = if q.is_nan() {
        f64::INFINITY
    } else {
        q.max(0.0)
    };
    let cur = typed_array_get_mut(&mut vm.heap, h, idx)
        .ok_or_else(|| EcmaError::RangeError("Atomics index out of bounds".into()))?;
    let matches = if is_bigint {
        to_bigint_value(vm, cur)? as i64 == expected_i64
    } else {
        to_int32(vm.to_number(cur)) == expected_i32
    };
    let status = if matches {
        if t.is_finite() && t > 0.0 {
            let ms = t.ceil().min(1000.0) as u64;
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
        "timed-out"
    } else {
        "not-equal"
    };
    vm.heap.alloc_string(status)
}

fn atomics_wait_async(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let ta_val = args.first().copied().unwrap_or_else(JsValue::undefined);
    let (h, ta, len) = require_waitable_atomics_ta(vm, ta_val)?;
    if !matches!(
        vm.heap.get(ta.buffer),
        Some(HeapObject::SharedArrayBuffer(_))
    ) {
        return Err(EcmaError::TypeError(
            "Atomics.waitAsync requires a SharedArrayBuffer".into(),
        ));
    }
    let idx = parse_byte_length(vm, args.get(1).copied())?;
    if idx >= len {
        return Err(EcmaError::RangeError("Atomics index out of bounds".into()));
    }
    let val_arg = args.get(2).copied().unwrap_or_else(JsValue::undefined);
    let is_bigint = ta.kind == TypedArrayKind::BigInt64;
    let (expected_i32, expected_i64) = if is_bigint {
        (0, to_bigint_strict(vm, val_arg)? as i64)
    } else {
        (to_int32(to_number_checked(vm, val_arg)?), 0)
    };
    let timeout_arg = args.get(3).copied().unwrap_or_else(JsValue::undefined);
    let q = to_number_checked(vm, timeout_arg)?;
    let t = if q.is_nan() {
        f64::INFINITY
    } else {
        q.max(0.0)
    };
    let cur = typed_array_get_mut(&mut vm.heap, h, idx)
        .ok_or_else(|| EcmaError::RangeError("Atomics index out of bounds".into()))?;
    let matches = if is_bigint {
        to_bigint_value(vm, cur)? as i64 == expected_i64
    } else {
        to_int32(vm.to_number(cur)) == expected_i32
    };
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    if !matches {
        let s = vm.heap.alloc_string("not-equal")?;
        let _ = vm
            .heap
            .set_property(obj, "async", JsValue::from_bool(false), &mut vm.shapes);
        let _ = vm.heap.set_property(obj, "value", s, &mut vm.shapes);
    } else if t == 0.0 {
        let s = vm.heap.alloc_string("timed-out")?;
        let _ = vm
            .heap
            .set_property(obj, "async", JsValue::from_bool(false), &mut vm.shapes);
        let _ = vm.heap.set_property(obj, "value", s, &mut vm.shapes);
    } else {
        let ph = vm.heap.alloc_promise()?;
        let p = JsValue::from_handle(ph);
        if t.is_finite() {
            if t > 0.0 {
                let ms = t.ceil().min(1000.0) as u64;
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
            let s = vm.heap.alloc_string("timed-out")?;
            vm.fulfill_promise(ph, s);
        } else {
            let vm_addr = (vm as *const Vm) as usize;
            let byte_pos = ta.byte_offset + idx * ta.kind.byte_width();
            WAIT_ASYNC_WAITERS.with(|cell| {
                cell.borrow_mut().push(WaitAsyncEntry {
                    vm_addr,
                    buffer: ta.buffer,
                    byte_pos,
                    promise: ph,
                });
            });
        }
        let _ = vm
            .heap
            .set_property(obj, "async", JsValue::from_bool(true), &mut vm.shapes);
        let _ = vm.heap.set_property(obj, "value", p, &mut vm.shapes);
    }
    Ok(JsValue::from_handle(obj))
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

const BASE64_STD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const BASE64_URL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Base64Alphabet {
    Standard,
    Url,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LastChunkHandling {
    Loose,
    Strict,
    StopBeforePartial,
}

fn is_ascii_whitespace_b64(b: u8) -> bool {
    matches!(b, b'\t' | b'\n' | b'\x0C' | b'\r' | b' ')
}

fn b64_char_val(b: u8, alphabet: Base64Alphabet) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' if alphabet == Base64Alphabet::Standard => Some(62),
        b'/' if alphabet == Base64Alphabet::Standard => Some(63),
        b'-' if alphabet == Base64Alphabet::Url => Some(62),
        b'_' if alphabet == Base64Alphabet::Url => Some(63),
        _ => None,
    }
}

fn parse_b64_options(
    vm: &mut Vm,
    opts: Option<JsValue>,
    allow_last_chunk: bool,
) -> EcmaResult<(Base64Alphabet, LastChunkHandling, bool)> {
    let mut alphabet = Base64Alphabet::Standard;
    let mut last_chunk = LastChunkHandling::Loose;
    let mut omit_padding = false;
    let Some(opt) = opts else {
        return Ok((alphabet, last_chunk, omit_padding));
    };
    if opt.is_undefined() {
        return Ok((alphabet, last_chunk, omit_padding));
    }
    if !opt.as_handle().is_some_and(|oh| {
        !matches!(
            oh.kind(),
            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
        )
    }) {
        return Err(EcmaError::TypeError("options must be an object".into()));
    }
    let alpha_val = vm.get_property(opt, "alphabet")?;
    if !alpha_val.is_undefined() {
        let Some(s) = vm.heap.as_str(alpha_val) else {
            return Err(EcmaError::TypeError(
                "alphabet must be 'base64' or 'base64url'".into(),
            ));
        };
        alphabet = match s.as_ref() {
            "base64" => Base64Alphabet::Standard,
            "base64url" => Base64Alphabet::Url,
            _ => {
                return Err(EcmaError::TypeError(
                    "alphabet must be 'base64' or 'base64url'".into(),
                ));
            }
        };
    }
    if allow_last_chunk {
        let lch_val = vm.get_property(opt, "lastChunkHandling")?;
        if !lch_val.is_undefined() {
            let Some(s) = vm.heap.as_str(lch_val) else {
                return Err(EcmaError::TypeError(
                    "lastChunkHandling must be 'loose', 'strict', or 'stop-before-partial'".into(),
                ));
            };
            last_chunk = match s.as_ref() {
                "loose" => LastChunkHandling::Loose,
                "strict" => LastChunkHandling::Strict,
                "stop-before-partial" => LastChunkHandling::StopBeforePartial,
                _ => {
                    return Err(EcmaError::TypeError(
                        "lastChunkHandling must be 'loose', 'strict', or 'stop-before-partial'"
                            .into(),
                    ));
                }
            };
        }
    } else {
        let omit_val = vm.get_property(opt, "omitPadding")?;
        omit_padding = vm.is_truthy(omit_val);
    }
    Ok((alphabet, last_chunk, omit_padding))
}

fn require_uint8_array(vm: &Vm, this: JsValue) -> EcmaResult<(Handle, Handle, usize, usize)> {
    let Some(h) = this.as_handle() else {
        return Err(EcmaError::TypeError("Expected Uint8Array receiver".into()));
    };
    let Some(HeapObject::TypedArray(ta)) = vm.heap.get(h) else {
        return Err(EcmaError::TypeError("Expected Uint8Array receiver".into()));
    };
    if ta.kind != TypedArrayKind::Uint8 {
        return Err(EcmaError::TypeError("Expected Uint8Array receiver".into()));
    }
    let buf_h = ta.buffer;
    let offset = ta.byte_offset;
    let len = if ta.auto_length {
        match vm.heap.get(buf_h) {
            Some(HeapObject::ArrayBuffer(b)) if !b.detached => b.data.len().saturating_sub(offset),
            Some(HeapObject::SharedArrayBuffer(b)) => b.len().saturating_sub(offset),
            _ => return Err(EcmaError::TypeError("ArrayBuffer is detached".into())),
        }
    } else {
        ta.length
    };
    match vm.heap.get(buf_h) {
        Some(HeapObject::ArrayBuffer(b)) if b.detached => {
            return Err(EcmaError::TypeError("ArrayBuffer is detached".into()));
        }
        Some(HeapObject::ArrayBuffer(b)) if offset.saturating_add(len) > b.data.len() => {
            return Err(EcmaError::TypeError("TypedArray is out of bounds".into()));
        }
        Some(HeapObject::SharedArrayBuffer(b)) if offset.saturating_add(len) > b.len() => {
            return Err(EcmaError::TypeError("TypedArray is out of bounds".into()));
        }
        None => return Err(EcmaError::TypeError("ArrayBuffer is detached".into())),
        _ => {}
    }
    Ok((h, buf_h, offset, len))
}

fn decode_base64_chunk(
    chunk: &[u8; 4],
    chunk_len: usize,
    last_chunk: LastChunkHandling,
    out: &mut Vec<u8>,
    max_length: usize,
) -> EcmaResult<bool> {
    match chunk_len {
        2 => {
            if last_chunk == LastChunkHandling::Strict {
                return Err(EcmaError::SyntaxError(
                    "Invalid base64 padding in strict mode".into(),
                ));
            }
            if out.len() + 1 > max_length {
                return Ok(false);
            }
            let c0 = chunk[0];
            let c1 = chunk[1];
            out.push((c0 << 2) | (c1 >> 4));
            Ok(true)
        }
        3 => {
            if last_chunk == LastChunkHandling::Strict {
                return Err(EcmaError::SyntaxError(
                    "Invalid base64 padding in strict mode".into(),
                ));
            }
            if out.len() + 2 > max_length {
                return Ok(false);
            }
            let c0 = chunk[0];
            let c1 = chunk[1];
            let c2 = chunk[2];
            out.push((c0 << 2) | (c1 >> 4));
            out.push(((c1 & 0x0f) << 4) | (c2 >> 2));
            Ok(true)
        }
        4 => {
            let c0 = chunk[0];
            let c1 = chunk[1];
            let c2 = chunk[2];
            let c3 = chunk[3];
            if out.len() + 3 > max_length {
                return Ok(false);
            }
            out.push((c0 << 2) | (c1 >> 4));
            out.push(((c1 & 0x0f) << 4) | (c2 >> 2));
            out.push(((c2 & 0x03) << 6) | c3);
            Ok(true)
        }
        _ => Ok(true),
    }
}

fn from_base64_core(
    input: &str,
    alphabet: Base64Alphabet,
    last_chunk: LastChunkHandling,
    max_length: usize,
    out: &mut Vec<u8>,
) -> EcmaResult<usize> {
    let bytes = input.as_bytes();
    let mut chunk = [0u8; 4];
    let mut chunk_len = 0usize;
    let mut chunk_start_idx = 0usize;
    let mut read;
    let mut i = 0usize;
    if max_length == 0 {
        return Ok(0);
    }
    while i < bytes.len() {
        let b = bytes[i];
        i += 1;
        if is_ascii_whitespace_b64(b) {
            continue;
        }
        if b == b'=' {
            if chunk_len < 2 {
                return Err(EcmaError::SyntaxError(
                    "Invalid base64 padding position".into(),
                ));
            }
            if chunk_len == 2 {
                let mut found_second_eq = false;
                while i < bytes.len() {
                    let nb = bytes[i];
                    i += 1;
                    if is_ascii_whitespace_b64(nb) {
                        continue;
                    }
                    if nb == b'=' {
                        found_second_eq = true;
                        break;
                    }
                    return Err(EcmaError::SyntaxError(
                        "Invalid character after base64 padding".into(),
                    ));
                }
                if !found_second_eq {
                    if last_chunk == LastChunkHandling::StopBeforePartial {
                        return Ok(chunk_start_idx);
                    }
                    return Err(EcmaError::SyntaxError("Incomplete base64 padding".into()));
                }
            }
            // Check only whitespace remains after padding
            while i < bytes.len() {
                let nb = bytes[i];
                i += 1;
                if !is_ascii_whitespace_b64(nb) {
                    return Err(EcmaError::SyntaxError(
                        "Unexpected character after base64 padding".into(),
                    ));
                }
            }
            if last_chunk == LastChunkHandling::Strict {
                let bad = if chunk_len == 2 {
                    (chunk[1] & 0x0f) != 0
                } else {
                    (chunk[2] & 0x03) != 0
                };
                if bad {
                    return Err(EcmaError::SyntaxError(
                        "Non-zero padding bits in strict mode".into(),
                    ));
                }
            }
            let needed = if chunk_len == 2 { 1 } else { 2 };
            if out.len() + needed > max_length {
                return Ok(chunk_start_idx);
            }
            out.push((chunk[0] << 2) | (chunk[1] >> 4));
            if chunk_len == 3 {
                out.push(((chunk[1] & 0x0f) << 4) | (chunk[2] >> 2));
            }
            return Ok(bytes.len());
        }
        let Some(v) = b64_char_val(b, alphabet) else {
            return Err(EcmaError::SyntaxError("Invalid base64 character".into()));
        };
        if chunk_len == 0 {
            chunk_start_idx = i - 1;
        }
        chunk[chunk_len] = v;
        chunk_len += 1;
        if chunk_len == 4 {
            if !decode_base64_chunk(&chunk, 4, last_chunk, out, max_length)? {
                return Ok(chunk_start_idx);
            }
            read = i;
            chunk_len = 0;
            if out.len() == max_length {
                return Ok(read);
            }
        }
    }
    if chunk_len > 0 {
        if chunk_len == 1 {
            if last_chunk == LastChunkHandling::StopBeforePartial {
                return Ok(chunk_start_idx);
            }
            return Err(EcmaError::SyntaxError(
                "Invalid trailing base64 character".into(),
            ));
        }
        if last_chunk == LastChunkHandling::StopBeforePartial {
            return Ok(chunk_start_idx);
        }
        if !decode_base64_chunk(&chunk, chunk_len, last_chunk, out, max_length)? {
            return Ok(chunk_start_idx);
        }
        read = bytes.len();
    } else {
        read = bytes.len();
    }
    Ok(read)
}

fn uint8_from_base64(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(s_val) = args.first().copied() else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let Some(s) = vm.heap.as_str(s_val) else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let input = s.into_owned();
    let (alphabet, last_chunk, _) = parse_b64_options(vm, args.get(1).copied(), true)?;
    let mut bytes = Vec::new();
    let _ = from_base64_core(&input, alphabet, last_chunk, usize::MAX, &mut bytes)?;
    let ta_h = alloc_backed_typed_array(vm, TypedArrayKind::Uint8, bytes.len())?;
    let buf_h = match vm.heap.get(ta_h) {
        Some(HeapObject::TypedArray(ta)) => ta.buffer,
        _ => return Err(EcmaError::TypeError("Allocation failed".into())),
    };
    if let Some(HeapObject::ArrayBuffer(ab)) = vm.heap.get_mut(buf_h) {
        ab.data.copy_from_slice(&bytes);
    }
    Ok(JsValue::from_handle(ta_h))
}

fn uint8_to_base64(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let is_u8 = this
        .as_handle()
        .and_then(|h| match vm.heap.get(h) {
            Some(HeapObject::TypedArray(ta)) => Some(ta.kind == TypedArrayKind::Uint8),
            _ => None,
        })
        .unwrap_or(false);
    if !is_u8 {
        return Err(EcmaError::TypeError("Expected Uint8Array receiver".into()));
    }
    let (alphabet, _, omit_padding) = parse_b64_options(vm, args.first().copied(), false)?;
    let (_ta_h, buf_h, offset, len) = require_uint8_array(vm, this)?;
    let table = match alphabet {
        Base64Alphabet::Standard => BASE64_STD,
        Base64Alphabet::Url => BASE64_URL,
    };
    let src = vm
        .heap
        .buffer_bytes_synced(buf_h)
        .and_then(|b| b.get(offset..offset + len))
        .ok_or_else(|| EcmaError::TypeError("ArrayBuffer is detached".into()))?;
    let mut out = String::with_capacity(src.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= src.len() {
        let a = src[i] as usize;
        let b = src[i + 1] as usize;
        let c = src[i + 2] as usize;
        out.push(table[a >> 2] as char);
        out.push(table[((a & 0x03) << 4) | (b >> 4)] as char);
        out.push(table[((b & 0x0f) << 2) | (c >> 6)] as char);
        out.push(table[c & 0x3f] as char);
        i += 3;
    }
    let rem = src.len() - i;
    if rem == 1 {
        let a = src[i] as usize;
        out.push(table[a >> 2] as char);
        out.push(table[(a & 0x03) << 4] as char);
        if !omit_padding {
            out.push('=');
            out.push('=');
        }
    } else if rem == 2 {
        let a = src[i] as usize;
        let b = src[i + 1] as usize;
        out.push(table[a >> 2] as char);
        out.push(table[((a & 0x03) << 4) | (b >> 4)] as char);
        out.push(table[(b & 0x0f) << 2] as char);
        if !omit_padding {
            out.push('=');
        }
    }
    vm.heap.alloc_string(out)
}

fn uint8_set_from_base64(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_ta_h, buf_h, _offset, _len) = require_uint8_array(vm, this)?;
    if matches!(vm.heap.get(buf_h), Some(HeapObject::ArrayBuffer(b)) if b.immutable) {
        return Err(EcmaError::TypeError(
            "Cannot write to immutable ArrayBuffer".into(),
        ));
    }
    let Some(s_val) = args.first().copied() else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let Some(s) = vm.heap.as_str(s_val) else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let input = s.into_owned();
    let (alphabet, last_chunk, _) = parse_b64_options(vm, args.get(1).copied(), true)?;
    let (_ta_h2, buf_h2, offset2, len2) = require_uint8_array(vm, this)?;
    if matches!(vm.heap.get(buf_h2), Some(HeapObject::ArrayBuffer(b)) if b.immutable) {
        return Err(EcmaError::TypeError(
            "Cannot write to immutable ArrayBuffer".into(),
        ));
    }
    let mut bytes = Vec::new();
    let decode_res = from_base64_core(&input, alphabet, last_chunk, len2, &mut bytes);
    let written = bytes.len().min(len2);
    if buf_h == buf_h2
        && let Some(HeapObject::ArrayBuffer(ab)) = vm.heap.get_mut(buf_h2)
        && let Some(dst) = ab.data.get_mut(offset2..offset2 + written)
    {
        dst.copy_from_slice(&bytes[..written]);
        ab.dirty = true;
    }
    let read = decode_res?;
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let data = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        true, true, true,
    ));
    let _ = vm.heap.define_property(
        obj,
        "read",
        JsValue::from_f64(read as f64),
        data,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        obj,
        "written",
        JsValue::from_f64(written as f64),
        data,
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(obj))
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn from_hex_core(input: &str, max_length: usize, out: &mut Vec<u8>) -> EcmaResult<usize> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(EcmaError::SyntaxError(
            "Hex string must have even length".into(),
        ));
    }
    let pairs = (bytes.len() / 2).min(max_length);
    out.reserve(pairs);
    let mut read = 0usize;
    for p in 0..pairs {
        let hi = hex_nibble(bytes[p * 2])
            .ok_or_else(|| EcmaError::SyntaxError("Invalid hex character".into()))?;
        let lo = hex_nibble(bytes[p * 2 + 1])
            .ok_or_else(|| EcmaError::SyntaxError("Invalid hex character".into()))?;
        out.push((hi << 4) | lo);
        read += 2;
    }
    Ok(read)
}

fn uint8_from_hex(vm: &mut Vm, _this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let Some(s_val) = args.first().copied() else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let Some(s) = vm.heap.as_str(s_val) else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let input = s.into_owned();
    let mut bytes = Vec::new();
    let _ = from_hex_core(&input, usize::MAX, &mut bytes)?;
    let ta_h = alloc_backed_typed_array(vm, TypedArrayKind::Uint8, bytes.len())?;
    let buf_h = match vm.heap.get(ta_h) {
        Some(HeapObject::TypedArray(ta)) => ta.buffer,
        _ => return Err(EcmaError::TypeError("Allocation failed".into())),
    };
    if let Some(HeapObject::ArrayBuffer(ab)) = vm.heap.get_mut(buf_h) {
        ab.data.copy_from_slice(&bytes);
    }
    Ok(JsValue::from_handle(ta_h))
}

fn uint8_to_hex(vm: &mut Vm, this: JsValue, _args: &[JsValue]) -> EcmaResult<JsValue> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let (_ta_h, buf_h, offset, len) = require_uint8_array(vm, this)?;
    let src = vm
        .heap
        .buffer_bytes_synced(buf_h)
        .and_then(|b| b.get(offset..offset + len))
        .ok_or_else(|| EcmaError::TypeError("ArrayBuffer is detached".into()))?;
    let mut out = String::with_capacity(src.len() * 2);
    for &byte in src {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    vm.heap.alloc_string(out)
}

fn uint8_set_from_hex(vm: &mut Vm, this: JsValue, args: &[JsValue]) -> EcmaResult<JsValue> {
    let (_ta_h, buf_h, _offset, _len) = require_uint8_array(vm, this)?;
    let Some(s_val) = args.first().copied() else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let Some(s) = vm.heap.as_str(s_val) else {
        return Err(EcmaError::TypeError("Expected string argument".into()));
    };
    let input = s.into_owned();
    if matches!(vm.heap.get(buf_h), Some(HeapObject::ArrayBuffer(b)) if b.immutable) {
        return Err(EcmaError::TypeError(
            "Cannot write to immutable ArrayBuffer".into(),
        ));
    }
    let (_ta_h2, buf_h2, offset2, len2) = require_uint8_array(vm, this)?;
    let mut bytes = Vec::new();
    let decode_res = from_hex_core(&input, len2, &mut bytes);
    let written = bytes.len().min(len2);
    if buf_h == buf_h2
        && let Some(HeapObject::ArrayBuffer(ab)) = vm.heap.get_mut(buf_h2)
        && let Some(dst) = ab.data.get_mut(offset2..offset2 + written)
    {
        dst.copy_from_slice(&bytes[..written]);
        ab.dirty = true;
    }
    let read = decode_res?;
    let obj = vm.heap.alloc_object(vm.object_proto)?;
    let data = crate::property::PropertyDescriptor::data(crate::property::PropertyAttributes::new(
        true, true, true,
    ));
    let _ = vm.heap.define_property(
        obj,
        "read",
        JsValue::from_f64(read as f64),
        data,
        &mut vm.shapes,
    )?;
    let _ = vm.heap.define_property(
        obj,
        "written",
        JsValue::from_f64(written as f64),
        data,
        &mut vm.shapes,
    )?;
    Ok(JsValue::from_handle(obj))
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
